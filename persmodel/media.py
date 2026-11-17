"""Stage 5 - Local media generation: images (SDXL / SD1.5 / FLUX) and video.

A single CLI over ``diffusers`` that loads any local checkpoint - including
single-file community ``.safetensors`` - picks VRAM-appropriate memory
settings, renders with a live step-by-step progress bar, and writes the output
with full reproduction metadata embedded in the file.

    # images
    python -m persmodel.media --task image \
        --model models/sdxl/myCheckpoint.safetensors \
        --prompt "a rain-slick neon alley, 35mm, shallow depth of field" \
        --steps 30 --size 1024x1024 --n 4

    # video
    python -m persmodel.media --task video --video-arch animatediff \
        --model models/sd15/myCheckpoint.safetensors \
        --prompt "timelapse of clouds over a desert highway" --frames 16

Checkpoints are whatever you point it at; the script does not download or
bundle weights. You are responsible for respecting each checkpoint's licence
and for what you generate with it - in particular, do not generate sexual
content involving minors, or intimate imagery of real people without consent.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from persmodel.common import (
    LOG,
    PipelineError,
    apply_config_defaults,
    banner,
    console,
    ensure_dir,
    explicit_cli_dests,
    add_offline_flags,
    apply_offline,
    free_cuda,
    gpu_telemetry,
    has_module,
    hf_local_only,
    offline_banner,
    human_bytes,
    load_config,
    main_guard,
    make_progress,
    primary_gpu,
    print_environment,
    require,
    set_seed,
    setup_logging,
    slugify,
    timer,
)
from rich.table import Table

#: Architecture fingerprints, detected from safetensors tensor names.
ARCH_MARKERS = {
    "sdxl": ("conditioner.embedders.1", "add_embedding.linear_1", "text_encoder_2"),
    "sd15": ("cond_stage_model.transformer", "model.diffusion_model.input_blocks.0"),
    "flux": ("double_blocks.0", "single_blocks.0", "guidance_in"),
    "sd3":  ("joint_blocks.0", "context_embedder"),
}

SCHEDULERS = {
    "euler":        ("EulerDiscreteScheduler", {}),
    "euler_a":      ("EulerAncestralDiscreteScheduler", {}),
    "dpmpp_2m":     ("DPMSolverMultistepScheduler", {}),
    "dpmpp_2m_k":   ("DPMSolverMultistepScheduler", {"use_karras_sigmas": True}),
    "dpmpp_sde_k":  ("DPMSolverSDEScheduler", {"use_karras_sigmas": True}),
    "ddim":         ("DDIMScheduler", {}),
    "unipc":        ("UniPCMultistepScheduler", {}),
    "lcm":          ("LCMScheduler", {}),
}

DEFAULT_NEGATIVE = (
    "lowres, blurry, jpeg artifacts, worst quality, low quality, watermark, "
    "signature, text, extra limbs, deformed hands, bad anatomy"
)


# --------------------------------------------------------------------------- #
# Checkpoint inspection
# --------------------------------------------------------------------------- #


def safetensors_keys(path: Path, limit: int = 400_000) -> list[str]:
    """Read tensor names from a .safetensors header without loading weights."""
    try:
        with path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            if header_len > 200_000_000:
                return []
            header = json.loads(fh.read(header_len).decode("utf-8"))
        return [k for k in list(header)[:limit] if k != "__metadata__"]
    except Exception as exc:
        LOG.debug("cannot read safetensors header of %s: %s", path, exc)
        return []


def detect_arch(model: str) -> str:
    """Guess the architecture of a single-file checkpoint or a repo id."""
    path = Path(model)
    if path.is_file() and path.suffix == ".safetensors":
        keys = safetensors_keys(path)
        joined = "\n".join(keys)
        for arch, markers in ARCH_MARKERS.items():
            if any(marker in joined for marker in markers):
                LOG.debug("architecture %s detected from tensor names", arch)
                return arch
        LOG.warning("Could not fingerprint %s; assuming SDXL.", path.name)
        return "sdxl"

    lowered = model.lower()
    for arch, needles in (
        ("flux", ("flux",)), ("sd3", ("stable-diffusion-3", "sd3")),
        ("sdxl", ("xl", "playground", "pony")), ("sd15", ("v1-5", "sd15", "1.5")),
    ):
        if any(n in lowered for n in needles):
            return arch
    return "auto"


# --------------------------------------------------------------------------- #
# Memory policy
# --------------------------------------------------------------------------- #


@dataclass
class MemoryPolicy:
    sequential_offload: bool = False
    model_offload: bool = False
    vae_slicing: bool = True
    vae_tiling: bool = True
    attention_slicing: bool = False
    dtype: str = "float16"

    @classmethod
    def for_profile(cls, profile: str, *, heavy: bool = False) -> "MemoryPolicy":
        """``heavy`` marks FLUX/SD3/video pipelines, which need more headroom."""
        if profile == "cpu":
            # Offloading needs a GPU, and fp16 is only slow and fragile on a CPU.
            return cls(attention_slicing=True, dtype="float32")
        if profile == "tiny":
            return cls(sequential_offload=True, attention_slicing=True)
        if profile == "small":
            return cls(sequential_offload=heavy, model_offload=not heavy)
        if profile == "mid":
            return cls(model_offload=heavy, vae_tiling=heavy)
        return cls(vae_slicing=False, vae_tiling=False, dtype="bfloat16" if heavy else "float16")

    def apply(self, pipe, torch) -> None:
        """Attach the memory-saving hooks this pipeline actually supports."""
        applied: list[str] = []
        if self.sequential_offload and hasattr(pipe, "enable_sequential_cpu_offload"):
            try:
                pipe.enable_sequential_cpu_offload()
                applied.append("sequential-cpu-offload")
            except Exception as exc:
                LOG.debug("sequential offload unavailable: %s", exc)
        elif self.model_offload and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
                applied.append("model-cpu-offload")
            except Exception as exc:
                LOG.debug("model offload unavailable: %s", exc)
        elif torch.cuda.is_available():
            try:
                pipe.to("cuda")
                applied.append("full-gpu")
            except Exception as exc:
                raise PipelineError(f"Could not move the pipeline to CUDA: {exc}") from exc

        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if self.vae_slicing and hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
                applied.append("vae-slicing")
            if self.vae_tiling and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
                applied.append("vae-tiling")
        if self.attention_slicing and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("max")
            applied.append("attention-slicing")
        if has_module("xformers") and hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            try:
                pipe.enable_xformers_memory_efficient_attention()
                applied.append("xformers")
            except Exception as exc:
                LOG.debug("xformers unavailable: %s", exc)
        console.print(f"[dim]Memory policy: {', '.join(applied) or 'default'}[/dim]")


# --------------------------------------------------------------------------- #
# Pipeline construction
# --------------------------------------------------------------------------- #


def _torch_dtype(torch, name: str):
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def load_image_pipeline(args: argparse.Namespace, policy: MemoryPolicy):
    """Build a text-to-image pipeline from a repo id or a single-file checkpoint."""
    torch = require("torch", why="diffusion")
    diffusers = require("diffusers", why="diffusion")
    dtype = _torch_dtype(torch, policy.dtype)

    arch = args.arch if args.arch != "auto" else detect_arch(args.model)
    console.print(f"[cyan]Architecture:[/cyan] {arch}")
    path = Path(args.model)

    common = dict(torch_dtype=dtype, use_safetensors=True, **hf_local_only())
    if args.variant:
        common["variant"] = args.variant

    with console.status(f"[cyan]Loading {path.name if path.exists() else args.model} ..."):
        if path.is_file():
            cls_name = {
                "sdxl": "StableDiffusionXLPipeline",
                "sd15": "StableDiffusionPipeline",
                "flux": "FluxPipeline",
                "sd3": "StableDiffusion3Pipeline",
            }.get(arch, "StableDiffusionXLPipeline")
            pipeline_cls = getattr(diffusers, cls_name, None)
            if pipeline_cls is None:
                raise PipelineError(f"This diffusers version has no {cls_name}; upgrade diffusers.")
            single_file_kwargs = dict(common)
            if args.config_repo:
                # Single-file checkpoints carry no scheduler/tokenizer config;
                # point at the matching base repo when auto-detection fails.
                single_file_kwargs["config"] = args.config_repo
            pipe = pipeline_cls.from_single_file(str(path), **single_file_kwargs)
        else:
            pipe = diffusers.AutoPipelineForText2Image.from_pretrained(args.model, **common)

    _configure_scheduler(pipe, args.scheduler, diffusers)
    _load_loras(pipe, args.lora, args.lora_scale)
    _apply_safety_setting(pipe, args.safety_checker)
    policy.apply(pipe, torch)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)  # our bar replaces theirs
    return pipe, arch


def load_video_pipeline(args: argparse.Namespace, policy: MemoryPolicy):
    """Build AnimateDiff (SD1.5 + motion adapter) or CogVideoX."""
    torch = require("torch", why="diffusion")
    diffusers = require("diffusers", why="diffusion")
    dtype = _torch_dtype(torch, policy.dtype)

    if args.video_arch == "animatediff":
        if not hasattr(diffusers, "AnimateDiffPipeline"):
            raise PipelineError("This diffusers version lacks AnimateDiffPipeline; upgrade diffusers.")
        with console.status("[cyan]Loading motion adapter ..."):
            adapter = diffusers.MotionAdapter.from_pretrained(
                args.motion_adapter, torch_dtype=dtype, **hf_local_only()
            )
        path = Path(args.model)
        with console.status(f"[cyan]Loading {args.model} ..."):
            if path.is_file():
                # Single-file SD1.5 checkpoint -> convert, then attach the adapter.
                base = diffusers.StableDiffusionPipeline.from_single_file(
                    str(path), torch_dtype=dtype, use_safetensors=True, **hf_local_only()
                )
                pipe = diffusers.AnimateDiffPipeline(
                    vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                    unet=base.unet, motion_adapter=adapter, scheduler=base.scheduler,
                    feature_extractor=getattr(base, "feature_extractor", None),
                )
                del base
            else:
                pipe = diffusers.AnimateDiffPipeline.from_pretrained(
                    args.model, motion_adapter=adapter, torch_dtype=dtype, **hf_local_only()
                )
        # AnimateDiff is trained against this exact DDIM configuration.
        pipe.scheduler = diffusers.DDIMScheduler.from_config(
            pipe.scheduler.config, beta_schedule="linear",
            clip_sample=False, timestep_spacing="linspace", steps_offset=1,
        )
        _load_loras(pipe, args.lora, args.lora_scale)
        _apply_safety_setting(pipe, args.safety_checker)

    elif args.video_arch == "cogvideox":
        if not hasattr(diffusers, "CogVideoXPipeline"):
            raise PipelineError("This diffusers version lacks CogVideoXPipeline; upgrade diffusers.")
        model = args.model if not Path(args.model).is_file() else args.cogvideox_repo
        with console.status(f"[cyan]Loading {model} (large download on first run) ..."):
            pipe = diffusers.CogVideoXPipeline.from_pretrained(
                model,
                torch_dtype=torch.bfloat16 if policy.dtype != "float32" else torch.float32,
                **hf_local_only(),
            )
    else:
        raise PipelineError(f"Unknown --video-arch '{args.video_arch}'.")

    policy.apply(pipe, torch)
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    return pipe


def _configure_scheduler(pipe, name: str, diffusers) -> None:
    if name == "default" or not hasattr(pipe, "scheduler"):
        return
    if name not in SCHEDULERS:
        raise PipelineError(f"Unknown scheduler '{name}'. Options: {', '.join(SCHEDULERS)}")
    cls_name, extra = SCHEDULERS[name]
    cls = getattr(diffusers, cls_name, None)
    if cls is None:
        LOG.warning("Scheduler %s is unavailable in this diffusers version; keeping the default.", cls_name)
        return
    pipe.scheduler = cls.from_config(pipe.scheduler.config, **extra)
    console.print(f"[dim]Scheduler: {cls_name}{' (karras)' if extra else ''}[/dim]")


def _load_loras(pipe, specs: Sequence[str] | None, default_scale: float) -> None:
    """Load ``path[:scale]`` LoRA adapters and fuse their weights."""
    if not specs or not hasattr(pipe, "load_lora_weights"):
        return
    require("peft", why="LoRA loading in diffusers")
    names, scales = [], []
    for i, spec in enumerate(specs):
        raw, _, scale_text = spec.rpartition(":")
        if raw and scale_text.replace(".", "", 1).isdigit():
            path, scale = raw, float(scale_text)
        else:
            path, scale = spec, default_scale
        target = Path(path)
        if not target.exists():
            raise PipelineError(f"LoRA file not found: {target}")
        adapter_name = f"lora{i}"
        pipe.load_lora_weights(
            str(target.parent), weight_name=target.name, adapter_name=adapter_name
        )
        names.append(adapter_name)
        scales.append(scale)
        console.print(f"[dim]LoRA: {target.name} @ {scale:g}[/dim]")
    if names and hasattr(pipe, "set_adapters"):
        pipe.set_adapters(names, adapter_weights=scales)


def _apply_safety_setting(pipe, setting: str) -> None:
    """Honour --safety-checker. 'keep' leaves the pipeline exactly as loaded."""
    if setting != "off":
        return
    if getattr(pipe, "safety_checker", None) is not None:
        pipe.safety_checker = None
        if hasattr(pipe, "register_to_config"):
            try:
                pipe.register_to_config(requires_safety_checker=False)
            except Exception:
                pass
        console.print(
            "[yellow]NSFW checker disabled.[/yellow] "
            "[dim]You are responsible for the outputs and their use.[/dim]"
        )


# --------------------------------------------------------------------------- #
# Generation with live progress
# --------------------------------------------------------------------------- #


def _call_with_progress(pipe, progress, task_id, *, steps: int, **kwargs):
    """Invoke a pipeline, driving a rich bar from ``callback_on_step_end``."""
    progress.update(task_id, completed=0, total=steps)

    def on_step_end(_pipe, step: int, _timestep, callback_kwargs):
        progress.update(task_id, completed=min(step + 1, steps))
        return callback_kwargs or {}

    try:
        return pipe(callback_on_step_end=on_step_end, **kwargs)
    except TypeError as exc:
        # Pipelines predating the modern callback API (or exotic community ones).
        LOG.debug("callback_on_step_end unsupported (%s); running without a step bar.", exc)
        progress.update(task_id, completed=0, total=None)
        result = pipe(**kwargs)
        progress.update(task_id, completed=steps, total=steps)
        return result


def png_metadata(params: dict[str, Any]):
    """A1111-compatible 'parameters' block plus a structured JSON sidecar."""
    require("PIL", why="image saving")
    from PIL import PngImagePlugin  # noqa: PLC0415 - guarded by require() above

    info = PngImagePlugin.PngInfo()
    summary = (
        f"{params.get('prompt', '')}\n"
        f"Negative prompt: {params.get('negative_prompt', '')}\n"
        f"Steps: {params.get('steps')}, Sampler: {params.get('scheduler')}, "
        f"CFG scale: {params.get('guidance')}, Seed: {params.get('seed')}, "
        f"Size: {params.get('width')}x{params.get('height')}, "
        f"Model: {params.get('model')}"
    )
    info.add_text("parameters", summary)
    info.add_text("persmodel", json.dumps(params, ensure_ascii=False, default=str))
    return info


def read_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = list(args.prompt or [])
    if args.prompts_file:
        path = Path(args.prompts_file)
        if not path.exists():
            raise PipelineError(f"Prompt file not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    if not prompts:
        raise PipelineError("No prompts given - use --prompt (repeatable) or --prompts-file.")
    return prompts


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #


def automatic_size(pipe: Any, profile: str) -> str:
    """The resolution a pipeline was trained for, reduced only if memory demands."""
    if "XL" not in type(pipe).__name__ and "Flux" not in type(pipe).__name__ and "3" not in type(pipe).__name__:
        return "512x512"
    return "768x768" if profile in {"cpu", "tiny"} else "1024x1024"


def generate_images(args: argparse.Namespace, policy: MemoryPolicy, profile: str) -> list[Path]:
    torch = require("torch", why="diffusion")
    pipe, arch = load_image_pipeline(args, policy)
    prompts = read_prompts(args)
    out_dir = ensure_dir(args.out_dir)

    if args.size == "auto":
        args.size = automatic_size(pipe, profile)
        console.print(f"[dim]Image size: {args.size}[/dim]")
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        raise PipelineError(f"--size must look like 1024x1024 (got '{args.size}')") from None
    if width % 8 or height % 8:
        raise PipelineError("--size dimensions must be multiples of 8.")

    total_images = len(prompts) * args.n
    base_seed = set_seed(args.seed if args.seed is not None and args.seed >= 0 else None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    written: list[Path] = []

    console.print(
        f"[green]Generating[/green] {total_images} image(s) at {width}x{height}, "
        f"{args.steps} steps, cfg {args.cfg}, base seed {base_seed}"
    )
    progress = make_progress()
    with progress:
        overall = progress.add_task("Images", total=total_images, extra="", rate="")
        steps_task = progress.add_task("  steps", total=args.steps, extra="", rate="")

        for prompt_idx, prompt in enumerate(prompts):
            for n in range(args.n):
                seed = base_seed + prompt_idx * 1000 + n
                generator = torch.Generator(device=device).manual_seed(seed)
                progress.update(overall, extra=f"seed {seed} | {prompt[:40]}")

                call_kwargs: dict[str, Any] = dict(
                    prompt=prompt,
                    num_inference_steps=int(args.steps),
                    guidance_scale=float(args.cfg),
                    width=width, height=height,
                    generator=generator,
                )
                # FLUX/SD3 have no classifier-free negative prompt.
                if arch not in {"flux"} and args.negative is not None:
                    call_kwargs["negative_prompt"] = args.negative
                if args.clip_skip and arch == "sd15":
                    call_kwargs["clip_skip"] = int(args.clip_skip)

                try:
                    result = _call_with_progress(
                        pipe, progress, steps_task, steps=int(args.steps), **call_kwargs
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    free_cuda()
                    raise PipelineError(
                        "CUDA out of memory while rendering. Try:\n"
                        f"    --size {max(512, width//2)}x{max(512, height//2)}\n"
                        "    --memory tiny   (sequential CPU offload)\n"
                        "    a smaller architecture (sd15 instead of sdxl/flux)\n"
                        f"  Original error: {exc}"
                    ) from exc

                image = result.images[0]
                nsfw_flags = getattr(result, "nsfw_content_detected", None)
                if nsfw_flags and any(nsfw_flags):
                    LOG.info("Safety checker flagged this image (it was blanked by the pipeline).")

                filename = f"{len(written):04d}_{slugify(prompt, 48)}_{seed}.png"
                target = out_dir / filename
                params = {
                    "prompt": prompt, "negative_prompt": args.negative, "seed": seed,
                    "steps": args.steps, "guidance": args.cfg, "scheduler": args.scheduler,
                    "width": width, "height": height, "model": args.model, "arch": arch,
                    "lora": args.lora, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                image.save(target, pnginfo=png_metadata(params))
                target.with_suffix(".json").write_text(
                    json.dumps(params, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
                )
                written.append(target)
                progress.advance(overall)

    return written


def generate_video(args: argparse.Namespace, policy: MemoryPolicy) -> list[Path]:
    torch = require("torch", why="diffusion")
    diffusers = require("diffusers", why="diffusion")
    pipe = load_video_pipeline(args, policy)
    prompts = read_prompts(args)
    out_dir = ensure_dir(args.out_dir)
    base_seed = set_seed(args.seed if args.seed is not None and args.seed >= 0 else None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    written: list[Path] = []

    console.print(
        f"[green]Generating[/green] {len(prompts)} clip(s): {args.frames} frames @ {args.fps} fps "
        f"via {args.video_arch}"
    )
    progress = make_progress()
    with progress:
        overall = progress.add_task("Clips", total=len(prompts), extra="", rate="")
        steps_task = progress.add_task("  steps", total=args.steps, extra="", rate="")

        for idx, prompt in enumerate(prompts):
            seed = base_seed + idx
            generator = torch.Generator(device=device).manual_seed(seed)
            progress.update(overall, extra=f"seed {seed} | {prompt[:40]}")

            kwargs: dict[str, Any] = dict(
                prompt=prompt,
                num_inference_steps=int(args.steps),
                guidance_scale=float(args.cfg),
                generator=generator,
            )
            if args.video_arch == "animatediff":
                kwargs.update(num_frames=int(args.frames), negative_prompt=args.negative)
            else:  # cogvideox
                kwargs.update(num_frames=int(args.frames), num_videos_per_prompt=1)

            try:
                result = _call_with_progress(
                    pipe, progress, steps_task, steps=int(args.steps), **kwargs
                )
            except torch.cuda.OutOfMemoryError as exc:
                free_cuda()
                raise PipelineError(
                    "CUDA out of memory while rendering video. Try:\n"
                    f"    --frames {max(8, args.frames // 2)}\n"
                    "    --memory tiny  (sequential CPU offload + VAE tiling)\n"
                    "    --video-arch animatediff  (much lighter than CogVideoX)\n"
                    f"  Original error: {exc}"
                ) from exc

            frames = result.frames[0]
            stem = f"{idx:04d}_{slugify(prompt, 48)}_{seed}"
            if args.video_format == "gif":
                target = out_dir / f"{stem}.gif"
                try:
                    diffusers.utils.export_to_gif(frames, str(target), fps=int(args.fps))
                except TypeError:  # older diffusers: no fps argument
                    diffusers.utils.export_to_gif(frames, str(target))
            else:
                target = out_dir / f"{stem}.mp4"
                require("imageio", why="mp4 export")
                diffusers.utils.export_to_video(frames, str(target), fps=int(args.fps))
            (out_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "prompt": prompt, "negative_prompt": args.negative, "seed": seed,
                        "frames": args.frames, "fps": args.fps, "steps": args.steps,
                        "guidance": args.cfg, "arch": args.video_arch, "model": args.model,
                    },
                    indent=2, ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            written.append(target)
            progress.advance(overall)

    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.media",
        description="Local image and video generation with diffusers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--task", choices=["image", "video"], default="image")
    p.add_argument("--model", required=True,
                   help="HF repo id, local diffusers dir, or single-file .safetensors.")
    p.add_argument("--arch", choices=["auto", "sdxl", "sd15", "flux", "sd3"], default="auto")
    p.add_argument("--config-repo", default=None,
                   help="Base repo supplying config for a single-file checkpoint, "
                        "e.g. stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--variant", default=None, help="Weight variant, e.g. fp16.")

    g = p.add_argument_group("prompting")
    g.add_argument("--prompt", "-p", action="append", help="Repeatable.")
    g.add_argument("--prompts-file", default=None, help="One prompt per line ('#' comments).")
    g.add_argument("--negative", default=DEFAULT_NEGATIVE)
    g.add_argument("--no-negative", dest="negative", action="store_const", const=None)

    g = p.add_argument_group("sampling")
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--cfg", type=float, default=6.0, help="Guidance scale (FLUX-schnell: ~0).")
    g.add_argument("--size", default="auto", help="WxH in multiples of 8, or 'auto' for the model's own.")
    g.add_argument("--n", type=int, default=1, help="Images per prompt.")
    g.add_argument("--seed", type=int, default=-1, help="-1 picks a random base seed.")
    g.add_argument("--scheduler", default="dpmpp_2m_k", choices=["default", *SCHEDULERS])
    g.add_argument("--clip-skip", type=int, default=None, help="SD1.5 only; 2 is common.")
    g.add_argument("--lora", action="append", help="path[:scale], repeatable.")
    g.add_argument("--lora-scale", type=float, default=0.8)

    g = p.add_argument_group("video")
    g.add_argument("--video-arch", choices=["animatediff", "cogvideox"], default="animatediff")
    g.add_argument("--frames", type=int, default=16)
    g.add_argument("--fps", type=int, default=8)
    g.add_argument("--video-format", choices=["mp4", "gif"], default="mp4")
    g.add_argument("--motion-adapter", default="guoyww/animatediff-motion-adapter-v1-5-3")
    g.add_argument("--cogvideox-repo", default="THUDM/CogVideoX-2b")

    g = p.add_argument_group("runtime")
    g.add_argument("--out-dir", "-o", default="out/media")
    g.add_argument("--memory", choices=["auto", "tiny", "small", "mid", "large", "huge"], default="auto",
                   help="Override the VRAM policy detected from the GPU.")
    g.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    g.add_argument("--safety-checker", choices=["keep", "off"], default="keep",
                   help="'off' removes the NSFW filter where the pipeline has one.")
    p.add_argument("--config", default=None, help="YAML config (section: media).")
    p.add_argument("--verbose", "-v", action="store_true")
    add_offline_flags(p)
    return p


def run(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args = apply_config_defaults(
        args, load_config(args.config, "media"), explicit=explicit_cli_dests(parser, argv)
    )
    setup_logging(args.verbose, logfile="logs/media.log")
    apply_offline(args)          # before diffusers/transformers are imported
    banner("Stage 5 - Media generation", "diffusers: images (SDXL/SD1.5/FLUX) and video")
    offline_banner()

    # One pipeline runs on one GPU, so make sure it is the strongest one.
    cards = gpu_telemetry()
    if len(cards) > 1 and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(max(cards, key=lambda g: g.total_gb).index)

    profile = print_environment()
    if args.memory != "auto":
        profile = args.memory
    heavy = args.task == "video" or (args.arch in {"flux", "sd3"}) or detect_arch(args.model) in {"flux", "sd3"}
    policy = MemoryPolicy.for_profile(profile, heavy=heavy)
    if args.dtype != "auto":
        policy.dtype = args.dtype
    gpu = primary_gpu()
    if policy.dtype == "bfloat16" and gpu and not gpu.supports_bf16:
        LOG.warning("GPU does not support bf16; using fp16.")
        policy.dtype = "float16"

    with timer(f"{args.task} generation"):
        written = generate_images(args, policy, profile) if args.task == "image" else generate_video(args, policy)

    table = Table(title="Output", title_style="bold cyan")
    table.add_column("file")
    table.add_column("size", justify="right")
    for path in written:
        table.add_row(str(path), human_bytes(path.stat().st_size) if path.exists() else "-")
    console.print(table)
    console.print(f"[green]{len(written)} file(s) written to {Path(args.out_dir).resolve()}[/green]")
    free_cuda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
