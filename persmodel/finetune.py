"""Stage 2 - Context-scaled LoRA / QLoRA fine-tuning.

Fine-tunes an (optionally uncensored) base model on the JSONL corpus produced
by :mod:`persmodel.ingest`, while extending the usable context window via RoPE
scaling (linear / dynamic-NTK / YaRN).

    python -m persmodel.finetune \
        --dataset data/processed/corpus.jsonl \
        --base-model NousResearch/Hermes-3-Llama-3.1-8B \
        --max-seq-len 32768 --rope-scaling yarn --rope-factor 4 \
        --load-in-4bit --epochs 2 --output out/adapters/personal-v1

Choosing how it trains
----------------------
``--algorithm`` picks the method (see ``ALGORITHMS``), ``--optim`` the update
rule, and ``--times N`` how many times the whole dataset is trained on. The
passes are one continuous run: each continues from the one before it.

Two backends
------------
``unsloth``  ~2x faster, ~40% less VRAM, patches RoPE itself (preferred).
``hf``       plain transformers + peft + bitsandbytes (always available).

The trainer is a stock ``transformers.Trainer``: no TRL dependency, so the
script does not break every time TRL renames an argument. Sequence packing,
completion-only loss masking and the collator are implemented here.

Context-scaling caveat
----------------------
RoPE scaling changes position encoding; the weights must be *trained* at the
longer length or quality degrades past the native window. Feed genuinely long
samples (``--chunk-tokens`` large in stage 1) or treat the extension as
"tolerates long prompts", not "reasons well over 32k".
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from persmodel.common import (
    LOG,
    RANK,
    GPUInfo,
    PipelineError,
    apply_config_defaults,
    banner,
    console,
    ensure_dir,
    explicit_cli_dests,
    add_offline_flags,
    apply_offline,
    explain_missing_local,
    free_cuda,
    gpu_info,
    gpu_mem_str,
    gpu_temperatures,
    hf_local_only,
    is_refusal,
    offline_banner,
    has_module,
    load_config,
    main_guard,
    make_progress,
    primary_gpu,
    print_environment,
    read_jsonl,
    require,
    set_seed,
    setup_logging,
    timer,
)
from rich.table import Table

# Keep HF from spamming its own bars over ours, and avoid tokenizer fork warnings.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")

#: Sensible starting points; all are public HF repos.
SUGGESTED_BASES = {
    "tiny":  "unsloth/Llama-3.2-3B-Instruct",
    "small": "cognitivecomputations/dolphin-2.9.4-llama3.1-8b",
    "mid":   "NousResearch/Hermes-3-Llama-3.1-8B",
    "large": "mistralai/Mistral-Small-24B-Base-2501",
    "huge":  "NousResearch/Hermes-3-Llama-3.1-70B",
}

#: Low-refusal starting points used by --uncensored. Dolphin and Hermes are
#: published with their refusal tuning removed; the Mistral entry is a *base*
#: model, which never had instruction-following alignment applied at all.
UNCENSORED_BASES = {
    "tiny":  "cognitivecomputations/Dolphin3.0-Llama3.2-3B",
    "small": "cognitivecomputations/dolphin-2.9.4-llama3.1-8b",
    "mid":   "NousResearch/Hermes-3-Llama-3.1-8B",
    "large": "mistralai/Mistral-Small-24B-Base-2501",
    "huge":  "NousResearch/Hermes-3-Llama-3.1-70B",
}

#: What each hardware tier can comfortably do when the user has not said.
#: The batch figures assume a 4096-token window and shrink for longer ones.
HARDWARE_PRESETS = {
    "cpu":   dict(batch_size=1, grad_accum=8,  four_bit=False, max_seq_len=4096),
    "tiny":  dict(batch_size=1, grad_accum=16, four_bit=True,  max_seq_len=4096),
    "small": dict(batch_size=1, grad_accum=8,  four_bit=True,  max_seq_len=4096),
    "mid":   dict(batch_size=2, grad_accum=4,  four_bit=True,  max_seq_len=8192),
    "large": dict(batch_size=4, grad_accum=2,  four_bit=False, max_seq_len=16384),
    "huge":  dict(batch_size=8, grad_accum=1,  four_bit=False, max_seq_len=32768),
}

#: Repos that ship heavy refusal training. A LoRA on your own documents will
#: not undo it, so --uncensored says so rather than quietly disappointing.
_SAFETY_TUNED_MARKERS = (
    "meta-llama/", "google/gemma", "microsoft/phi", "-instruct", "-it",
    "anthropic", "openai",
)


@dataclass(frozen=True)
class Algorithm:
    """One way of training the model, in the terms a user chooses it by."""

    key: str
    title: str
    blurb: str
    #: "4bit" and "none" force the model's precision; None leaves it to the GPU.
    quant: str | None = None
    #: The unsloth backend implements plain and rank-stabilised LoRA only.
    unsloth: bool = False
    #: Whether several GPUs can each hold a copy and train together.
    distributed: bool = True


AUTO_BLURB = "Picks the right one for this GPU and model."

#: Each entry learns, survives save/reload, and merges into plain weights on
#: both 16-bit and 4-bit bases, because a result that cannot become a GGUF is a
#: dead end here. Left out on purpose: LoHa and LoKr crash on 4-bit bases, IA3
#: barely moves the loss, and prefix/prompt tuning cannot be merged at all.
ALGORITHMS: dict[str, Algorithm] = {a.key: a for a in (
    Algorithm("qlora", "QLoRA", "Small add-on on a 4-bit model. Uses the least memory.",
              quant="4bit", unsloth=True),
    Algorithm("lora", "LoRA", "Small add-on on the full model. Needs far more memory.",
              quant="none", unsloth=True),
    Algorithm("dora", "DoRA", "LoRA that learns strength and direction separately. Slower."),
    Algorithm("rslora", "RS-LoRA", "LoRA that stays stable with a large add-on (--lora-r 64+).",
              unsloth=True),
    Algorithm("adalora", "AdaLoRA", "Starts with a large add-on, then prunes what matters least.",
              distributed=False),  # each GPU would prune differently
    Algorithm("full", "Full fine-tune", "Trains every weight. Needed for from-scratch models.",
              quant="none"),
)}


@dataclass(frozen=True)
class Optimizer:
    """An update rule, with the learning rate it needs if the user sets none."""

    key: str
    title: str
    lr: float
    #: Extra settings, in the form TrainingArguments.optim_args expects.
    settings: str | None = None


#: Adam's 2e-4 is far too small for the others: a run would finish cleanly
#: having learned next to nothing, so each carries its own default.
OPTIMIZERS: dict[str, Optimizer] = {o.key: o for o in (
    Optimizer("paged_adamw_8bit", "AdamW 8-bit", 2e-4),
    Optimizer("adamw_torch", "AdamW", 2e-4),
    Optimizer("adafactor", "Adafactor", 1e-3),
    Optimizer("rmsprop", "RMSprop", 1e-4),
    Optimizer("adagrad", "Adagrad", 1e-2),
    Optimizer("sgd", "SGD", 1e-2, settings="momentum=0.9"),
)}
DEFAULT_LR = 2e-4


def looks_safety_tuned(model: str) -> bool:
    lowered = (model or "").lower()
    if any(vendor in lowered for vendor in ("dolphin", "hermes", "uncensored", "abliterat")):
        return False
    return any(marker in lowered for marker in _SAFETY_TUNED_MARKERS)

# --------------------------------------------------------------------------- #
# RoPE / context-window scaling
# --------------------------------------------------------------------------- #


def _transformers_version() -> tuple[int, ...]:
    transformers = require("transformers", why="model loading")
    parts = []
    for piece in transformers.__version__.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts[:3])


def build_rope_scaling(
    kind: str,
    factor: float,
    original_max: int,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the ``config.rope_scaling`` dict for the installed transformers.

    ``linear``   Positions are divided by ``factor`` (Kaiokendev). Cheapest,
                 needs the most fine-tuning to recover quality.
    ``dynamic``  NTK-aware: base frequency scales with sequence length, so
                 short prompts behave exactly like the unscaled model.
    ``yarn``     NTK-by-parts + attention temperature. Best quality/step, and
                 the only one of the three that needs the original window.
    """
    kind = (kind or "none").lower()
    if kind in {"none", "off", ""}:
        return None
    if factor <= 1.0:
        raise PipelineError(f"--rope-factor must be > 1.0 for '{kind}' scaling (got {factor}).")

    # transformers >= 4.43 uses the "rope_type" key; older releases use "type".
    key = "rope_type" if _transformers_version() >= (4, 43) else "type"

    if kind == "linear":
        cfg: dict[str, Any] = {key: "linear", "factor": float(factor)}
    elif kind in {"dynamic", "ntk", "dynamic-ntk"}:
        cfg = {key: "dynamic", "factor": float(factor)}
    elif kind == "yarn":
        cfg = {
            key: "yarn",
            "factor": float(factor),
            "original_max_position_embeddings": int(original_max),
            # Defaults from the YaRN paper (Peng et al., 2023), used by most
            # community long-context fine-tunes.
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        }
    else:
        raise PipelineError(f"Unknown --rope-scaling '{kind}'. Choose: none, linear, dynamic, yarn.")
    if extra:
        cfg.update(extra)
    return cfg


def apply_context_scaling(config: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Mutate a loaded HF config in place to widen the context window.

    Returns a metadata dict recorded next to the adapter, so the GGUF stage can
    reproduce the same rope parameters at inference time.
    """
    native = int(getattr(config, "max_position_embeddings", 0) or 0)
    if native <= 0:
        native = 4096
        LOG.warning("Model config has no max_position_embeddings; assuming %d.", native)

    target = int(args.max_seq_len)
    # Transformers 5 keeps theta inside rope_parameters; older releases beside it.
    parameters = getattr(config, "rope_parameters", None)
    uses_parameters = hasattr(config, "rope_parameters")
    theta = (parameters or {}).get("rope_theta") or getattr(config, "rope_theta", None) or 10000.0
    if getattr(args, "rope_theta", None):
        theta = float(args.rope_theta)
    meta: dict[str, Any] = {
        "native_context": native,
        "target_context": target,
        "rope_scaling": None,
        "rope_theta": float(theta),
    }

    existing = parameters if uses_parameters else getattr(config, "rope_scaling", None)
    if existing and existing.get("rope_type", existing.get("type")) not in {None, "default"}:
        LOG.warning(
            "Base model already defines rope scaling (%s); it will be replaced by "
            "the requested scheme.", existing,
        )

    if target <= native and (args.rope_scaling in {None, "none"} or not args.rope_factor):
        console.print(f"[dim]Context {target} <= native {native}: no RoPE scaling needed.[/dim]")
        config.max_position_embeddings = max(native, target)
        return meta

    kind = args.rope_scaling
    if kind in {None, "none"} and target > native:
        kind = "yarn"
        LOG.info("Target context %d exceeds native %d; defaulting to YaRN scaling.", target, native)

    factor = float(args.rope_factor) if args.rope_factor else max(1.0, target / native)
    factor = math.ceil(factor * 100) / 100  # keep 2dp, always >= required

    scaling = build_rope_scaling(kind, factor, native)
    if scaling is not None:
        if uses_parameters:
            config.rope_parameters = {**scaling, "rope_theta": float(theta)}
            scaling = config.rope_parameters
        else:
            config.rope_scaling = scaling
        config.max_position_embeddings = max(target, int(native * factor))
        meta["rope_scaling"] = scaling
        meta["target_context"] = config.max_position_embeddings
        console.print(
            f"[green]Context scaling:[/green] {native} -> {config.max_position_embeddings} tokens "
            f"via [bold]{kind}[/bold] (factor {factor:g})"
        )
    if getattr(args, "rope_theta", None):
        if not uses_parameters:
            config.rope_theta = float(args.rope_theta)
        console.print(f"[green]RoPE theta override:[/green] {args.rope_theta:g}")
    return meta


# --------------------------------------------------------------------------- #
# Dataset: tokenise -> optional completion masking -> optional packing
# --------------------------------------------------------------------------- #

IGNORE_INDEX = -100


@dataclass
class TokenisedCorpus:
    blocks: list[dict[str, list[int]]] = field(default_factory=list)
    n_tokens: int = 0
    n_examples: int = 0
    n_truncated: int = 0
    n_refusals: int = 0

    def __len__(self) -> int:
        return len(self.blocks)


def _render_example(row: dict, tokenizer, *, train_on_completions: bool) -> tuple[str, str | None]:
    """Return ``(full_text, prompt_prefix_or_None)`` for one corpus row."""
    if "messages" in row and isinstance(row["messages"], list):
        if getattr(tokenizer, "chat_template", None) is None:
            # No template: fall back to a plain, explicit transcript.
            full = "\n".join(f"{m['role']}: {m['content']}" for m in row["messages"])
            prompt = None
            if train_on_completions and row["messages"]:
                prompt = "\n".join(
                    f"{m['role']}: {m['content']}" for m in row["messages"][:-1]
                ) + "\nassistant:"
            return full, prompt
        full = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                             add_generation_prompt=False)
        prompt = None
        if train_on_completions and len(row["messages"]) > 1:
            prompt = tokenizer.apply_chat_template(
                row["messages"][:-1], tokenize=False, add_generation_prompt=True
            )
        return full, prompt

    for key in ("text", "content", "body"):
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key], None
    raise PipelineError(
        "Corpus rows must contain 'text' or 'messages'. Offending row keys: "
        + ", ".join(sorted(row.keys()))
    )


def tokenise_corpus(
    path: str | Path,
    tokenizer,
    *,
    max_seq_len: int,
    packing: bool,
    train_on_completions: bool,
    limit: int | None = None,
    drop_refusals: bool = False,
) -> TokenisedCorpus:
    """Load JSONL -> token blocks ready for the collator."""
    rows = list(read_jsonl(path))
    if limit:
        rows = rows[:limit]
    if not rows:
        raise PipelineError(f"Corpus is empty: {path}")

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise PipelineError(
            "Tokenizer has no eos_token_id; set one explicitly before training "
            "(otherwise the model never learns to stop)."
        )

    corpus = TokenisedCorpus()
    stream_ids: list[int] = []
    stream_labels: list[int] = []

    progress = make_progress(transient=True)
    with progress:
        task = progress.add_task("Tokenising corpus", total=len(rows), extra="", rate="")
        for row in rows:
            full, prompt = _render_example(row, tokenizer, train_on_completions=train_on_completions)
            if drop_refusals:
                # For chat rows only the assistant turn matters; for raw text
                # the passage itself is what would be learned.
                target = full
                if isinstance(row.get("messages"), list) and row["messages"]:
                    target = str(row["messages"][-1].get("content", ""))
                if is_refusal(target):
                    corpus.n_refusals += 1
                    progress.advance(task)
                    continue
            ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            if not ids:
                progress.advance(task)
                continue
            ids = ids + [eos_id]
            labels = list(ids)
            if prompt is not None:
                prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
                prompt_len = min(prompt_len, len(labels) - 1)  # always keep >=1 target
                labels[:prompt_len] = [IGNORE_INDEX] * prompt_len

            corpus.n_examples += 1
            corpus.n_tokens += len(ids)

            if packing:
                stream_ids.extend(ids)
                stream_labels.extend(labels)
                while len(stream_ids) >= max_seq_len:
                    corpus.blocks.append(
                        {
                            "input_ids": stream_ids[:max_seq_len],
                            "labels": stream_labels[:max_seq_len],
                        }
                    )
                    del stream_ids[:max_seq_len]
                    del stream_labels[:max_seq_len]
            else:
                if len(ids) > max_seq_len:
                    corpus.n_truncated += 1
                    ids, labels = ids[:max_seq_len], labels[:max_seq_len]
                if all(lbl == IGNORE_INDEX for lbl in labels):
                    progress.advance(task)
                    continue  # nothing to learn from this example
                corpus.blocks.append({"input_ids": ids, "labels": labels})
            progress.update(task, advance=1, extra=f"{len(corpus.blocks):,} blocks")

    # Keep a final short block rather than discarding the tail of the corpus.
    if packing and stream_ids and (not corpus.blocks or len(stream_ids) >= max(64, max_seq_len // 8)):
        corpus.blocks.append({"input_ids": stream_ids, "labels": stream_labels})

    if not corpus.blocks:
        raise PipelineError(
            "Tokenisation produced zero training blocks - is --max-seq-len larger "
            "than every document, or did completion-masking remove all targets?"
        )
    return corpus


class BlockDataset:
    """Minimal map-style dataset (avoids a hard `datasets` dependency)."""

    def __init__(self, blocks: list[dict[str, list[int]]]):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.blocks[idx]


@dataclass
class CausalCollator:
    """Right-pads a batch and masks pad positions out of the loss."""

    pad_token_id: int
    pad_to_multiple_of: int = 8  # keeps tensor cores happy

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict:
        torch = require("torch", why="training")
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            max_len = int(math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of)

        input_ids, labels, attention = [], [], []
        for f in features:
            ids = list(f["input_ids"])
            lbl = list(f["labels"])
            pad = max_len - len(ids)
            attention.append([1] * len(ids) + [0] * pad)
            input_ids.append(ids + [self.pad_token_id] * pad)
            labels.append(lbl + [IGNORE_INDEX] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
# Live training progress
# --------------------------------------------------------------------------- #


def make_progress_callback(
    total_steps: int, tokens_per_step: int, planned_passes: int | None = None
):
    """Build a TrainerCallback that renders a detailed live training bar.

    ``planned_passes`` is how many times the whole dataset will be trained on,
    or None when a step limit (smoke test, --max-steps) is in charge instead.
    """
    transformers = require("transformers", why="training")

    class RichTrainCallback(transformers.TrainerCallback):
        def __init__(self) -> None:
            self.progress = make_progress()
            self.task = None
            self.total = total_steps
            self.loss_ema: float | None = None
            self.last_log: dict[str, Any] = {}
            self.t0 = time.time()
            self.best_eval: float | None = None
            self.passes: list[dict[str, Any]] = []
            self.current_pass = 0
            self.pass_loss = 0.0
            self.pass_steps = 0
            self.pass_t0 = self.t0
            self.last_logged_step = 0

        def on_train_begin(self, cfg, state, control, **kwargs):
            # The Trainer has the final word on the length of the run.
            self.total = state.max_steps if state.max_steps > 0 else total_steps
            self.last_logged_step = state.global_step
            self.progress.start()
            self.task = self.progress.add_task(
                "Training", total=self.total, extra="warming up", rate=""
            )
            self.t0 = time.time()

        def on_epoch_begin(self, cfg, state, control, **kwargs):
            self._finish_pass()
            self.current_pass = math.floor(state.epoch or 0) + 1
            self.pass_t0 = time.time()

        def on_epoch_end(self, cfg, state, control, **kwargs):
            # Log now, so the tail of this pass is not counted in the next one.
            control.should_log = True

        def on_log(self, cfg, state, control, logs=None, model=None, **kwargs):
            logs = logs or {}
            self.last_log = logs
            if "loss" in logs:
                loss = float(logs["loss"])
                self.loss_ema = loss if self.loss_ema is None else 0.9 * self.loss_ema + 0.1 * loss
                steps = max(state.global_step - self.last_logged_step, 1)
                self.pass_loss += loss * steps
                self.pass_steps += steps
                self.last_logged_step = state.global_step
            if "eval_loss" in logs:
                ev = float(logs["eval_loss"])
                self.best_eval = ev if self.best_eval is None else min(self.best_eval, ev)
            self._stop_if_diverged(logs, model, state)

        def _finish_pass(self) -> None:
            if not self.pass_steps:
                return
            loss = self.pass_loss / self.pass_steps
            seconds = time.time() - self.pass_t0
            self.passes.append({
                "pass": self.current_pass, "avg_loss": round(loss, 6),
                "steps": self.pass_steps, "seconds": round(seconds, 1),
            })
            if planned_passes:
                console.print(
                    f"[green]Pass {self.current_pass}/{planned_passes} complete[/green] "
                    f"- average loss {loss:.4f} ({seconds:.0f}s)"
                )
            self.pass_loss, self.pass_steps = 0.0, 0

        def _stop_if_diverged(self, logs: dict[str, Any], model: Any, state: Any) -> None:
            """End a run whose weights are NaN instead of letting it "succeed".

            The Trainer's NaN filter reports the loss as 0, so without this a
            destroyed model is trained to the end and saved with exit code 0.
            """
            try:
                grad_norm = float(logs.get("grad_norm", 0.0))
            except (TypeError, ValueError):
                return
            if math.isfinite(grad_norm) or model is None:
                return
            # fp16's GradScaler skips a bad step by itself, so a bad norm alone
            # proves nothing: only weights that are actually damaged are fatal.
            if all(p.isfinite().all() for p in model.parameters() if p.requires_grad):
                return
            self.progress.stop()
            raise PipelineError(
                f"Training diverged at step {state.global_step}: the weights became NaN, "
                "so nothing was saved.\n"
                "    Try a lower learning rate (--lr) or a different optimiser (--optim)."
            )

        def on_step_end(self, cfg, state, control, **kwargs):
            if self.task is None:
                return
            elapsed = max(time.time() - self.t0, 1e-6)
            tok_s = (state.global_step * tokens_per_step) / elapsed
            bits = []
            if planned_passes:
                bits.append(f"pass {max(self.current_pass, 1)}/{planned_passes}")
            if self.loss_ema is not None:
                bits.append(f"loss {self.loss_ema:.4f}")
            if "grad_norm" in self.last_log:
                try:
                    bits.append(f"gn {float(self.last_log['grad_norm']):.2f}")
                except (TypeError, ValueError):
                    pass
            if "learning_rate" in self.last_log:
                bits.append(f"lr {float(self.last_log['learning_rate']):.2e}")
            if self.best_eval is not None:
                bits.append(f"eval {self.best_eval:.4f}")
            if not planned_passes:
                bits.append(f"ep {state.epoch or 0:.2f}")
            bits.append(f"{tok_s:,.0f} tok/s")
            bits.append(f"vram {gpu_mem_str()}")
            self.progress.update(self.task, completed=state.global_step, extra=" | ".join(bits))

        def on_train_end(self, cfg, state, control, **kwargs):
            self._finish_pass()
            if self.task is not None:
                self.progress.update(self.task, completed=self.total)
            self.progress.stop()

    return RichTrainCallback()


#: The longest a single cooling pause may last. In a multi-GPU run the other
#: GPUs wait for this one, and their link gives up after ten minutes.
MAX_COOLING_S = 8 * 60


def make_thermal_callback(limit: int):
    """Pause training while the GPU is too hot, then carry on where it stopped.

    A laptop runs its GPU flat out for hours during training, with nothing but
    a small fan to shed the heat. Pausing costs a few minutes; overheating
    costs throttling at best and the hardware at worst.
    """
    transformers = require("transformers", why="training")

    class ThermalGuard(transformers.TrainerCallback):
        def __init__(self) -> None:
            self.checked = 0.0

        def on_step_end(self, cfg, state, control, **kwargs):
            if time.time() - self.checked < 15:
                return
            self.checked = time.time()
            hottest = max(gpu_temperatures(), default=0)
            if hottest < limit:
                return
            resume_at = limit - 10
            console.print(
                f"[yellow]GPU at {hottest} C (limit {limit} C) - pausing until it cools "
                f"to {resume_at} C.[/yellow]"
            )
            start = time.time()
            while hottest > resume_at and time.time() - start < MAX_COOLING_S:
                time.sleep(5)
                hottest = max(gpu_temperatures(), default=0)
            if hottest > resume_at:
                LOG.warning("GPU still at %d C after %d min; resuming anyway.",
                            hottest, MAX_COOLING_S // 60)
            else:
                console.print(f"[green]Cooled to {hottest} C in {time.time() - start:.0f}s - resuming.[/green]")
            self.checked = time.time()

    return ThermalGuard()


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #


def detect_target_modules(model) -> list[str]:
    """All linear projection leaf names, excluding the output head."""
    skip = {"lm_head", "score", "classifier", "embed_out", "output_layer"}
    names: set[str] = set()
    for full_name, module in model.named_modules():
        cls = type(module).__name__
        if "Linear" not in cls:
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf in skip or not leaf:
            continue
        names.add(leaf)
    if not names:
        raise PipelineError("Could not auto-detect LoRA target modules; pass --target-modules.")
    return sorted(names)


def resolve_base_model(spec: str, *, offline: bool) -> str:
    """Return something ``from_pretrained`` can open without a network call.

    A local directory is used as-is. A repo id is looked up in ``models/``
    first; only when running online is the id passed through for the hub to
    resolve.
    """
    from persmodel import fetch

    path = Path(spec).expanduser()
    if path.is_dir():
        if not fetch.has_weights(path):
            raise PipelineError(
                f"'{path}' has no weight files - it looks like a tokenizer-only "
                f"download.\n    Re-fetch it:  python -m persmodel.fetch <repo-id> --force"
            )
        return str(path.resolve())

    cached = fetch.local_path(spec)
    if fetch.is_complete(cached):
        console.print(f"[green]Using local weights:[/green] {cached}")
        return str(cached.resolve())

    if offline:
        available = fetch.list_usable()
        listing = ("\n    Available offline: " + ", ".join(available)) if available else ""
        raise PipelineError(explain_missing_local(spec, what="base model") + listing)

    return spec


def load_backend_hf(args: argparse.Namespace) -> tuple[Any, Any, dict]:
    """transformers + peft + bitsandbytes path."""
    torch = require("torch", why="training")
    transformers = require("transformers", why="training")
    peft = require("peft", why="LoRA adapters")

    gpu = primary_gpu()
    use_bf16 = bool(gpu and gpu.supports_bf16) and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if args.full and not use_bf16:
        # fp16 weights trained directly go NaN almost at once: Adam's 1e-8
        # epsilon rounds to zero, and GradScaler refuses fp16 gradients.
        compute_dtype = torch.float32

    config = transformers.AutoConfig.from_pretrained(
        args.base_model, trust_remote_code=args.trust_remote_code, **hf_local_only()
    )
    ctx_meta = apply_context_scaling(config, args)

    quant_config = None
    if args.load_in_4bit or args.load_in_8bit:
        require("bitsandbytes", why="4/8-bit quantisation")
        if args.load_in_4bit:
            quant_config = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            quant_config = transformers.BitsAndBytesConfig(load_in_8bit=True)

    attn_impl = args.attn_implementation
    if attn_impl == "auto":
        if has_module("flash_attn") and gpu and gpu.supports_flash_attn2 and not args.load_in_8bit:
            attn_impl = "flash_attention_2"
        else:
            attn_impl = "sdpa"
    console.print(f"[dim]Attention implementation: {attn_impl}; compute dtype: {compute_dtype}[/dim]")

    device_map = args.device_map
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank >= 0:
        # Each process of a multi-GPU run holds its own full copy on its own GPU.
        device_map = {"": local_rank if torch.cuda.is_available() else "cpu"}
    elif device_map == "auto" and torch.cuda.is_available() and torch.cuda.device_count() == 1:
        # "auto" may spill layers to CPU/disk, which silently destroys training
        # throughput. With one GPU, pin everything to it and fail loudly on OOM.
        device_map = {"": 0}

    load_kwargs: dict[str, Any] = dict(
        config=config,
        quantization_config=quant_config,
        device_map=device_map,
        attn_implementation=attn_impl,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    # transformers renamed torch_dtype -> dtype in 4.56; support both.
    dtype_key = "dtype" if _transformers_version() >= (4, 56) else "torch_dtype"
    load_kwargs[dtype_key] = compute_dtype

    with console.status(f"[cyan]Loading base model {args.base_model} ..."):
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.base_model, **load_kwargs, **hf_local_only()
        )
    model.config.use_cache = False  # incompatible with gradient checkpointing

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.tokenizer or args.base_model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
        **hf_local_only(),
    )
    if tokenizer.pad_token_id is None:
        # Never reuse EOS as PAD without masking: it teaches the model to emit
        # endless EOS. We add a real pad token and resize if needed.
        if tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
            model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = "right"

    if quant_config is not None:
        model = peft.prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    if args.full:
        # A randomly-initialised model has nothing to adapt: LoRA would freeze
        # the noise and train a low-rank delta on top of it.
        model.train()
        for param in model.parameters():
            param.requires_grad_(True)
        console.print("[magenta]Full fine-tune:[/magenta] every parameter is trainable.")
        return model, tokenizer, ctx_meta

    if args.algorithm == "adalora":
        return model, tokenizer, ctx_meta  # wrapped in run(), once the step count is known

    targets = args.target_modules or detect_target_modules(model)
    console.print(f"[dim]LoRA target modules: {', '.join(targets)}[/dim]")
    lora_config = peft.LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(targets),
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
        modules_to_save=args.modules_to_save or None,
    )
    model = peft.get_peft_model(model, lora_config)
    return model, tokenizer, ctx_meta


def apply_adalora(model: Any, args: argparse.Namespace, total_steps: int) -> Any:
    """Wrap ``model`` for AdaLoRA, whose rank schedule must know the run's length."""
    peft = require("peft", why="AdaLoRA")
    settle = max(1, total_steps // 10) if total_steps > 1 else 0
    warmup = total_steps // 10
    config = peft.AdaLoraConfig(
        init_r=args.lora_r,
        target_r=max(1, args.lora_r // 2),
        tinit=warmup,
        tfinal=settle,
        deltaT=max(1, (total_steps - warmup - settle) // 10),
        total_step=total_steps,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(args.target_modules or detect_target_modules(model)),
        modules_to_save=args.modules_to_save or None,
    )
    return peft.get_peft_model(model, config)


def make_adalora_callback():
    """Have AdaLoRA re-divide its rank budget after every optimiser step."""
    transformers = require("transformers", why="training")

    class AdaLoraCallback(transformers.TrainerCallback):
        def on_optimizer_step(self, cfg, state, control, model=None, **kwargs):
            # Reads the gradients, which the Trainer clears straight after this.
            model.base_model.update_and_allocate(state.global_step)

    return AdaLoraCallback()


def load_backend_unsloth(args: argparse.Namespace) -> tuple[Any, Any, dict]:
    """Unsloth path: faster kernels, automatic RoPE extension."""
    unsloth = require("unsloth", why="the unsloth backend")
    torch = require("torch", why="training")
    from unsloth import FastLanguageModel  # noqa: PLC0415

    console.print("[green]Backend:[/green] unsloth (fused kernels, auto RoPE scaling)")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,  # auto: bf16 on Ampere+, fp16 otherwise
        load_in_4bit=bool(args.load_in_4bit),
        trust_remote_code=args.trust_remote_code,
        **hf_local_only(),
    )
    native = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    ctx_meta = {
        "native_context": native,
        "target_context": args.max_seq_len,
        "rope_scaling": getattr(model.config, "rope_scaling", None),
        "rope_theta": float(getattr(model.config, "rope_theta", 10000.0) or 10000.0),
        "backend": "unsloth",
    }
    targets = args.target_modules or [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ]
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,  # 0 enables unsloth's fast path
        bias="none",
        target_modules=list(targets),
        use_gradient_checkpointing="unsloth" if args.gradient_checkpointing else False,
        use_rslora=args.use_rslora,
        random_state=args.seed,
        max_seq_length=args.max_seq_len,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    return model, tokenizer, ctx_meta


# --------------------------------------------------------------------------- #
# Using the whole machine
# --------------------------------------------------------------------------- #


def weights_gb_at_16bit(model_dir: str | Path) -> float:
    """Size of a model's weights in 16-bit, read from what is on disk."""
    path = Path(model_dir)
    files = list(path.glob("*.safetensors")) or [
        p for p in path.glob("*.bin") if p.name != "training_args.bin"
    ]
    size = sum(p.stat().st_size for p in files) / 2**30
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return size
    dtype = str(config.get("torch_dtype") or config.get("dtype") or "")
    return size / 2 if "32" in dtype else size


def gpu_gb_needed(size_16bit: float, *, four_bit: bool, full: bool) -> float:
    """Rough VRAM to train: weights, plus gradients, optimiser state and workspace."""
    weights = size_16bit * (0.35 if four_bit else 1.0)
    return weights * (3.0 if full else 1.25) + 1.0


@dataclass(frozen=True)
class GpuPlan:
    """``single``: one GPU. ``ddp``: each GPU trains its own copy, for speed.
    ``pool``: one copy split across GPUs, for a model too big for any one."""

    mode: str
    devices: tuple[int, ...]


def plan_gpus(gpus: Sequence[GPUInfo], requested: Any, needed_gb: float, *, can_distribute: bool) -> GpuPlan:
    """Decide how a run uses the GPUs. ``requested`` is 'auto' or a count."""
    ranked = sorted(gpus, key=lambda g: -g.total_gb)
    if requested == "auto":
        # A run moves at the pace of its slowest card, so leave out weak ones.
        chosen = [g for g in ranked if g.total_gb >= 0.8 * ranked[0].total_gb]
    else:
        chosen = ranked[: max(1, int(requested))]
    if needed_gb > min(g.total_gb for g in chosen):
        spread = ranked if requested == "auto" else chosen
        if len(spread) > 1:
            return GpuPlan("pool", tuple(g.index for g in spread))
        return GpuPlan("single", (chosen[0].index,))
    if len(chosen) > 1 and can_distribute:
        return GpuPlan("ddp", tuple(g.index for g in chosen))
    return GpuPlan("single", (chosen[0].index,))


def launch_workers(plan: GpuPlan, argv: Sequence[str]) -> int:
    """Run this same command again, restricted to the planned GPUs.

    The workers stay in this process group, so aborting from the console or
    pressing Ctrl-C stops all of them together.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    names = [v.strip() for v in visible.split(",")] if visible else None
    selected = [names[i] if names else str(i) for i in plan.devices]
    ranks = len(selected) if plan.mode == "ddp" else 1
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    workers: list[subprocess.Popen] = []
    for rank in range(ranks):
        env = {
            **os.environ,
            "PERSMODEL_WORKER": "1",
            "PERSMODEL_GPU_PLAN": f"{len(selected)} GPU(s), {plan.mode}",
            "CUDA_VISIBLE_DEVICES": ",".join(selected),
        }
        if plan.mode == "ddp":
            env.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(ranks),
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        keep: tuple[int, ...] = ()
        if rank == 0 and os.environ.get("PERSMODEL_EVENT_FD"):
            keep = (int(os.environ["PERSMODEL_EVENT_FD"]),)
        elif rank > 0:
            env.pop("PERSMODEL_EVENT_FD", None)
            env["PERSMODEL_JSON_PROGRESS"] = "0"
        workers.append(subprocess.Popen(
            [sys.executable, "-u", "-m", "persmodel.finetune", *argv], env=env, pass_fds=keep,
        ))

    # One failed worker leaves the others waiting for it forever.
    code = 0
    try:
        while workers:
            for worker in list(workers):
                result = worker.poll()
                if result is None:
                    continue
                workers.remove(worker)
                if result != 0:
                    code = code or result
                    for other in workers:
                        other.terminate()
            time.sleep(0.2)
    finally:
        for worker in workers:
            worker.terminate()
    return code


def resolve_algorithm(args: argparse.Namespace, explicit: set[str]) -> Algorithm:
    """Settle --algorithm, and the older switches it supersedes, into one choice.

    Runs after the GPU defaults, so ``auto`` can use what they decided.
    Contradictions are refused rather than guessed at: only flags the user
    actually typed count, so a YAML default can never cause one.
    """
    chosen = args.algorithm
    older = "full" if args.full else "dora" if args.use_dora else "rslora" if args.use_rslora else None
    if chosen != "auto" and older not in (None, chosen):
        flag = {"full": "--full", "dora": "--use-dora", "rslora": "--use-rslora"}[older]
        raise PipelineError(f"--algorithm {chosen} conflicts with {flag}. Use one or the other.")

    scratch_built = (Path(args.base_model) / "persmodel_scratch.json").exists()
    key = chosen if chosen != "auto" else older
    if key is None:
        key = "full" if scratch_built else "qlora" if args.load_in_4bit else "lora"
    algo = ALGORITHMS[key]

    if (chosen != "auto" or key == "full") and algo.quant is not None:
        typed_4bit = "load_in_4bit" in explicit and args.load_in_4bit
        typed_no_4bit = "load_in_4bit" in explicit and not args.load_in_4bit
        typed_8bit = "load_in_8bit" in explicit and args.load_in_8bit
        clashes = (
            [("--no-4bit", typed_no_4bit), ("--load-in-8bit", typed_8bit)]
            if algo.quant == "4bit"
            else [("--load-in-4bit", typed_4bit), ("--load-in-8bit", typed_8bit)]
        )
        for flag, typed in clashes:
            if typed:
                raise PipelineError(f"{algo.title} cannot be combined with {flag}.")
        args.load_in_4bit, args.load_in_8bit = algo.quant == "4bit", False

    if scratch_built and key != "full":
        LOG.warning(
            "%s was built from scratch and knows nothing yet. %s only trains a small "
            "add-on over those random weights; use --algorithm full.",
            args.base_model, algo.title,
        )

    args.algorithm = algo.key
    args.full = algo.key == "full"
    args.use_dora = args.use_dora or algo.key == "dora"
    args.use_rslora = args.use_rslora or algo.key == "rslora"
    return algo


def choose_backend(args: argparse.Namespace, algo: Algorithm) -> str:
    if not algo.unsloth:
        if args.backend == "unsloth":
            raise PipelineError(f"The unsloth backend cannot run {algo.title}. Use --backend hf.")
        return "hf"
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        return "hf"  # the multi-GPU path is built and tested on this backend only
    if args.backend != "auto":
        return args.backend
    if has_module("unsloth"):
        return "unsloth"
    return "hf"


# --------------------------------------------------------------------------- #
# Merge helper
# --------------------------------------------------------------------------- #


def _restore_trained_context(config: Any, adapter_dir: Path) -> None:
    """Give merged weights the context window they were trained with.

    The base model's config knows nothing about the scaling used in training,
    so without this the GGUF would run on position encodings the weights never saw.
    """
    try:
        record = json.loads((adapter_dir / "persmodel_training.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    context = record.get("context") or {}
    scaling = context.get("rope_scaling")
    if not scaling:
        return
    if hasattr(config, "rope_parameters"):
        config.rope_parameters = scaling
    else:
        config.rope_scaling = scaling
    config.max_position_embeddings = int(context["target_context"])
    kind = scaling.get("rope_type", scaling.get("type"))
    if kind not in {"linear", "yarn"}:
        LOG.warning(
            "'%s' scaling cannot be stored in a GGUF, so llama.cpp will not apply it. "
            "Use linear or yarn if you plan to run this model as a GGUF.", kind,
        )


def merge_adapter(base_model: str, adapter_dir: str | Path, out_dir: str | Path,
                  *, trust_remote_code: bool = False) -> Path:
    """Merge a LoRA adapter into fp16 base weights on CPU (VRAM-independent).

    GGUF conversion needs a dense model; merging on CPU keeps this step
    possible on the same laptop that trained the adapter.
    """
    torch = require("torch", why="merging")
    transformers = require("transformers", why="merging")
    peft = require("peft", why="merging")

    out_dir = ensure_dir(out_dir)
    console.print(f"[cyan]Merging adapter into base weights on CPU (this is RAM-heavy)...[/cyan]")
    dtype_key = "dtype" if _transformers_version() >= (4, 56) else "torch_dtype"
    with timer("merge"):
        base = transformers.AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
            **hf_local_only(),
            **{dtype_key: torch.float16},
        )
        merged = peft.PeftModel.from_pretrained(base, str(adapter_dir), device_map={"": "cpu"})
        merged = merged.merge_and_unload()
        _restore_trained_context(merged.config, Path(adapter_dir))
        merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4GB")

        tok = transformers.AutoTokenizer.from_pretrained(
            str(adapter_dir) if (Path(adapter_dir) / "tokenizer_config.json").exists() else base_model,
            trust_remote_code=trust_remote_code,
            **hf_local_only(),
        )
        tok.save_pretrained(str(out_dir))
    console.print(f"[green]Merged model saved:[/green] {out_dir}")
    return Path(out_dir)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show defaults, and keep the epilog's table on separate lines."""


def _train_times(text: str) -> int:
    """--times is a count of whole passes; "half a time" has no plain meaning."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _gpu_count(text: str) -> Any:
    if text == "auto":
        return text
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be 'auto' or a whole number from 1")
    return int(text)


def _choices_help() -> str:
    lines = ["algorithms (--algorithm):", f"  {'auto':<9} {AUTO_BLURB}"]
    lines += [f"  {a.key:<9} {a.blurb}" for a in ALGORITHMS.values()]
    lines += ["", "optimisers (--optim):", "  auto               Best available for this machine."]
    lines += [f"  {o.key:<18} {o.title} (learning rate {o.lr:g} unless --lr is set)"
              for o in OPTIMIZERS.values()]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.finetune",
        description="Context-scaled fine-tuning of a local base model.",
        epilog=_choices_help(),
        formatter_class=_HelpFormatter,
    )
    g = p.add_argument_group("data")
    g.add_argument("--dataset", required=True, help="Training JSONL from stage 1.")
    g.add_argument("--eval-dataset", default=None, help="Optional held-out JSONL (e.g. *.val.jsonl).")
    g.add_argument("--limit", type=int, default=None, help="Use only the first N rows (debugging).")
    g.add_argument("--no-packing", dest="packing", action="store_false",
                   help="One example per sample instead of concatenated packing.")
    g.add_argument("--train-on-completions", action="store_true",
                   help="For chat data: mask prompt tokens out of the loss.")

    g = p.add_argument_group("model")
    g.add_argument("--base-model", default=None, help="HF repo id or local path.")
    g.add_argument("--tokenizer", default=None, help="Override tokenizer id (defaults to base model).")
    g.add_argument("--backend", choices=["auto", "unsloth", "hf"], default="auto")
    g.add_argument("--load-in-4bit", action="store_true", help="QLoRA NF4 (default on <=16 GB VRAM).")
    g.add_argument("--load-in-8bit", action="store_true")
    g.add_argument("--no-4bit", dest="load_in_4bit", action="store_false", help="Force 16-bit LoRA.")
    g.add_argument("--device-map", default="auto")
    g.add_argument("--gpus", type=_gpu_count, default="auto",
                   help="How many GPUs to use. 'auto' uses every well-matched GPU.")
    g.add_argument("--max-gpu-temp", type=int, default=83,
                   help="Pause training while any GPU is at or above this many degrees C, "
                        "until it cools 10 degrees. 0 turns the guard off.")
    g.add_argument("--attn-implementation", default="auto",
                   choices=["auto", "sdpa", "eager", "flash_attention_2"])
    g.add_argument("--trust-remote-code", action="store_true")
    g.add_argument("--uncensored", action="store_true",
                   help="Target a low-refusal model: pick an uncensored base when "
                        "--base-model is omitted, drop refusal-shaped examples from the "
                        "corpus, and warn if the chosen base is heavily safety-tuned.")
    g.add_argument("--keep-refusals", dest="drop_refusals", action="store_const", const=False,
                   default=None, help="Keep refusal-shaped training examples.")

    g = p.add_argument_group("context scaling")
    g.add_argument("--max-seq-len", type=int, default=None,
                   help="Training/target context length. Unset: what suits this GPU, "
                        "up to the model's own window.")
    g.add_argument("--rope-scaling", default="none",
                   choices=["none", "linear", "dynamic", "yarn"])
    g.add_argument("--rope-factor", type=float, default=None,
                   help="Scaling factor; default = max_seq_len / native context.")
    g.add_argument("--rope-theta", type=float, default=None, help="Override RoPE base frequency.")

    g = p.add_argument_group("lora")
    g.add_argument("--lora-r", type=int, default=32)
    g.add_argument("--lora-alpha", type=int, default=64)
    g.add_argument("--lora-dropout", type=float, default=0.0)
    g.add_argument("--target-modules", nargs="*", default=None)
    g.add_argument("--modules-to-save", nargs="*", default=None)
    g.add_argument("--use-rslora", action="store_true", help="Same as --algorithm rslora.")
    g.add_argument("--use-dora", action="store_true", help="Same as --algorithm dora.")
    g.add_argument("--full", action="store_true", help="Same as --algorithm full.")

    g = p.add_argument_group("how it trains")
    g.add_argument("--algorithm", choices=["auto", *ALGORITHMS], default="auto",
                   help="Training method; the table at the end explains each.")
    g.add_argument("--times", dest="epochs", type=_train_times, default=2, metavar="N",
                   help="How many times to train on the whole dataset. Each pass continues "
                        "from the one before, so the result is one model trained N times.")
    g.add_argument("--epochs", dest="epochs", type=float, default=argparse.SUPPRESS,
                   help="Same as --times, but allows a fraction (0.5 = half the dataset).")
    g.add_argument("--max-steps", type=int, default=-1, help="Overrides --epochs when > 0.")
    g.add_argument("--batch-size", type=int, default=None, help="Per-device micro-batch.")
    g.add_argument("--grad-accum", type=int, default=None)
    g.add_argument("--lr", type=float, default=None,
                   help="Learning rate. Unset: whatever suits the optimiser (2e-4 for AdamW).")
    g.add_argument("--lr-scheduler", default="cosine",
                   choices=["cosine", "linear", "constant", "constant_with_warmup", "cosine_with_restarts"])
    g.add_argument("--warmup-ratio", type=float, default=0.03)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--optim", default="auto", help="Update rule; the table at the end lists them.")
    g.add_argument("--neftune-alpha", type=float, default=0.0, help="NEFTune noise (5-10 helps small corpora).")
    g.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                   action="store_false", help="Faster, much more VRAM.")
    g.add_argument("--seed", type=int, default=3407)

    g = p.add_argument_group("output")
    g.add_argument("--output", "-o", default="out/adapters/personal-v1")
    g.add_argument("--save-steps", type=int, default=200)
    g.add_argument("--save-total-limit", type=int, default=3)
    g.add_argument("--logging-steps", type=int, default=5)
    g.add_argument("--eval-steps", type=int, default=200)
    g.add_argument("--resume-from", default=None, help="Checkpoint dir to resume from.")
    g.add_argument("--merge-out", default=None, help="Also merge the adapter into fp16 weights here.")
    g.add_argument("--smoke-test", action="store_true",
                   help="Run 3 steps on a tiny slice to validate the whole path, then exit.")
    p.add_argument("--config", default=None, help="YAML config (section: finetune).")
    p.add_argument("--verbose", "-v", action="store_true")
    add_offline_flags(p)
    p.set_defaults(packing=True, gradient_checkpointing=True, load_in_4bit=None)
    return p


def resolve_hardware_defaults(args: argparse.Namespace, profile: str) -> None:
    """Fill in VRAM-appropriate defaults for anything left unset."""
    presets = HARDWARE_PRESETS[profile]
    args.precision_is_automatic = args.load_in_4bit is None and not args.load_in_8bit
    if args.load_in_4bit is None:
        args.load_in_4bit = presets["four_bit"] and not args.load_in_8bit
    if args.base_model is None:
        tier = profile if profile != "cpu" else "tiny"
        table = UNCENSORED_BASES if getattr(args, "uncensored", False) else SUGGESTED_BASES
        args.base_model = table[tier]
        console.print(
            f"[yellow]No --base-model given; defaulting to {args.base_model} "
            f"for this GPU tier.[/yellow]"
        )
    if args.optim in (None, "auto"):
        # Paged optimisers exist to spare VRAM; on the CPU they only warn.
        paged = has_module("bitsandbytes") and profile != "cpu"
        args.optim = "paged_adamw_8bit" if paged else "adamw_torch"
    if args.lr is None:
        known = OPTIMIZERS.get(args.optim)
        args.lr = known.lr if known else DEFAULT_LR


def fit_to_model(args: argparse.Namespace, profile: str, gpus: Sequence[GPUInfo]) -> None:
    """Fill the defaults that depend on both this machine and this model."""
    presets = HARDWARE_PRESETS[profile]
    if args.max_seq_len is None:
        args.max_seq_len = presets["max_seq_len"]
        with contextlib.suppress(OSError, ValueError, TypeError):
            config = json.loads((Path(args.base_model) / "config.json").read_text(encoding="utf-8"))
            native = int(config.get("max_position_embeddings") or 0)
            if native:  # an automatic default must never trigger context scaling
                args.max_seq_len = min(args.max_seq_len, native)
    if args.batch_size is None:
        args.batch_size = max(1, presets["batch_size"] // max(1, args.max_seq_len // 4096))
    if args.grad_accum is None:
        args.grad_accum = presets["grad_accum"]

    # A top-tier card can still be too small for a very large model at 16-bit.
    if gpus and args.precision_is_automatic and not args.load_in_4bit and args.algorithm == "auto":
        size = weights_gb_at_16bit(args.base_model)
        largest = max(g.total_gb for g in gpus)
        if gpu_gb_needed(size, four_bit=False, full=False) > largest >= gpu_gb_needed(size, four_bit=True, full=False):
            args.load_in_4bit = True


def run(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    explicit = explicit_cli_dests(parser, argv)
    config = load_config(args.config, "finetune")
    # YAML may use the friendlier spelling, as the command line does.
    if "times" in config:
        config["epochs"] = config.pop("times")
    args = apply_config_defaults(args, config, explicit=explicit)
    setup_logging(args.verbose, logfile="logs/finetune.log")
    if not isinstance(args.epochs, (int, float)) or args.epochs <= 0:
        raise PipelineError(f"The number of training times must be above 0, got {args.epochs!r}.")
    # Before torch/transformers are imported: the hub reads these at import.
    offline = apply_offline(args)
    is_worker = bool(os.environ.get("PERSMODEL_WORKER"))
    if not is_worker:
        banner("Stage 2 - Context-scaled fine-tuning", "LoRA / QLoRA with RoPE window extension")
        offline_banner()

    torch = require("torch", why="training")
    transformers = require("transformers", why="training")
    profile = print_environment(show=not is_worker)
    resolve_hardware_defaults(args, profile)
    seed = set_seed(args.seed)

    # Checked here so a typo costs a second, not a full model load.
    from transformers.training_args import OptimizerNames  # noqa: PLC0415

    if args.optim not in {name.value for name in OptimizerNames}:
        raise PipelineError(f"Unknown optimiser '{args.optim}'. Try one of: {', '.join(OPTIMIZERS)}.")

    if args.smoke_test:
        args.max_steps, args.limit = 3, min(args.limit or 32, 32)
        args.save_steps, args.eval_steps, args.logging_steps = 10_000, 10_000, 1
        console.print("[yellow]Smoke test: 3 steps on <=32 rows. Training times are ignored.[/yellow]")
    elif args.max_steps and args.max_steps > 0 and "epochs" in explicit:
        LOG.warning("--max-steps %d is in charge, so --times/--epochs is ignored.", args.max_steps)

    if args.uncensored:
        if args.drop_refusals is None:
            args.drop_refusals = True
        console.print(
            "[magenta]Uncensored mode:[/magenta] refusal-shaped examples are dropped "
            "from the corpus so the model does not learn to decline."
        )
        if looks_safety_tuned(args.base_model):
            LOG.warning(
                "'%s' ships heavy refusal training. A LoRA on your own documents will "
                "not remove it - start from an uncensored base such as %s.",
                args.base_model, UNCENSORED_BASES["small"],
            )
    if args.drop_refusals is None:
        args.drop_refusals = False

    args.base_model = resolve_base_model(args.base_model, offline=offline)
    gpus = [g for g in gpu_info() if g.capability is not None]
    fit_to_model(args, profile, gpus)
    algo = resolve_algorithm(args, explicit)

    if gpus and not is_worker:
        needed = gpu_gb_needed(weights_gb_at_16bit(args.base_model),
                               four_bit=bool(args.load_in_4bit), full=algo.key == "full")
        plan = plan_gpus(gpus, args.gpus, needed,
                         can_distribute=algo.distributed and args.backend != "unsloth")
        largest = max(g.total_gb for g in gpus)
        if plan.mode == "single" and needed > largest:
            # Said now, before minutes of loading end in "CUDA out of memory".
            LOG.warning(
                "This model needs roughly %.1f GB of GPU memory to train this way, and the "
                "GPU has %.1f GB. Expect an out-of-memory error. Try a smaller model "
                "(about 3B parameters fits 6 GB), --algorithm qlora, or a shorter --max-seq-len.",
                needed, largest,
            )
        if plan.mode == "ddp" or len(plan.devices) < len(gpus):
            console.print(f"[green]Using {len(plan.devices)} of {len(gpus)} GPU(s)[/green] ({plan.mode})")
            return launch_workers(plan, argv)

    backend = choose_backend(args, algo)
    with timer("model load"):
        if backend == "unsloth":
            try:
                model, tokenizer, ctx_meta = load_backend_unsloth(args)
            except Exception as exc:
                LOG.warning("Unsloth backend failed (%s); falling back to transformers.", exc)
                free_cuda()
                backend = "hf"
                model, tokenizer, ctx_meta = load_backend_hf(args)
        else:
            model, tokenizer, ctx_meta = load_backend_hf(args)

    with timer("tokenisation"):
        train_corpus = tokenise_corpus(
            args.dataset, tokenizer,
            max_seq_len=args.max_seq_len, packing=args.packing,
            train_on_completions=args.train_on_completions, limit=args.limit,
            drop_refusals=args.drop_refusals,
        )
        eval_corpus = None
        if args.eval_dataset and Path(args.eval_dataset).exists():
            eval_corpus = tokenise_corpus(
                args.eval_dataset, tokenizer,
                max_seq_len=args.max_seq_len, packing=args.packing,
                train_on_completions=args.train_on_completions,
                limit=min(args.limit or 512, 512),
            )

    effective_batch = args.batch_size * args.grad_accum
    # The Trainer's own arithmetic: a part-filled final batch is still a step.
    ranks = int(os.environ.get("WORLD_SIZE", 1))
    effective_batch *= ranks
    steps_per_pass = max(
        1, math.ceil(math.ceil(math.ceil(len(train_corpus) / ranks) / args.batch_size) / args.grad_accum)
    )
    step_limited = bool(args.max_steps and args.max_steps > 0)
    total_steps = args.max_steps if step_limited else math.ceil(steps_per_pass * args.epochs)
    total_steps = max(total_steps, 1)
    tokens_per_step = effective_batch * args.max_seq_len

    if algo.key == "adalora":
        model = apply_adalora(model, args, total_steps)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    console.print(
        f"[green]Trainable:[/green] {trainable/1e6:.2f}M / {total/1e6:.1f}M params "
        f"({100*trainable/max(total,1):.3f}%)"
    )

    table = Table(title="Training plan", title_style="bold cyan", show_header=False, box=None)
    table.add_column(style="dim", justify="right")
    table.add_column(style="bold")
    table.add_row("backend", backend)
    if os.environ.get("PERSMODEL_GPU_PLAN"):
        table.add_row("gpus", os.environ["PERSMODEL_GPU_PLAN"])
    table.add_row("base model", str(args.base_model))
    table.add_row("quantisation", "4-bit NF4" if args.load_in_4bit else ("8-bit" if args.load_in_8bit else "16-bit"))
    table.add_row("context", f"{ctx_meta.get('native_context')} -> {ctx_meta.get('target_context')} "
                             f"({args.rope_scaling})")
    table.add_row("train blocks", f"{len(train_corpus):,} ({train_corpus.n_tokens:,} source tokens)")
    if train_corpus.n_refusals:
        table.add_row("refusals dropped", f"[magenta]{train_corpus.n_refusals:,}[/magenta]")
    if train_corpus.n_truncated:
        table.add_row("truncated", f"[yellow]{train_corpus.n_truncated:,} examples > --max-seq-len[/yellow]")
    if eval_corpus:
        table.add_row("eval blocks", f"{len(eval_corpus):,}")
    table.add_row("batch", f"{args.batch_size} x {args.grad_accum} accum = {effective_batch}")
    table.add_row(
        "train times",
        "n/a (a step limit is in charge)" if step_limited
        else f"{args.epochs:g} ({steps_per_pass:,} steps each)",
    )
    table.add_row("steps", f"{total_steps:,} ({tokens_per_step:,} tok/step)")
    table.add_row("lr / sched", f"{args.lr:g} / {args.lr_scheduler} (warmup {args.warmup_ratio:g})")
    rank = f"{args.lora_r}->{max(1, args.lora_r // 2)}" if algo.key == "adalora" else str(args.lora_r)
    table.add_row(
        "algorithm",
        f"{algo.title} (all weights)" if algo.key == "full"
        else f"{algo.title} r={rank} alpha={args.lora_alpha} dropout={args.lora_dropout:g}",
    )
    table.add_row("optimiser", str(args.optim))
    table.add_row("seed", str(seed))
    console.print(table)

    output_dir = ensure_dir(args.output)
    gpu = primary_gpu()
    use_bf16 = bool(gpu and gpu.supports_bf16 and torch.cuda.is_bf16_supported())

    desired: dict[str, Any] = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=float(args.epochs),
        max_steps=int(args.max_steps) if args.max_steps and args.max_steps > 0 else -1,
        learning_rate=float(args.lr),
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=float(args.warmup_ratio),
        weight_decay=float(args.weight_decay),
        max_grad_norm=float(args.max_grad_norm),
        optim=args.optim,
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        logging_steps=int(args.logging_steps),
        logging_first_step=True,
        save_steps=int(args.save_steps),
        save_total_limit=int(args.save_total_limit),
        save_strategy="steps",
        report_to=[],
        disable_tqdm=True,  # our rich callback owns the terminal
        seed=seed,
        data_seed=seed,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=not args.packing,
        remove_unused_columns=False,
        dataloader_pin_memory=torch.cuda.is_available(),
        # Laptop-class machines keep the CPU cool and free; servers feed the GPUs harder.
        dataloader_num_workers=(2 if profile in {"cpu", "tiny", "small"}
                                else max(2, min(8, (os.cpu_count() or 4) // (2 * ranks)))),
        ddp_find_unused_parameters=False,
        use_cpu=not torch.cuda.is_available(),
        neftune_noise_alpha=args.neftune_alpha or None,
        label_names=["labels"],
    )
    if args.optim in OPTIMIZERS and OPTIMIZERS[args.optim].settings:
        desired["optim_args"] = OPTIMIZERS[args.optim].settings
    if eval_corpus:
        desired["eval_steps"] = int(args.eval_steps)
        # Renamed from evaluation_strategy in transformers 4.41.
        desired["eval_strategy" if _transformers_version() >= (4, 41) else "evaluation_strategy"] = "steps"

    valid_fields = set(inspect.signature(transformers.TrainingArguments.__init__).parameters)
    # Transformers 5 removed these two settings; send what replaced them.
    if "warmup_ratio" not in valid_fields:
        ratio = desired.pop("warmup_ratio")
        if not 0 <= ratio <= 1:
            raise PipelineError(f"--warmup-ratio must be between 0 and 1, got {ratio:g}.")
        # warmup_steps treats a float below 1 as a share of the run and anything
        # else as a step count, so a ratio of 1 has to be written out as steps.
        desired["warmup_steps"] = ratio if ratio < 1 else total_steps
    if "group_by_length" not in valid_fields:
        if desired.pop("group_by_length"):
            desired["train_sampling_strategy"] = "group_by_length"
    dropped = sorted(k for k in desired if k not in valid_fields)
    if dropped:
        LOG.warning(
            "Transformers %s does not support these training settings, so they will be IGNORED: %s",
            transformers.__version__, ", ".join(dropped),
        )
    training_args = transformers.TrainingArguments(
        **{k: v for k, v in desired.items() if k in valid_fields}
    )

    collator = CausalCollator(pad_token_id=tokenizer.pad_token_id or 0)
    progress = make_progress_callback(
        total_steps, tokens_per_step, None if step_limited else math.ceil(args.epochs)
    )
    callbacks: list[Any] = [progress]
    if algo.key == "adalora":
        callbacks.append(make_adalora_callback())
    if args.max_gpu_temp and torch.cuda.is_available():
        callbacks.append(make_thermal_callback(args.max_gpu_temp))
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=BlockDataset(train_corpus.blocks),
        eval_dataset=BlockDataset(eval_corpus.blocks) if eval_corpus else None,
        data_collator=collator,
        callbacks=callbacks,
    )
    # Newer Trainers want `processing_class`; older want `tokenizer`. Set whichever exists.
    if hasattr(trainer, "processing_class"):
        trainer.processing_class = tokenizer
    elif hasattr(trainer, "tokenizer"):
        trainer.tokenizer = tokenizer

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        result = trainer.train(resume_from_checkpoint=args.resume_from)
    except torch.cuda.OutOfMemoryError as exc:
        free_cuda()
        smaller = (
            "    --algorithm qlora  (a small add-on instead of every weight)\n"
            if algo.key == "full" else
            "    --load-in-4bit  (if not already)\n"
            "    --lora-r 16     (fewer trainable params)\n"
        )
        raise PipelineError(
            "CUDA out of memory during training. Try, in order:\n"
            "    --batch-size 1 --grad-accum 32\n"
            f"    --max-seq-len {max(512, args.max_seq_len // 2)}\n"
            f"{smaller}"
            f"  Original error: {exc}"
        ) from exc

    console.print(
        f"[green]Training complete.[/green] final loss "
        f"{result.metrics.get('train_loss', float('nan')):.4f} in "
        f"{result.metrics.get('train_runtime', 0)/60:.1f} min"
    )

    if RANK > 0:
        return 0  # rank 0 writes the one copy of the results

    with timer("save"):
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        meta = {
            "base_model": args.base_model,
            "backend": backend,
            "algorithm": algo.key,
            "optimizer": args.optim,
            "learning_rate": args.lr,
            "times": None if step_limited else args.epochs,
            "passes": progress.passes,
            "context": ctx_meta,
            "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
            "dataset": str(args.dataset),
            "blocks": len(train_corpus),
            "source_tokens": train_corpus.n_tokens,
            "max_seq_len": args.max_seq_len,
            "seed": seed,
            "metrics": result.metrics,
        }
        (output_dir / "persmodel_training.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
    console.print(f"[green]{'Model' if algo.key == 'full' else 'Adapter'} saved:[/green] {output_dir}")

    if torch.cuda.is_available():
        console.print(f"[dim]Peak VRAM: {torch.cuda.max_memory_allocated()/2**30:.2f} GB[/dim]")

    if algo.key == "full":
        console.print(
            f"\n[green]Next:[/green] convert to GGUF:\n"
            f"  [dim]python -m persmodel.gguf --model {output_dir} --quant Q4_K_M[/dim]"
        )
    elif args.merge_out:
        del trainer, model
        free_cuda()
        merged = merge_adapter(args.base_model, output_dir, args.merge_out,
                               trust_remote_code=args.trust_remote_code)
        console.print(
            f"\n[green]Next:[/green] convert to GGUF:\n"
            f"  [dim]python -m persmodel.gguf --model {merged} --quant Q4_K_M[/dim]"
        )
    else:
        console.print(
            f"\n[green]Next:[/green] merge + convert to GGUF:\n"
            f"  [dim]python -m persmodel.gguf --model {args.base_model} "
            f"--adapter {output_dir} --quant Q4_K_M[/dim]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
