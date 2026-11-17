"""Stage 3 - GGUF conversion and quantisation (Python wrapper over llama.cpp C++).

Automates the whole path from a fine-tuned Hugging Face model to a quantised
``.gguf`` that llama.cpp / llama-cpp-python can load:

    1. clone or update ggml-org/llama.cpp
    2. configure + compile with CMake (CUDA offload when nvcc is present)
    3. (optional) merge a LoRA adapter into fp16 base weights
    4. convert_hf_to_gguf.py    ->  model-f16.gguf
    5. (optional) llama-imatrix ->  importance matrix for low-bit quants
    6. llama-quantize           ->  model-Q4_K_M.gguf
    7. llama-cli smoke test

Example
-------
    python -m persmodel.gguf \
        --model NousResearch/Hermes-3-Llama-3.1-8B \
        --adapter out/adapters/personal-v1 \
        --quant Q4_K_M --cuda

Progress for the long phases is driven by parsing the tools' own stdout
(``[ 42%]`` from the build, per-tensor lines from the converter, ``[ 12/291]``
from the quantiser), so the bars reflect real work, not a spinner.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from persmodel.common import (
    LOG,
    PROJECT_ROOT,
    emit_event,
    PipelineError,
    apply_config_defaults,
    banner,
    console,
    ensure_dir,
    explicit_cli_dests,
    human_bytes,
    load_config,
    main_guard,
    add_offline_flags,
    apply_offline,
    explain_missing_local,
    make_progress,
    offline_banner,
    require,
    require_binary,
    setup_logging,
    stream_subprocess,
    timer,
)
from rich.table import Table

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"

#: Quantisation menu, with the trade-offs that actually matter when choosing.
QUANT_TYPES: dict[str, str] = {
    "Q2_K":   "smallest, heavy quality loss - emergency use only",
    "Q3_K_M": "very small, noticeable loss",
    "Q4_0":   "legacy 4-bit, superseded by Q4_K_M",
    "Q4_K_M": "recommended default - best size/quality balance",
    "Q5_K_M": "larger, very low loss",
    "Q6_K":   "near-lossless, ~2x the size of Q4_K_M",
    "Q8_0":   "effectively lossless, 8 bits per weight",
    "IQ4_XS": "4-bit with importance matrix - smaller than Q4_K_M, needs --imatrix",
    "IQ3_M":  "3-bit with importance matrix, needs --imatrix",
    "F16":    "no quantisation (the conversion output itself)",
    "BF16":   "no quantisation, bfloat16",
}
#: Quants that are only worth running with an importance matrix.
IMATRIX_RECOMMENDED = {"IQ4_XS", "IQ3_M", "IQ2_M", "Q2_K", "Q3_K_M"}

#: Rough bits-per-weight, for the size estimate table.
_BPW = {
    "Q2_K": 2.6, "Q3_K_M": 3.9, "Q4_0": 4.6, "Q4_K_M": 4.9, "Q5_K_M": 5.7,
    "Q6_K": 6.6, "Q8_0": 8.5, "IQ4_XS": 4.3, "IQ3_M": 3.7, "F16": 16.0, "BF16": 16.0,
}


#: Quantisation types that still carry full precision, so quantising *from*
#: them is lossless-as-intended rather than a second lossy pass.
LOSSLESS = {"F32", "F16", "BF16"}


def gguf_limits(path: Path) -> tuple[int | None, int | None]:
    """A GGUF's trained context length and layer count, without loading it."""
    try:
        gguf = require("gguf", why="reading GGUF metadata", optional=True)
        if gguf is None:
            return None, None
        reader = gguf.GGUFReader(str(path), "r")
        arch = reader.fields["general.architecture"].contents()
        return (int(reader.fields[f"{arch}.context_length"].contents()),
                int(reader.fields[f"{arch}.block_count"].contents()))
    except Exception as exc:
        LOG.debug("could not read limits from %s: %s", path.name, exc)
        return None, None


@dataclass
class GGUFInfo:
    path: Path
    quant: str
    arch: str
    tensors: int

    @property
    def lossless(self) -> bool:
        return self.quant in LOSSLESS


def inspect_gguf(path: Path) -> GGUFInfo:
    """Read a .gguf's metadata without loading its tensors.

    Falls back to the filename when the gguf package is unavailable or the
    header is unreadable - community files are almost always named
    ``model.Q4_K_M.gguf``.
    """
    quant, arch, tensors = "", "", 0
    try:
        gguf = require("gguf", why="reading GGUF metadata", optional=True)
        if gguf is not None:
            reader = gguf.GGUFReader(str(path), "r")

            def field(key: str):
                f = reader.fields.get(key)
                if f is None:
                    return None
                try:
                    return f.contents()
                except Exception:
                    return None

            arch = str(field("general.architecture") or "")
            tensors = len(reader.tensors)
            ftype = field("general.file_type")
            if ftype is not None:
                try:
                    quant = gguf.LlamaFileType(int(ftype)).name.replace("MOSTLY_", "")
                except Exception:
                    quant = ""
    except Exception as exc:
        LOG.warning("could not read GGUF metadata from %s (%s); "
                    "falling back to the filename.", path.name, exc)

    if not quant:
        # e.g. deepseek-coder-1.3b-instruct.Q8_0.gguf -> Q8_0
        parts = path.stem.split(".")
        for piece in reversed(parts):
            candidate = piece.upper()
            if candidate in QUANT_TYPES or candidate in LOSSLESS:
                quant = candidate
                break
    return GGUFInfo(path=path, quant=quant or "unknown", arch=arch or "unknown", tensors=tensors)


def find_gguf(spec: str) -> list[Path]:
    """GGUF files named by --model, whether it points at a file or a folder."""
    path = Path(spec).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return [path.resolve()]
    if path.is_dir():
        return sorted(p.resolve() for p in path.glob("*.gguf"))
    return []


def looks_like_repo_id(spec: str) -> bool:
    """True for 'org/name' style Hugging Face ids, false for paths."""
    if not spec or spec.startswith((".", "/", "~")) or spec.endswith((".gguf", ".safetensors")):
        return False
    parts = spec.split("/")
    return len(parts) == 2 and all(parts) and " " not in spec


def resolve_model_dir(spec: str, *, download: bool = False) -> Path:
    """Resolve --model to a directory holding config.json and weight shards.

    Called before llama.cpp is cloned or compiled, so a bad name costs a moment
    instead of a four-minute CUDA build. Offline by default: a repo id is only
    looked up in ``models/``, never fetched, unless --allow-download is given.
    """
    from persmodel import fetch  # local import keeps huggingface_hub optional

    path = Path(spec).expanduser()

    if path.is_dir():
        if not (path / "config.json").exists():
            raise PipelineError(
                f"'{path}' exists but has no config.json, so it is not a Hugging "
                "Face checkpoint.\n    Point --model at the directory containing config.json."
            )
        if not fetch.has_weights(path):
            if any(path.glob("*.gguf")):
                raise PipelineError(
                    f"'{path}' contains GGUF files, not Hugging Face weights.\n"
                    "    It is already converted - run it directly:\n"
                    f"        python -m persmodel.agent --model {path} --interactive"
                )
            raise PipelineError(
                f"'{path}' has config.json but no weight files "
                f"({', '.join(fetch.WEIGHT_GLOBS)}).\n"
                "    It looks like a tokenizer-only download. Re-fetch it:\n"
                f"        python -m persmodel.fetch <repo-id> --force"
            )
        return path.resolve()

    if path.exists():
        raise PipelineError(
            f"--model '{spec}' is a file, not a directory. Pass the folder that "
            "holds config.json and the weight shards."
        )

    if not looks_like_repo_id(spec):
        raise PipelineError(
            f"--model '{spec}' is neither a local directory nor a Hugging Face "
            "repo id.\n"
            "    Use a local path, or an id like 'NousResearch/Hermes-3-Llama-3.1-8B'.\n"
            f"    Models already on disk:  python -m persmodel.fetch --list"
        )

    cached = fetch.local_path(spec)
    if fetch.is_complete(cached):
        console.print(f"[green]Using local weights:[/green] {cached}")
        return cached.resolve()

    if not download:
        available = fetch.list_usable()
        listing = ("\n    Available offline: " + ", ".join(available)) if available else ""
        raise PipelineError(explain_missing_local(spec) + listing)

    console.print(f"[yellow]Fetching {spec} (network enabled by --allow-download)[/yellow]")
    ignore, total = fetch.plan_download(spec)
    return fetch.download(spec, cached, ignore=ignore, total_bytes=total).resolve()


# --------------------------------------------------------------------------- #
# Repository + build
# --------------------------------------------------------------------------- #


def ensure_llama_cpp(
    repo_dir: Path, *, ref: str | None = None, update: bool = False, offline: bool = False,
) -> Path:
    """Clone llama.cpp if missing, optionally fast-forward to ``ref``."""
    git = require_binary("git", hint="sudo apt install git")
    repo_dir = Path(repo_dir).expanduser().resolve()

    if not (repo_dir / ".git").exists():
        if offline:
            raise PipelineError(
                f"llama.cpp is not at {repo_dir}, and persmodel is running offline.\n"
                "    Fetch and build it once, deliberately:\n"
                "        ./scripts/build_llama_cpp.sh\n"
                "    or re-run with --allow-download."
            )
        if repo_dir.exists() and any(repo_dir.iterdir()):
            raise PipelineError(f"{repo_dir} exists and is not a git checkout; remove it or pass --llama-cpp-dir.")
        ensure_dir(repo_dir.parent)
        console.print(f"[cyan]Cloning llama.cpp -> {repo_dir}[/cyan]")
        progress = make_progress(transient=True)
        with progress:
            task = progress.add_task("git clone", total=100, extra="", rate="")

            def on_line(line: str) -> None:
                m = re.search(r"Receiving objects:\s+(\d+)%", line)
                if m:
                    progress.update(task, completed=int(m.group(1)), extra="receiving objects")
                m = re.search(r"Resolving deltas:\s+(\d+)%", line)
                if m:
                    progress.update(task, completed=int(m.group(1)), extra="resolving deltas")

            stream_subprocess(
                [git, "clone", "--progress", "--depth", "1" if not ref else "200",
                 LLAMA_CPP_REPO, str(repo_dir)],
                on_line=on_line,
            )
            progress.update(task, completed=100)
    elif update:
        console.print("[cyan]Updating llama.cpp checkout...[/cyan]")
        stream_subprocess([git, "-C", str(repo_dir), "fetch", "--depth", "200", "origin"], echo=False)
        stream_subprocess([git, "-C", str(repo_dir), "pull", "--ff-only"], echo=False, check=False)

    if ref:
        console.print(f"[cyan]Checking out {ref}[/cyan]")
        stream_subprocess([git, "-C", str(repo_dir), "checkout", ref], echo=False)

    rc, tail = stream_subprocess(
        [git, "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], echo=False, check=False
    )
    if rc == 0 and tail:
        console.print(f"[dim]llama.cpp @ {tail[-1].strip()}[/dim]")
    return repo_dir


def build_llama_cpp(
    repo_dir: Path,
    *,
    cuda: bool | None = None,
    jobs: int | None = None,
    rebuild: bool = False,
    extra_cmake: Sequence[str] = (),
) -> Path:
    """Configure + compile llama.cpp; returns the directory holding the binaries."""
    cmake = require_binary("cmake", hint="sudo apt install cmake build-essential")
    build_dir = repo_dir / "build"
    bin_dir = build_dir / "bin"

    if cuda is None:
        cuda = shutil.which("nvcc") is not None
    # Half the cores: every core at once overheats a laptop for little gain.
    jobs = jobs or max(1, (os.cpu_count() or 4) // 2)

    quantize_bin = _find_binary(bin_dir, "llama-quantize")
    if quantize_bin and not rebuild:
        console.print(f"[green]Reusing existing build:[/green] {bin_dir}")
        return bin_dir

    if rebuild and build_dir.exists():
        shutil.rmtree(build_dir)

    configure = [
        cmake, "-B", str(build_dir), "-S", str(repo_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_CURL=OFF",          # avoids a libcurl dev-package requirement
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
        "-DLLAMA_BUILD_SERVER=ON",
    ]
    if cuda:
        configure += ["-DGGML_CUDA=ON", "-DGGML_CUDA_F16=ON"]
        console.print("[green]CUDA build enabled[/green] (nvcc found)")
    else:
        configure += ["-DGGML_NATIVE=ON"]
        console.print("[yellow]Building CPU-only[/yellow] (no nvcc on PATH)")
    configure += list(extra_cmake)

    with timer("cmake configure"):
        stream_subprocess(configure, cwd=repo_dir, echo=False)

    console.print(f"[cyan]Compiling with {jobs} job(s) - first build takes several minutes.[/cyan]")
    progress = make_progress()
    percent_re = re.compile(r"^\[\s*(\d+)%\]")
    ninja_re = re.compile(r"^\[(\d+)/(\d+)\]")
    with progress:
        task = progress.add_task("Building llama.cpp", total=100, extra="", rate="")

        def on_line(line: str) -> None:
            m = percent_re.match(line)
            if m:
                progress.update(task, completed=int(m.group(1)), extra=line[7:][:52])
                return
            m = ninja_re.match(line)
            if m:
                done, total = int(m.group(1)), max(int(m.group(2)), 1)
                progress.update(task, completed=int(100 * done / total), extra=line[m.end():][:52])
                return
            if "error:" in line.lower():
                console.print(f"[red]{line}[/red]")

        with timer("compile"):
            stream_subprocess(
                [cmake, "--build", str(build_dir), "--config", "Release", "-j", str(jobs)],
                cwd=repo_dir, on_line=on_line,
            )
        progress.update(task, completed=100)

    if not _find_binary(bin_dir, "llama-quantize"):
        # Some generators drop binaries directly into build/ instead of build/bin.
        if _find_binary(build_dir, "llama-quantize"):
            return build_dir
        raise PipelineError(f"Build finished but llama-quantize was not found under {build_dir}")
    return bin_dir


def _find_binary(directory: Path, name: str) -> Path | None:
    """Locate a llama.cpp binary, tolerating old ('quantize') and .exe names."""
    legacy = {"llama-quantize": "quantize", "llama-cli": "main", "llama-imatrix": "imatrix"}
    for candidate in (name, f"{name}.exe", legacy.get(name, name), f"{legacy.get(name, name)}.exe"):
        path = directory / candidate
        if path.exists() and os.access(path, os.X_OK):
            return path
    return None


def need_binary(bin_dir: Path, name: str) -> Path:
    path = _find_binary(bin_dir, name)
    if path is None:
        raise PipelineError(f"Required llama.cpp binary '{name}' not found in {bin_dir}. Re-run with --rebuild.")
    return path


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def find_convert_script(repo_dir: Path, kind: str = "hf") -> Path:
    """Locate convert_hf_to_gguf.py / convert_lora_to_gguf.py across renames."""
    names = {
        "hf": ["convert_hf_to_gguf.py", "convert-hf-to-gguf.py"],
        "lora": ["convert_lora_to_gguf.py", "convert-lora-to-gguf.py"],
    }[kind]
    for name in names:
        for candidate in (repo_dir / name, repo_dir / "examples" / name):
            if candidate.exists():
                return candidate
    raise PipelineError(
        f"Could not find the {kind} conversion script in {repo_dir}. "
        "Update the checkout with --update-llama-cpp."
    )


def count_model_tensors(model_dir: Path) -> int:
    """Number of tensors in an HF checkpoint, for an accurate conversion bar.

    Reads only the safetensors header (an 8-byte length + JSON), so this is
    instant even for a 140 GB checkpoint.
    """
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            return len(data.get("weight_map", {}))
        except Exception as exc:
            LOG.debug("Could not read safetensors index: %s", exc)

    total = 0
    for shard in sorted(model_dir.glob("*.safetensors")):
        try:
            with shard.open("rb") as fh:
                (header_len,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(header_len).decode("utf-8"))
            total += len([k for k in header if k != "__metadata__"])
        except Exception as exc:
            LOG.debug("Could not read header of %s: %s", shard.name, exc)
    return total


def convert_to_gguf(
    repo_dir: Path,
    model_dir: Path,
    out_file: Path,
    *,
    outtype: str = "f16",
    python_exe: str | None = None,
    extra_args: Sequence[str] = (),
) -> Path:
    """Run convert_hf_to_gguf.py with a per-tensor progress bar."""
    script = find_convert_script(repo_dir, "hf")
    python_exe = python_exe or sys.executable
    # Absolute: this runs with cwd=<llama.cpp>, where a relative path would
    # point somewhere else entirely.
    out_file = out_file.resolve()
    model_dir = model_dir.resolve()
    ensure_dir(out_file.parent)

    total_tensors = count_model_tensors(model_dir) or 0
    cmd = [
        python_exe, "-u", str(script), str(model_dir),
        "--outfile", str(out_file), "--outtype", outtype,
    ]
    cmd += list(extra_args)

    console.print(f"[cyan]Converting {model_dir.name} -> {out_file.name} ({outtype})[/cyan]")
    progress = make_progress()
    # e.g. "INFO:hf-to-gguf:blk.0.attn_q.weight, torch.bfloat16 --> F16, shape = {...}"
    tensor_re = re.compile(r"(?:^|:)([\w.]+\.\w+),\s+torch\.\w+\s+-->")
    seen = 0
    with progress:
        task = progress.add_task(
            "Converting tensors", total=total_tensors or None, extra="", rate=""
        )

        def on_line(line: str) -> None:
            nonlocal seen
            m = tensor_re.search(line)
            if m:
                seen += 1
                progress.update(task, completed=seen, extra=m.group(1)[:46])
            elif "loading model part" in line or "Loading model" in line:
                progress.update(task, extra=line.split(":")[-1].strip()[:46])
            elif line.startswith(("ERROR", "Traceback", "NotImplementedError")):
                console.print(f"[red]{line}[/red]")

        with timer("conversion"):
            stream_subprocess(cmd, cwd=repo_dir, on_line=on_line)
        if total_tensors:
            progress.update(task, completed=total_tensors)

    if not out_file.exists():
        raise PipelineError(f"Conversion reported success but {out_file} does not exist.")
    console.print(f"[green]Converted:[/green] {out_file} ({human_bytes(out_file.stat().st_size)})")
    return out_file


def _newest_weights(model_dir: Path) -> float:
    """When the weights in ``model_dir`` were last written."""
    return max(
        (p.stat().st_mtime for glob in ("*.safetensors", "*.bin") for p in model_dir.glob(glob)),
        default=0.0,
    )


def _is_current(built: Path, source_dir: Path) -> bool:
    """True if ``built`` exists and is newer than the weights it comes from.

    Output names identify the model, not the training run, so matching on the
    name alone would keep serving the previous result after every retrain.
    """
    return built.exists() and built.stat().st_mtime >= _newest_weights(source_dir)


def _merge_record(base_dir: Path, adapter_dir: Path) -> dict[str, Any]:
    """What a merged checkpoint is made from; it is only reusable for the same."""
    return {
        "base": str(base_dir.resolve()),
        "adapter": str(adapter_dir.resolve()),
        "files": {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(adapter_dir.glob("adapter_*"))
        },
    }


def _require_plain_lora(adapter_dir: Path) -> None:
    """Refuse adapters that llama.cpp's LoRA format would silently get wrong.

    It stores only rank and alpha, so an RS-LoRA adapter would load at the
    wrong strength and DoRA or AdaLoRA could not be represented at all.
    """
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    kind = (
        "DoRA" if config.get("use_dora")
        else "RS-LoRA" if config.get("use_rslora")
        else None if config.get("peft_type") == "LORA"
        else str(config.get("peft_type"))
    )
    if kind:
        raise PipelineError(
            f"--lora-only cannot represent {kind} adapters. "
            "Drop --lora-only to merge it into a complete model instead."
        )


def convert_lora_to_gguf(
    repo_dir: Path, adapter_dir: Path, base_model: str, out_file: Path,
    *, python_exe: str | None = None,
) -> Path:
    """Convert a PEFT adapter into a standalone GGUF LoRA (no merging)."""
    script = find_convert_script(repo_dir, "lora")
    python_exe = python_exe or sys.executable
    out_file = out_file.resolve()
    adapter_dir = adapter_dir.resolve()
    ensure_dir(out_file.parent)
    cmd = [
        python_exe, "-u", str(script), str(adapter_dir),
        "--base", str(base_model), "--outfile", str(out_file), "--outtype", "f16",
    ]
    with timer("lora conversion"):
        stream_subprocess(cmd, cwd=repo_dir, echo=True)
    console.print(f"[green]LoRA GGUF:[/green] {out_file} ({human_bytes(out_file.stat().st_size)})")
    console.print("[dim]Load it at runtime with: llama-cli -m base.gguf --lora " f"{out_file.name}[/dim]")
    return out_file


# --------------------------------------------------------------------------- #
# Importance matrix + quantisation
# --------------------------------------------------------------------------- #


def build_imatrix(
    bin_dir: Path, gguf_in: Path, calibration: Path, out_file: Path,
    *, n_gpu_layers: int = 999, chunks: int = 200,
) -> Path:
    """Compute an importance matrix; low-bit quants are much better with one."""
    imatrix = need_binary(bin_dir, "llama-imatrix")
    if not calibration.exists():
        raise PipelineError(f"Calibration text file not found: {calibration}")
    gguf_in, calibration, out_file = gguf_in.resolve(), calibration.resolve(), out_file.resolve()
    ensure_dir(out_file.parent)

    cmd = [
        str(imatrix), "-m", str(gguf_in), "-f", str(calibration),
        "-o", str(out_file), "--chunks", str(chunks), "-ngl", str(n_gpu_layers),
    ]
    progress = make_progress()
    chunk_re = re.compile(r"compute_imatrix:.*?(\d+)\s*/\s*(\d+)")
    with progress:
        task = progress.add_task("Computing imatrix", total=chunks, extra="", rate="")

        def on_line(line: str) -> None:
            m = chunk_re.search(line)
            if m:
                progress.update(task, completed=int(m.group(1)), total=int(m.group(2)))

        with timer("imatrix"):
            stream_subprocess(cmd, on_line=on_line)
    console.print(f"[green]Importance matrix:[/green] {out_file}")
    return out_file


def quantize(
    bin_dir: Path, gguf_in: Path, gguf_out: Path, quant_type: str,
    *, imatrix: Path | None = None, threads: int | None = None,
    allow_requantize: bool = False,
) -> Path:
    """Run llama-quantize with a per-tensor progress bar."""
    binary = need_binary(bin_dir, "llama-quantize")
    gguf_in, gguf_out = gguf_in.resolve(), gguf_out.resolve()
    ensure_dir(gguf_out.parent)
    threads = threads or max(1, (os.cpu_count() or 4) // 2)

    cmd = [str(binary)]
    if allow_requantize:
        # llama-quantize refuses to touch already-quantised tensors unless
        # told to: "requantizing from type q8_0 is disabled".
        cmd.append("--allow-requantize")
    if imatrix is not None:
        cmd += ["--imatrix", str(imatrix)]
    cmd += [str(gguf_in), str(gguf_out), quant_type, str(threads)]

    console.print(f"[cyan]Quantising -> {quant_type}[/cyan]  ({QUANT_TYPES.get(quant_type, 'custom')})")
    progress = make_progress()
    tensor_re = re.compile(r"^\[\s*(\d+)\s*/\s*(\d+)\s*\]\s*(\S+)")
    with progress:
        task = progress.add_task("Quantising tensors", total=None, extra="", rate="")

        def on_line(line: str) -> None:
            m = tensor_re.match(line)
            if m:
                progress.update(
                    task, completed=int(m.group(1)), total=int(m.group(2)),
                    extra=m.group(3)[:46],
                )
            elif "size =" in line and "quantize" in line.lower():
                progress.update(task, extra=line.strip()[:46])

        with timer("quantisation"):
            stream_subprocess(cmd, on_line=on_line)

    if not gguf_out.exists():
        raise PipelineError(f"Quantisation finished but {gguf_out} is missing.")
    ratio = gguf_in.stat().st_size / max(gguf_out.stat().st_size, 1)
    console.print(
        f"[green]Quantised:[/green] {gguf_out} "
        f"({human_bytes(gguf_out.stat().st_size)}, {ratio:.2f}x smaller than f16)"
    )
    return gguf_out


def handle_existing_gguf(args: argparse.Namespace, files: Sequence[Path], out_dir: Path) -> int:
    """--model already points at GGUF, so there is nothing to convert.

    This is a common and reasonable thing to do by accident: community repos
    named ``*-GGUF`` ship a stub config.json next to pre-quantised files, so
    they look like a checkpoint until you look for weight shards. Rather than
    complaining, work out what the operator actually wants.
    """
    if args.adapter:
        raise PipelineError(
            "A LoRA adapter cannot be merged into a GGUF - the tensors are already "
            "quantised and the original weights are gone.\n"
            "    Merge into the Hugging Face checkpoint instead:\n"
            "        python -m persmodel.gguf --model <hf-dir> --adapter "
            f"{args.adapter} --quant {args.quant[0]}"
        )

    infos = [inspect_gguf(f) for f in files]
    console.print()
    table = Table(title="Already in GGUF form", title_style="bold cyan")
    table.add_column("file")
    table.add_column("quant", justify="right")
    table.add_column("arch", style="dim")
    table.add_column("size", justify="right")
    for info in infos:
        table.add_row(info.path.name, info.quant, info.arch,
                      human_bytes(info.path.stat().st_size))
    console.print(table)

    wanted = [q.upper() for q in args.quant]
    produced: list[Path] = []

    for quant in wanted:
        match = next((i for i in infos if i.quant == quant), None)
        if match is not None:
            console.print(f"[green]{quant} already exists[/green] - nothing to do.")
            produced.append(match.path)
            continue

        source = next((i for i in infos if i.lossless), None)
        if source is None:
            best = infos[0]
            if not args.requantize:
                raise PipelineError(
                    f"'{best.path.name}' is already quantised ({best.quant}), and you "
                    f"asked for {quant}.\n"
                    "    Re-quantising an already-quantised file compounds the loss.\n"
                    "    Better: get the F16 GGUF, or the original Hugging Face weights:\n"
                    "        python -m persmodel.fetch <org>/<model>\n"
                    "    To use the file you already have, just run it:\n"
                    f"        python -m persmodel.agent --model {best.path} --interactive\n"
                    "    To re-quantise anyway, pass --requantize."
                )
            source = best
            LOG.warning(
                "Re-quantising %s (%s) to %s - quality will be worse than quantising "
                "from F16.", source.path.name, source.quant, quant,
            )

        bin_dir = build_llama_cpp(
            Path(args.llama_cpp_dir).resolve(), cuda=args.cuda,
            jobs=args.jobs, rebuild=args.rebuild,
        ) if args.build else (Path(args.llama_cpp_dir).resolve() / "build" / "bin")

        # Strip only a trailing ".<QUANT>"; splitting on the first dot would
        # cut "deepseek-coder-1.3b-instruct" down to "deepseek-coder-1".
        stem = source.path.stem
        suffix = "." + source.quant.upper()
        if stem.upper().endswith(suffix):
            stem = stem[: -len(suffix)]
        target = out_dir / f"{stem}-{quant}.gguf"
        if target.exists() and target.stat().st_mtime >= source.path.stat().st_mtime:
            console.print(f"[dim]Skipping existing {target.name}[/dim]")
            produced.append(target)
            continue
        produced.append(quantize(
            bin_dir, source.path, target, quant,
            allow_requantize=not source.lossless,
        ))

    report_outputs(produced)

    # Anything we just produced should be proven to load, same as the normal
    # conversion path. A file that was already on disk needs no such proof.
    fresh = [p for p in produced if p.parent == out_dir and p.exists()]
    if args.test and fresh:
        bin_dir = Path(args.llama_cpp_dir).resolve() / "build" / "bin"
        if _find_binary(bin_dir, "llama-cli"):
            smoke_test(bin_dir, fresh[0], prompt=args.test_prompt,
                       n_gpu_layers=args.n_gpu_layers)

    if produced:
        console.print(
            f"\n[green]Next:[/green] talk to it:\n"
            f"  [dim]python -m persmodel.agent --model {produced[0].resolve()} --interactive[/dim]"
        )
    return 0


def report_outputs(paths: Sequence[Path]) -> None:
    """Announce where the artefacts landed, on screen and on the event channel.

    The absolute path is what the operator actually needs at the end of a long
    run, so it is printed unabbreviated and emitted as a structured event the
    console surfaces on its own.
    """
    real = [p.resolve() for p in paths if p.exists()]
    if not real:
        return

    console.print()
    console.rule("[bold green]OUTPUT[/bold green]", style="green")
    for path in real:
        size = path.stat().st_size
        console.print(f"  [bold white]{path}[/bold white]")
        console.print(f"  [dim]{human_bytes(size)}[/dim]")
        # 'kind' is emit_event's own positional argument - the artefact's type
        # travels as 'artifact_kind'.
        emit_event("artifact", artifact_kind="gguf", path=str(path),
                   name=path.name, bytes=size)
    console.rule(style="green")


@functools.lru_cache(maxsize=8)
def _cli_flags(cli: str) -> frozenset[str]:
    """Which options this llama-cli build accepts.

    llama.cpp renames CLI flags between releases - ``-no-cnv`` became
    ``-st/--single-turn``, for example. Probing --help once beats hardcoding a
    flag that fails on half the builds in the wild.
    """
    try:
        out = subprocess.run([cli, "--help"], capture_output=True, text=True,
                             timeout=20).stdout or ""
    except (subprocess.SubprocessError, OSError) as exc:
        LOG.debug("could not probe %s --help: %s", cli, exc)
        return frozenset()
    return frozenset(re.findall(r"(--?[a-zA-Z0-9][\w-]*)", out))


def smoke_test(bin_dir: Path, gguf: Path, *, prompt: str, n_gpu_layers: int, tokens: int = 48) -> bool:
    """Generate a few tokens to prove the file loads and produces output."""
    cli = _find_binary(bin_dir, "llama-cli")
    if cli is None:
        LOG.warning("llama-cli not found; skipping smoke test.")
        return False

    supported = _cli_flags(str(cli))
    cmd = [
        str(cli), "-m", str(gguf.resolve()), "-p", prompt, "-n", str(tokens),
        "-ngl", str(n_gpu_layers), "--temp", "0.7",
    ]
    if "--no-display-prompt" in supported:
        cmd.append("--no-display-prompt")
    # Keep it from dropping into an interactive chat and waiting on stdin.
    for flag in ("-st", "--single-turn", "-no-cnv", "--no-conversation"):
        if flag in supported:
            cmd.append(flag)
            break
    if "--no-warmup" in supported:
        cmd.append("--no-warmup")

    console.print("[cyan]Smoke test:[/cyan] generating a few tokens...")
    captured: list[str] = []
    rc, tail = stream_subprocess(cmd, on_line=captured.append, check=False)
    if rc != 0:
        console.print("[red]Smoke test failed:[/red]")
        for line in tail[-12:]:
            console.print(f"  [dim]{line}[/dim]")
        return False
    # Keep the generated text; drop loader chatter and llama-cli's own
    # interactive command list, which single-turn mode still prints.
    noise_prefix = (
        "llama_", "load", "print_info", "ggml", "build:", "main:", "common_",
        "system_info", "sampler", "generate:", "init:", "srv ", "warning:",
        "modalities", "available commands", "model loaded", "chat template",
    )
    body = [
        ln for ln in captured
        if ln.strip()
        and not ln.lower().startswith(noise_prefix)
        and not ln.lstrip().startswith(("/", "- ", "*"))
        and "interactive mode" not in ln.lower()
        and "press " not in ln.lower()
    ]
    console.print("[green]Model responded:[/green]")
    for line in body[-6:]:
        console.print(f"  [white]{line.strip()}[/white]")
    return True


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.gguf",
        description="Clone/compile llama.cpp, then convert and quantise a model to GGUF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Quant types:\n  " + "\n  ".join(f"{k:<7} {v}" for k, v in QUANT_TYPES.items()),
    )
    p.add_argument("--model", required=True,
                   help="HF repo id or local dir. With --adapter this is the BASE model.")
    p.add_argument("--adapter", default=None, help="LoRA adapter directory from stage 2.")
    p.add_argument("--lora-only", action="store_true",
                   help="Emit a standalone GGUF LoRA instead of merging.")
    p.add_argument("--merged-dir", default=None,
                   help="Where to write merged fp16 weights (default: <out-dir>/merged).")
    p.add_argument("--out-dir", "-o", default="out/gguf")
    p.add_argument("--name", default=None, help="Output basename (default: derived from the model).")
    p.add_argument("--quant", nargs="+", default=["Q4_K_M"],
                   help="One or more quantisation types (see epilog).")
    p.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"],
                   help="Intermediate (pre-quantisation) precision.")
    p.add_argument("--keep-f16", action="store_true", help="Keep the intermediate f16 GGUF.")
    p.add_argument("--imatrix", default=None,
                   help="Calibration text file; enables importance-matrix quantisation.")
    p.add_argument("--imatrix-chunks", type=int, default=200)
    p.add_argument("--llama-cpp-dir", default="vendor/llama.cpp")
    p.add_argument("--llama-cpp-ref", default=None, help="Pin to a tag/commit.")
    p.add_argument("--update-llama-cpp", action="store_true")
    p.add_argument("--rebuild", action="store_true", help="Wipe build/ and recompile.")
    p.add_argument("--no-build", dest="build", action="store_false", help="Assume binaries exist.")
    p.add_argument("--cuda", dest="cuda", action="store_true", default=None, help="Force -DGGML_CUDA=ON.")
    p.add_argument("--no-cuda", dest="cuda", action="store_false", help="Force a CPU-only build.")
    p.add_argument("--jobs", "-j", type=int, default=None)
    p.add_argument("--install-convert-deps", action="store_true",
                   help="pip install llama.cpp's conversion requirements into this interpreter.")
    p.add_argument("--n-gpu-layers", type=int, default=999, help="Layers offloaded during the smoke test.")
    p.add_argument("--no-test", dest="test", action="store_false", help="Skip the generation smoke test.")
    p.add_argument("--requantize", action="store_true",
                   help="Allow quantising a file that is already quantised. Lossy - "
                        "prefer the F16 GGUF or the original weights.")
    p.add_argument("--test-prompt", default="In one sentence, introduce yourself.")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--config", default=None, help="YAML config (section: gguf).")
    p.add_argument("--verbose", "-v", action="store_true")
    add_offline_flags(p)
    return p


def run(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args = apply_config_defaults(
        args, load_config(args.config, "gguf"), explicit=explicit_cli_dests(parser, argv)
    )
    setup_logging(args.verbose, logfile="logs/gguf.log")
    # Before any heavy import: huggingface_hub reads these at import time.
    offline = apply_offline(args)
    banner("Stage 3 - GGUF conversion & quantisation", "llama.cpp build -> convert -> quantise -> test")
    offline_banner()

    unknown = [q for q in args.quant if q.upper() not in QUANT_TYPES]
    if unknown:
        LOG.warning("Unlisted quant type(s) %s - passing through to llama-quantize.", unknown)

    out_dir = ensure_dir(Path(args.out_dir).expanduser().resolve())

    # ---- is --model already a GGUF? then there is nothing to convert ------
    existing = find_gguf(args.model)
    if existing:
        return handle_existing_gguf(args, existing, out_dir)

    # ---- resolve every input BEFORE cloning or compiling anything ---------
    # Discovering a bad model name after a four-minute CUDA build is the
    # difference between a typo and a wasted coffee break.
    adapter_dir: Path | None = None
    if args.adapter:
        adapter_dir = Path(args.adapter).expanduser()
        if not adapter_dir.is_dir():
            raise PipelineError(f"--adapter '{adapter_dir}' is not a directory.")
        if not (adapter_dir / "adapter_config.json").exists():
            raise PipelineError(
                f"'{adapter_dir}' has no adapter_config.json - it is not a PEFT adapter."
            )
        if args.lora_only:
            _require_plain_lora(adapter_dir)

    with timer("model resolution"):
        base_dir = resolve_model_dir(args.model, download=not offline)
    console.print(f"[green]Base weights:[/green] {base_dir}")

    repo_dir = ensure_llama_cpp(
        Path(args.llama_cpp_dir), ref=args.llama_cpp_ref, update=args.update_llama_cpp, offline=offline,
    )

    if args.install_convert_deps:
        req = repo_dir / "requirements" / "requirements-convert_hf_to_gguf.txt"
        if not req.exists():
            req = repo_dir / "requirements.txt"
        console.print(f"[cyan]Installing conversion requirements from {req.name}[/cyan]")
        stream_subprocess([sys.executable, "-m", "pip", "install", "-r", str(req)], echo=False)

    bin_dir = (
        build_llama_cpp(repo_dir, cuda=args.cuda, jobs=args.jobs, rebuild=args.rebuild)
        if args.build
        else repo_dir / "build" / "bin"
    )

    # ---- assemble the checkpoint to convert -------------------------------
    if adapter_dir is not None and not args.lora_only:
        from persmodel.finetune import merge_adapter  # imported lazily: needs torch

        merged_dir = Path(args.merged_dir) if args.merged_dir else out_dir / "merged"
        record_file = merged_dir / "persmodel_merge.json"
        record = _merge_record(base_dir, adapter_dir)
        try:
            unchanged = json.loads(record_file.read_text(encoding="utf-8")) == record
        except (OSError, ValueError):
            unchanged = False
        if unchanged and (merged_dir / "config.json").exists():
            console.print(f"[green]Reusing merged weights:[/green] {merged_dir}")
        else:
            # A leftover shard from another model would be read as part of this one.
            if merged_dir.resolve() != base_dir.resolve():
                for stale in merged_dir.glob("model*.safetensors*"):
                    stale.unlink()
            # Pass the resolved directory so transformers does not re-fetch.
            merge_adapter(str(base_dir), str(adapter_dir), merged_dir,
                          trust_remote_code=args.trust_remote_code)
            record_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        source_dir = merged_dir
    elif adapter_dir is not None and args.lora_only:
        name = args.name or f"{adapter_dir.name}-lora"
        lora_path = convert_lora_to_gguf(
            repo_dir, adapter_dir, str(base_dir), out_dir / f"{name}-f16.gguf"
        )
        report_outputs([lora_path])
        return 0
    else:
        source_dir = base_dir

    if not (source_dir / "config.json").exists():
        raise PipelineError(f"{source_dir} does not look like an HF checkpoint (no config.json).")

    # "merged-Q4_K_M.gguf" says nothing six months later; name the file after
    # the base model and the adapter that produced it.
    if args.name:
        basename = args.name
    elif adapter_dir is not None and not args.lora_only:
        basename = f"{base_dir.name}-{adapter_dir.name}"
    else:
        basename = source_dir.name
    f16_path = out_dir / f"{basename}-{args.outtype}.gguf"

    if _is_current(f16_path, source_dir):
        console.print(f"[green]Reusing existing intermediate:[/green] {f16_path}")
    else:
        convert_to_gguf(repo_dir, source_dir, f16_path, outtype=args.outtype)

    imatrix_file: Path | None = None
    if args.imatrix:
        imatrix_file = build_imatrix(
            bin_dir, f16_path, Path(args.imatrix), out_dir / f"{basename}-imatrix.dat",
            n_gpu_layers=args.n_gpu_layers, chunks=args.imatrix_chunks,
        )

    # Pre-flight: show the size each requested quant will land at, so an
    # unwise choice is visible before spending minutes on it.
    f16_size = f16_path.stat().st_size
    preview = Table(title="Planned quantisations", title_style="bold cyan")
    preview.add_column("type")
    preview.add_column("est. size", justify="right")
    preview.add_column("trade-off", style="dim")
    for q in (qt.upper() for qt in args.quant):
        est = f16_size * _BPW.get(q, 5.0) / 16.0
        preview.add_row(q, f"~{human_bytes(est)}", QUANT_TYPES.get(q, "custom"))
    console.print(preview)

    produced: list[Path] = []
    for quant_type in args.quant:
        quant_type = quant_type.upper()
        if quant_type in {"F16", "BF16"} and args.outtype in {"f16", "bf16"}:
            produced.append(f16_path)
            continue
        if quant_type in IMATRIX_RECOMMENDED and imatrix_file is None:
            LOG.warning(
                "%s is much better with an importance matrix; consider --imatrix <calibration.txt>.",
                quant_type,
            )
        out_file = out_dir / f"{basename}-{quant_type}.gguf"
        if _is_current(out_file, source_dir):
            console.print(f"[dim]Skipping existing {out_file.name}[/dim]")
            produced.append(out_file)
            continue
        produced.append(quantize(bin_dir, f16_path, out_file, quant_type, imatrix=imatrix_file))

    if not args.keep_f16 and f16_path.exists() and f16_path not in produced:
        size = f16_path.stat().st_size
        f16_path.unlink()
        console.print(f"[dim]Removed intermediate {f16_path.name} (freed {human_bytes(size)})[/dim]")

    table = Table(title="GGUF artefacts", title_style="bold cyan")
    table.add_column("file")
    table.add_column("size", justify="right")
    table.add_column("notes", style="dim")
    for path in produced:
        if not path.exists():
            continue
        quant = path.stem.rsplit("-", 1)[-1].upper()
        table.add_row(path.name, human_bytes(path.stat().st_size), QUANT_TYPES.get(quant, ""))
    console.print(table)

    report_outputs([p for p in produced if p.exists()])

    if args.test and produced:
        target = next((p for p in produced if p.exists()), None)
        if target is not None:
            smoke_test(bin_dir, target, prompt=args.test_prompt, n_gpu_layers=args.n_gpu_layers)

    if produced:
        console.print(
            f"\n[green]Next:[/green] run the agent on it:\n"
            f"  [dim]python -m persmodel.agent --model {produced[0].resolve()} --interactive[/dim]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
