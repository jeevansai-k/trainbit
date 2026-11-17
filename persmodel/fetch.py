"""Stage 0 - the only command that is allowed to touch the network.

Every other stage runs offline by default. When weights are missing you fetch
them once, deliberately, with this:

    python -m persmodel.fetch NousResearch/Hermes-3-Llama-3.1-8B
    python -m persmodel.fetch --list
    python -m persmodel.fetch --size cognitivecomputations/dolphin-2.9.4-llama3.1-8b

Downloads land in ``models/<org>__<name>/`` and are found automatically by the
fine-tuning and GGUF stages, which never reach for the network themselves.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from persmodel.common import (
    LOG,
    PROJECT_ROOT,
    PipelineError,
    banner,
    console,
    ensure_dir,
    human_bytes,
    main_guard,
    make_progress,
    require,
    set_offline,
    setup_logging,
    timer,
)
from rich.table import Table

MODELS_DIR = PROJECT_ROOT / "models"

#: Files that are dead weight for this pipeline.
IGNORE = [
    "*.onnx", "*.onnx_data", "*.msgpack", "*.h5", "*.tflite",
    "original/*", "onnx/*", "openvino/*", "coreml/*",
]


def local_name(repo_id: str) -> str:
    """Directory name for a repo id: 'org/model' -> 'org__model'."""
    return repo_id.replace("/", "__")


def local_path(repo_id: str, dest: Path | None = None) -> Path:
    return (dest or MODELS_DIR) / local_name(repo_id)


#: A directory with config.json but no weight shards is a tokenizer-only
#: leftover from some earlier call. It looks like a model until training
#: reaches for the tensors, so it is detected up front.
WEIGHT_GLOBS = ("*.safetensors", "*.bin", "*.pth", "*.pt")


def has_weights(path: Path) -> bool:
    return any(any(path.glob(pat)) or any(path.glob(f"**/{pat}")) for pat in WEIGHT_GLOBS)


def missing_shards(path: Path) -> list[str]:
    """Weight files that the model's own index lists but the disk does not have.

    An interrupted download of a large model leaves some shards behind, which
    looks like a finished model until training reaches for the rest.
    """
    missing: set[str] = set()
    for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            data = json.loads((path / index).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        weight_map = data.get("weight_map") or {}
        missing.update(n for n in set(weight_map.values()) if not (path / n).exists())
    return sorted(missing)


def is_complete(path: Path) -> bool:
    """True when a directory holds a config and every one of its weight files."""
    return (path / "config.json").exists() and has_weights(path) and not missing_shards(path)


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, name))
    return total


def plan_download(repo_id: str) -> tuple[list[str], int]:
    """Decide which files to fetch and how many bytes that is.

    Repos often ship the same weights twice (``.bin`` and ``.safetensors``);
    pulling both doubles a 16 GB download for nothing.
    """
    hub = require("huggingface_hub", why="downloading weights")
    try:
        info = hub.HfApi().model_info(repo_id, files_metadata=True)
    except Exception as exc:
        raise PipelineError(
            f"Could not read '{repo_id}' from Hugging Face: {exc}\n"
            "    Check the id and your connection. Gated repos need "
            "`huggingface-cli login` first."
        ) from exc

    files = [(f.rfilename, f.size or 0) for f in (info.siblings or [])]
    ignore = list(IGNORE)
    if any(name.endswith(".safetensors") for name, _ in files):
        ignore += ["*.bin", "*.pth", "*.pt", "*.ckpt"]

    keep = [
        (name, size) for name, size in files
        if not any(fnmatch.fnmatch(name, pat) for pat in ignore)
    ]
    return ignore, sum(size for _name, size in keep)


def download(repo_id: str, target: Path, *, ignore: Sequence[str], total_bytes: int) -> Path:
    """Fetch a snapshot, showing real bytes-on-disk progress.

    ``snapshot_download`` draws per-file tqdm bars that say little across a
    dozen shards, so the transfer runs on a worker thread while the main thread
    polls the directory and reports against the known total.
    """
    hub = require("huggingface_hub", why="downloading weights")
    ensure_dir(target.parent)
    result: dict[str, Any] = {}

    def worker() -> None:
        try:
            result["path"] = hub.snapshot_download(
                repo_id=repo_id,
                local_dir=str(target),
                ignore_patterns=list(ignore),
                max_workers=min(16, max(4, os.cpu_count() or 4)),
            )
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    progress = make_progress()
    with progress:
        task = progress.add_task(
            f"Fetching {repo_id}", total=total_bytes or None, extra="", rate=""
        )
        start = time.monotonic()
        while thread.is_alive():
            got = dir_bytes(target)
            rate = got / max(time.monotonic() - start, 1e-6)
            progress.update(
                task, completed=got,
                extra=f"{human_bytes(got)}"
                      + (f" / {human_bytes(total_bytes)}" if total_bytes else "")
                      + f"  {human_bytes(rate)}/s",
            )
            time.sleep(0.5)
        thread.join()
        if total_bytes:
            progress.update(task, completed=total_bytes)

    if "error" in result:
        raise PipelineError(f"Download of '{repo_id}' failed: {result['error']}")
    return Path(result.get("path", target))


def list_local(dest: Path | None = None) -> list[tuple[str, Path, int]]:
    """Every model already on disk, as (display name, path, bytes)."""
    root = dest or MODELS_DIR
    if not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "config.json").exists():
            out.append((child.name.replace("__", "/"), child, dir_bytes(child)))
    return out


def list_usable(dest: Path | None = None) -> list[str]:
    """Names of models that actually have weights."""
    return [name for name, path, _ in list_local(dest) if is_complete(path)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.fetch",
        description="Download model weights for offline use. The only stage that uses the network.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("repo_id", nargs="?", help="Hugging Face repo id, e.g. org/model.")
    p.add_argument("--dest", default=None, help=f"Destination root (default: {MODELS_DIR}).")
    p.add_argument("--list", action="store_true", help="List models already on disk and exit.")
    p.add_argument("--size", action="store_true", help="Report the download size without fetching.")
    p.add_argument("--force", action="store_true", help="Re-download even if present.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def run(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose, logfile="logs/fetch.log")

    dest = Path(args.dest).expanduser().resolve() if args.dest else MODELS_DIR

    if args.list or not args.repo_id:
        banner("Local models", str(dest))
        rows = list_local(dest)
        if not rows:
            console.print(
                f"[dim]Nothing in {dest} yet.[/dim]\n\n"
                "Fetch one:\n"
                "  [cyan]python -m persmodel.fetch cognitivecomputations/dolphin-2.9.4-llama3.1-8b[/cyan]"
            )
            return 0 if args.list else 1
        table = Table(title="Available offline", title_style="bold cyan")
        table.add_column("model")
        table.add_column("size", justify="right")
        table.add_column("path", style="dim")
        incomplete = 0
        for name, path, size in rows:
            if is_complete(path):
                table.add_row(name, human_bytes(size), str(path))
            else:
                incomplete += 1
                table.add_row(
                    f"[yellow]{name}[/yellow]",
                    f"[yellow]{human_bytes(size)}[/yellow]",
                    "[yellow]incomplete - weight files are missing[/yellow]",
                )
        console.print(table)
        if incomplete:
            console.print(
                f"\n[yellow]{incomplete} entr{'y is' if incomplete == 1 else 'ies are'} "
                "incomplete[/yellow] [dim]- re-fetch with --force, or delete the folder.[/dim]"
            )
        console.print(
            "\n[dim]Use any of these with --base-model or --model; no network needed.[/dim]"
        )
        return 0

    banner("Stage 0 - Fetch weights", f"{args.repo_id} -> {dest}")
    # This is the one place network access is intended.
    set_offline(False)

    target = local_path(args.repo_id, dest)
    if (target / "config.json").exists() and not is_complete(target) and not args.force:
        console.print(
            f"[yellow]{target} exists but has no weight files[/yellow] "
            "[dim]- completing the download.[/dim]"
        )
    elif is_complete(target) and not args.force:
        console.print(
            f"[green]Already present:[/green] {target} ({human_bytes(dir_bytes(target))})\n"
            "[dim]Use --force to re-download.[/dim]"
        )
        return 0

    ignore, total = plan_download(args.repo_id)
    if total:
        console.print(f"Download size: [bold]{human_bytes(total)}[/bold]")
    if args.size:
        console.print(f"[dim]Would download to {target}[/dim]")
        return 0

    with timer("download"):
        final = download(args.repo_id, target, ignore=ignore, total_bytes=total)

    size = dir_bytes(final)
    console.print(f"\n[green]Ready for offline use:[/green] {final} ({human_bytes(size)})")
    console.print(
        "\n[green]Next:[/green]\n"
        f"  [dim]python -m persmodel.finetune --base-model {final} --dataset data/processed/corpus.jsonl[/dim]\n"
        f"  [dim]python -m persmodel.gguf --model {final} --quant Q4_K_M[/dim]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
