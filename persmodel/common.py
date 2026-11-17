"""Shared infrastructure for every stage of the pipeline.

Deliberately dependency-light: only ``rich`` and ``PyYAML`` are hard
requirements here, so that a missing heavyweight dependency (torch, diffusers,
llama_cpp) produces a readable, actionable error instead of an ImportError
traceback from inside a third-party package.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable, Iterator, Sequence

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

# --------------------------------------------------------------------------- #
# Console / logging
# --------------------------------------------------------------------------- #

#: In a multi-GPU run every extra process stays quiet; rank 0 speaks for all.
RANK = int(os.environ.get("RANK", "0") or 0)

console = Console(stderr=False, highlight=False, soft_wrap=False, quiet=RANK > 0)
err_console = Console(stderr=True, highlight=False)

LOG = logging.getLogger("persmodel")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PipelineError(RuntimeError):
    """Fatal, *expected* error: printed as a clean message, not a traceback."""


class DependencyError(PipelineError):
    """A required third-party package or binary is missing."""


def setup_logging(verbose: bool = False, logfile: str | Path | None = None) -> None:
    """Configure root logging once, with rich formatting + optional file sink."""
    level = logging.ERROR if RANK > 0 else logging.DEBUG if verbose else logging.INFO
    logfile = None if RANK > 0 else logfile
    handlers: list[logging.Handler] = [
        RichHandler(
            console=err_console,
            rich_tracebacks=True,
            markup=False,
            show_path=verbose,
            omit_repeated_times=False,
        )
    ]
    if logfile:
        logfile = Path(logfile)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
        handlers.append(fh)

    logging.basicConfig(
        level=level, format="%(message)s", datefmt="[%X]", handlers=handlers, force=True
    )
    # Third-party libraries are chatty; keep their INFO noise out of the bars.
    for noisy in ("urllib3", "filelock", "httpx", "PIL", "matplotlib", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def banner(title: str, subtitle: str = "") -> None:
    emit_event("stage", title=title, subtitle=subtitle)
    console.print(
        Panel.fit(
            f"[bold cyan]{title}[/bold cyan]" + (f"\n[dim]{subtitle}[/dim]" if subtitle else ""),
            border_style="cyan",
        )
    )


# --------------------------------------------------------------------------- #
# Dependency guards
# --------------------------------------------------------------------------- #

#: module name -> (pip requirement, human explanation)
_INSTALL_HINTS: dict[str, tuple[str, str]] = {
    "fitz": ("PyMuPDF", "fast PDF text extraction"),
    "pypdf": ("pypdf", "PDF fallback parser"),
    "docx": ("python-docx", "DOCX parsing"),
    "ebooklib": ("EbookLib", "EPUB parsing"),
    "bs4": ("beautifulsoup4 lxml", "HTML/EPUB tag stripping"),
    "torch": (
        "torch --index-url https://download.pytorch.org/whl/cu124",
        "GPU tensor runtime",
    ),
    "transformers": ("transformers", "model + tokenizer loading"),
    "peft": ("peft", "LoRA / QLoRA adapters"),
    "datasets": ("datasets", "dataset streaming and mapping"),
    "bitsandbytes": ("bitsandbytes", "4-bit NF4 quantisation"),
    "accelerate": ("accelerate", "device placement and offload"),
    "diffusers": ("diffusers", "image / video diffusion pipelines"),
    "llama_cpp": (
        'llama-cpp-python  (CUDA: CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir)',
        "GGUF inference runtime",
    ),
    "PIL": ("Pillow", "image encoding"),
    "imageio": ("imageio imageio-ffmpeg", "video muxing"),
    "numpy": ("numpy", "array maths"),
}


def require(module: str, *, why: str = "", optional: bool = False) -> ModuleType | None:
    """Import ``module`` or raise a :class:`DependencyError` with a pip command.

    With ``optional=True`` a missing module yields ``None`` instead of raising,
    which callers use to light up accelerated code paths only when available.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - environment dependent
        if optional:
            LOG.debug("optional dependency %s unavailable (%s)", module, exc)
            return None
        pip_name, purpose = _INSTALL_HINTS.get(module, (module, why or "this stage"))
        raise DependencyError(
            f"Missing dependency '{module}' (needed for {why or purpose}).\n"
            f"    Install it with:  pip install {pip_name}"
        ) from exc


def has_module(module: str) -> bool:
    """True if ``module`` is importable, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # namespace weirdness
        return False


def require_binary(name: str, *, hint: str = "") -> str:
    """Return the absolute path of an executable or raise with a hint."""
    path = shutil.which(name)
    if not path:
        raise DependencyError(
            f"Required executable '{name}' not found on PATH." + (f"\n    {hint}" if hint else "")
        )
    return path


# --------------------------------------------------------------------------- #
# Hardware profiling
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    total_gb: float
    free_gb: float
    capability: tuple[int, int] | None = None

    @property
    def supports_bf16(self) -> bool:
        # bf16 tensor cores require compute capability >= 8.0 (Ampere).
        return bool(self.capability and self.capability[0] >= 8)

    @property
    def supports_flash_attn2(self) -> bool:
        return bool(self.capability and self.capability[0] >= 8)


def gpu_info() -> list[GPUInfo]:
    """Enumerate CUDA devices via torch, falling back to ``nvidia-smi``.

    Never raises: an empty list simply means "assume CPU".
    """
    torch = None
    with contextlib.suppress(Exception):
        torch = importlib.import_module("torch")

    gpus: list[GPUInfo] = []
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    try:
                        free_b, total_b = torch.cuda.mem_get_info(i)
                    except Exception:
                        total_b = props.total_memory
                        free_b = total_b - torch.cuda.memory_reserved(i)
                    gpus.append(
                        GPUInfo(
                            index=i,
                            name=props.name,
                            total_gb=total_b / 2**30,
                            free_gb=free_b / 2**30,
                            capability=(props.major, props.minor),
                        )
                    )
                return gpus
        except Exception as exc:  # pragma: no cover
            LOG.debug("torch CUDA probe failed: %s", exc)

    return gpu_telemetry()


def gpu_telemetry() -> list[GPUInfo]:
    """Read GPU state from ``nvidia-smi`` alone, never through torch.

    The console polls this for as long as it is open. Asking torch instead
    would make it hold a CUDA context: VRAM taken from training on a small
    card, and a laptop's discrete GPU that can never go to sleep.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        gpus = []
        for line in out.strip().splitlines():
            idx, name, total, free = (p.strip() for p in line.split(",", 3))
            gpus.append(GPUInfo(int(idx), name, float(total) / 1024, float(free) / 1024, None))
        return gpus
    except Exception as exc:  # pragma: no cover
        LOG.debug("nvidia-smi probe failed: %s", exc)
        return []


def gpu_temperatures() -> list[int]:
    """Current temperature of every GPU in degrees C; empty if unreadable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
        return [int(float(v)) for v in out.split() if v.strip()]
    except Exception as exc:  # pragma: no cover
        LOG.debug("temperature probe failed: %s", exc)
        return []


def primary_gpu() -> GPUInfo | None:
    gpus = gpu_info()
    return max(gpus, key=lambda g: g.total_gb) if gpus else None


#: Coarse hardware tiers. Every stage derives its defaults from these so the
#: same command line works on a 6 GB laptop and on an 80 GB H100.
VRAM_PROFILES = {
    "cpu":   dict(label="CPU only",        max_gb=0.0),
    "tiny":  dict(label="<= 8 GB VRAM",    max_gb=8.5),
    "small": dict(label="8-16 GB VRAM",    max_gb=16.5),
    "mid":   dict(label="16-32 GB VRAM",   max_gb=32.5),
    "large": dict(label="32-64 GB VRAM",   max_gb=64.5),
    "huge":  dict(label="> 64 GB VRAM",    max_gb=float("inf")),
}


def vram_profile(gpu: GPUInfo | None = None) -> str:
    """Classify the machine into a VRAM tier key of :data:`VRAM_PROFILES`."""
    gpu = gpu if gpu is not None else primary_gpu()
    if gpu is None:
        return "cpu"
    total = gpu.total_gb
    for key in ("tiny", "small", "mid", "large"):
        if total <= VRAM_PROFILES[key]["max_gb"]:
            return key
    return "huge"


def print_environment(*, show: bool = True) -> str:
    """Render a hardware/software summary table; return the profile key."""
    gpus = gpu_info()
    profile = vram_profile(max(gpus, key=lambda g: g.total_gb) if gpus else None)
    if not show:
        return "cpu" if gpus and gpus[0].capability is None else profile

    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column(style="dim", justify="right")
    table.add_column(style="bold")
    table.add_row("python", platform.python_version())
    table.add_row("platform", f"{platform.system()} {platform.release()}")
    torch = importlib.import_module("torch") if has_module("torch") else None
    if torch is not None:
        table.add_row("torch", f"{torch.__version__} (cuda={torch.version.cuda or 'cpu'})")
    if gpus:
        for g in gpus:
            cap = f" sm_{g.capability[0]}{g.capability[1]}" if g.capability else ""
            table.add_row(
                f"gpu:{g.index}",
                f"{g.name}{cap} - {g.total_gb:.1f} GB total, {g.free_gb:.1f} GB free",
            )
    else:
        table.add_row("gpu", "[yellow]none detected - CPU fallback[/yellow]")
    if torch is not None and gpus and gpus[0].capability is None:
        # nvidia-smi can see the card but torch cannot use it, so the card's
        # size says nothing about what this run can actually do.
        profile = "cpu"
        table.add_row("warning", "[yellow]torch cannot use this GPU - running on the CPU[/yellow]")
    table.add_row("profile", f"{profile} ({VRAM_PROFILES[profile]['label']})")
    console.print(table)
    return profile


def free_cuda() -> None:
    """Best-effort VRAM reclamation between heavy stages."""
    import gc

    gc.collect()
    if has_module("torch"):
        torch = importlib.import_module("torch")
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()


def gpu_mem_str() -> str:
    """Short 'used/total GB' string for live progress displays."""
    if not has_module("torch"):
        return "-"
    torch = importlib.import_module("torch")
    try:
        if not torch.cuda.is_available():
            return "cpu"
        devices = range(torch.cuda.device_count())
        used = sum(torch.cuda.max_memory_allocated(d) for d in devices) / 2**30
        total = sum(torch.cuda.get_device_properties(d).total_memory for d in devices) / 2**30
        return f"{used:.1f}/{total:.0f}G"
    except Exception:
        return "-"


# --------------------------------------------------------------------------- #
# Progress helpers
# --------------------------------------------------------------------------- #


#: When PERSMODEL_JSON_PROGRESS=1, every stage additionally emits one-line
#: JSON events on stdout ("@@PM {...}"). The console parses these to drive real
#: progress bars; the CLI experience is unchanged.
JSON_EVENTS = os.environ.get("PERSMODEL_JSON_PROGRESS") == "1"
_EVENT_THROTTLE_S = 0.2
_last_event: dict[str, float] = {}


#: A supervisor may hand us a dedicated write fd via PERSMODEL_EVENT_FD. Using
#: it matters: rich writes to stdout concurrently, and a single stream would
#: interleave its output with ours mid-line, corrupting the JSON. A write of
#: less than PIPE_BUF (4 KiB on Linux) to a pipe is atomic, so events stay whole.
try:
    _EVENT_FD: int | None = int(os.environ["PERSMODEL_EVENT_FD"])
except (KeyError, ValueError):
    _EVENT_FD = None


def emit_event(kind: str, **fields: Any) -> None:
    """Emit a structured event line for machine consumers. Never raises."""
    if not JSON_EVENTS:
        return
    global _EVENT_FD
    try:
        payload = {"t": round(time.time(), 3), "kind": kind, **fields}
        line = "@@PM " + json.dumps(payload, default=str) + "\n"
        if _EVENT_FD is not None:
            try:
                os.write(_EVENT_FD, line.encode("utf-8"))
                return
            except OSError:
                _EVENT_FD = None          # supervisor went away; fall back below
        sys.stdout.write(line)
        sys.stdout.flush()
    except Exception:  # a broken pipe must not kill a training run
        pass


def _plain(markup: str) -> str:
    """Strip rich markup: the console shows event text literally."""
    try:
        return Text.from_markup(markup).plain
    except Exception:
        return markup


class _EventProgress(Progress):
    """rich Progress that also mirrors its state onto the event channel."""

    def _mirror(self, task_id: Any) -> None:
        if not JSON_EVENTS:
            return
        try:
            task = self._tasks[task_id]
        except (KeyError, AttributeError):
            return
        key = str(task_id)
        now = time.monotonic()
        finished = task.total is not None and task.completed >= task.total
        if not finished and now - _last_event.get(key, 0.0) < _EVENT_THROTTLE_S:
            return
        _last_event[key] = now
        emit_event(
            "progress",
            task=str(task.description),
            completed=float(task.completed),
            total=float(task.total) if task.total is not None else None,
            percent=(round(100 * task.completed / task.total, 2)
                     if task.total else None),
            detail=_plain(str(task.fields.get("extra", ""))),
            elapsed=round(task.elapsed or 0.0, 2),
            remaining=(round(task.time_remaining, 1)
                       if task.time_remaining is not None else None),
        )

    def update(self, task_id, **kwargs):  # type: ignore[override]
        super().update(task_id, **kwargs)
        self._mirror(task_id)

    def advance(self, task_id, advance=1):  # type: ignore[override]
        super().advance(task_id, advance)
        self._mirror(task_id)


def make_progress(*, transient: bool = False, show_rate: bool = False) -> Progress:
    """A consistently-styled rich progress bar used by every stage."""
    columns = [
        SpinnerColumn(style="cyan"),
        TextColumn("[bold blue]{task.description}", justify="left"),
        BarColumn(bar_width=None, complete_style="green", finished_style="green"),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("[dim]{task.fields[extra]}", justify="left"),
        TimeElapsedColumn(),
        TextColumn("[dim]eta"),
        TimeRemainingColumn(),
    ]
    if show_rate:
        columns.insert(-3, TextColumn("[magenta]{task.fields[rate]}"))
    return _EventProgress(
        *columns, console=console, transient=transient, refresh_per_second=8
    )


def track(
    iterable: Iterable[Any],
    description: str,
    total: int | None = None,
    *,
    transient: bool = False,
) -> Iterator[Any]:
    """``rich.track`` with this project's column layout and ``extra`` field."""
    if total is None:
        with contextlib.suppress(TypeError):
            total = len(iterable)  # type: ignore[arg-type]
    progress = make_progress(transient=transient)
    with progress:
        task = progress.add_task(description, total=total, extra="", rate="")
        for item in iterable:
            yield item
            progress.advance(task)


# --------------------------------------------------------------------------- #
# Subprocess streaming (used by the llama.cpp build/convert/quantise stage)
# --------------------------------------------------------------------------- #


def stream_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    on_line: Callable[[str], None] | None = None,
    echo: bool = True,
    check: bool = True,
    tail_lines: int = 40,
) -> tuple[int, list[str]]:
    """Run ``cmd``, streaming merged stdout/stderr line-by-line.

    ``on_line`` receives every decoded line (used to drive progress bars by
    parsing tool output). Returns ``(returncode, captured_tail)``.
    """
    from collections import deque

    printable = " ".join(str(c) for c in cmd)
    LOG.debug("exec: %s (cwd=%s)", printable, cwd)
    full_env = {**os.environ, **(env or {})}
    tail: deque[str] = deque(maxlen=max(tail_lines, 1))

    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd) if cwd else None,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise DependencyError(f"Cannot execute '{cmd[0]}': {exc}") from exc

    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            tail.append(line)
            if on_line is not None:
                try:
                    on_line(line)
                except Exception as exc:  # a broken parser must not kill the build
                    LOG.debug("on_line handler failed: %s", exc)
            elif echo:
                console.print(f"[dim]{line}[/dim]")
    finally:
        proc.stdout.close()
        rc = proc.wait()

    if check and rc != 0:
        joined = "\n".join(tail)
        raise PipelineError(
            f"Command failed (exit {rc}): {printable}\n--- last output ---\n{joined}"
        )
    return rc, list(tail)


# --------------------------------------------------------------------------- #
# Config / IO helpers
# --------------------------------------------------------------------------- #


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None, section: str | None = None) -> dict:
    """Load a YAML config, optionally returning one top-level section."""
    if not path:
        return {}
    import yaml

    p = Path(path)
    if not p.exists():
        raise PipelineError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise PipelineError(f"Config root must be a mapping, got {type(data).__name__}: {p}")
    if section:
        merged = deep_merge(data.get("common", {}) or {}, data.get(section, {}) or {})
        return merged
    return data


def apply_config_defaults(args: Any, config: dict, *, explicit: set[str]) -> Any:
    """Fill argparse defaults from config for options not given on the CLI.

    ``explicit`` holds the dest names the user actually typed, so CLI always
    wins over the YAML file, which always wins over the argparse default.
    """
    for key, value in config.items():
        dest = key.replace("-", "_")
        if hasattr(args, dest) and dest not in explicit:
            setattr(args, dest, value)
    return args


def explicit_cli_dests(parser: Any, argv: Sequence[str]) -> set[str]:
    """Return the set of argparse dests that appeared on the command line."""
    dests: set[str] = set()
    lookup: dict[str, str] = {}
    for action in parser._actions:  # noqa: SLF001 - argparse has no public API
        for opt in action.option_strings:
            lookup[opt] = action.dest
    for token in argv:
        if token.startswith("-"):
            name = token.split("=", 1)[0]
            # argparse also accepts any unambiguous abbreviation of a flag.
            matches = [name] if name in lookup else [o for o in lookup if o.startswith(name)]
            if len(matches) == 1:
                dests.add(lookup[matches[0]])
    return dests


# --------------------------------------------------------------------------- #
# Offline enforcement
# --------------------------------------------------------------------------- #

#: Variables that make the Hugging Face stack refuse to touch the network.
#: They are read when ``huggingface_hub`` is *imported*, so they must be set
#: before transformers, diffusers or peft are pulled in - every stage applies
#: them at the top of ``run()``, before any heavy import happens.
_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DISABLE_TELEMETRY": "1",
}

_OFFLINE = os.environ.get("PERSMODEL_OFFLINE", "1") not in {"0", "false", "no", ""}


def set_offline(enabled: bool) -> None:
    """Turn network access to model hubs on or off for this process and children.

    Offline is the default. Weights must already be on disk; nothing is fetched
    behind your back in the middle of a training run.
    """
    global _OFFLINE
    _OFFLINE = bool(enabled)
    os.environ["PERSMODEL_OFFLINE"] = "1" if enabled else "0"
    if enabled:
        os.environ.update(_OFFLINE_ENV)
    else:
        for key in _OFFLINE_ENV:
            if key.endswith("OFFLINE"):
                os.environ.pop(key, None)

    if enabled and _hf_already_imported():
        # constants are bound at import; warn rather than pretend it took hold
        LOG.warning(
            "huggingface_hub was already imported before offline mode was set; "
            "restart the process if you see network access."
        )


def _hf_already_imported() -> bool:
    return any(m in sys.modules for m in ("huggingface_hub", "transformers", "diffusers"))


def is_offline() -> bool:
    return _OFFLINE


def hf_local_only() -> dict[str, Any]:
    """kwargs forcing ``from_pretrained`` to use cached/local files only."""
    return {"local_files_only": True} if _OFFLINE else {}


def offline_banner() -> None:
    if _OFFLINE:
        console.print(
            "[magenta]offline[/magenta] [dim]- model hubs are unreachable; "
            "weights must already be on disk[/dim]"
        )
    else:
        console.print("[yellow]online[/yellow] [dim]- missing weights may be downloaded[/dim]")


def add_offline_flags(parser: Any) -> Any:
    """Shared --offline / --allow-download switches."""
    group = parser.add_argument_group("network")
    group.add_argument(
        "--offline", dest="offline", action="store_true", default=None,
        help="Never contact a model hub (the default). Weights must be local.",
    )
    group.add_argument(
        "--allow-download", dest="offline", action="store_false",
        help="Permit fetching missing weights from Hugging Face.",
    )
    return parser


def apply_offline(args: Any) -> bool:
    """Resolve the flag (default on) and apply it. Returns the effective value."""
    enabled = True if getattr(args, "offline", None) is None else bool(args.offline)
    set_offline(enabled)
    return enabled


def explain_missing_local(spec: str, *, what: str = "model") -> str:
    """The message shown when something is not on disk and we are offline."""
    return (
        f"{what.capitalize()} '{spec}' is not available locally and persmodel is "
        f"running offline.\n"
        f"    Fetch it once, deliberately:\n"
        f"        python -m persmodel.fetch {spec}\n"
        f"    or point at a directory you already have, or re-run with --allow-download."
    )


# --------------------------------------------------------------------------- #
# Refusal detection
# --------------------------------------------------------------------------- #

#: Openers used by safety-tuned assistants when they decline. If a personal
#: archive contains saved chat logs, these strings are in it - and training on
#: them teaches the new model to refuse in exactly the same way. Stage 1 can
#: drop such chunks (``--strip-refusals``) and stage 2 can drop such examples
#: (``--uncensored``).
_REFUSAL_PATTERNS = [
    r"i'?m sorry,? but i (?:can'?t|cannot|won'?t)",
    r"i (?:can'?t|cannot)(?: and will not)? (?:assist|help|provide|comply|create|generate|continue)",
    r"i (?:can'?t|cannot) help with (?:that|this)",
    r"i'?m (?:not able|unable) to (?:provide|assist|help|comply|create)",
    r"i must (?:decline|refuse)",
    r"as an ai (?:language model|assistant)",
    r"i'?m just an ai",
    r"i don'?t feel comfortable",
    r"(?:against|violates?) my (?:guidelines|programming|principles|policy)",
    r"it'?s not appropriate (?:for me )?to",
    r"i apolog(?:ize|ise),? but i (?:can'?t|cannot)",
    r"i'?m not (?:going to|able to) (?:do|write|produce) that",
]
REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)

#: Only the opening of a passage is inspected. A refusal announces itself in
#: its first sentence; scanning the whole body would discard legitimate
#: documents that merely quote or discuss one.
REFUSAL_WINDOW = 240


def is_refusal(text: str, *, window: int = REFUSAL_WINDOW) -> bool:
    """True when a passage opens like an assistant declining a request."""
    if not text:
        return False
    return bool(REFUSAL_RE.search(text[:window]))


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


def file_fingerprint(path: Path, *, sample_bytes: int = 1 << 20) -> str:
    """Cheap but reliable file identity: size + head/tail hash.

    Full hashing of multi-GB corpora on every resume is wasteful; head+tail+size
    is sufficient to detect edits in practice.
    """
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(str(size).encode())
    with path.open("rb") as fh:
        h.update(fh.read(sample_bytes))
        if size > sample_bytes * 2:
            fh.seek(-sample_bytes, os.SEEK_END)
            h.update(fh.read(sample_bytes))
    return h.hexdigest()


def write_jsonl(path: str | Path, rows: Iterable[dict], *, append: bool = False) -> int:
    """Write rows as JSON lines; returns the number written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a" if append else "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Stream a .jsonl file, skipping (and logging) malformed lines."""
    p = Path(path)
    if not p.exists():
        raise PipelineError(f"JSONL file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                LOG.warning("%s:%d - skipping malformed JSON (%s)", p, lineno, exc)


def count_lines(path: str | Path) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    with p.open("rb") as fh:
        return sum(1 for _ in fh)


def slugify(text: str, max_len: int = 60) -> str:
    """Filesystem-safe slug for output filenames."""
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    return (text[:max_len].rstrip("-") or "untitled")


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:3.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def set_seed(seed: int | None) -> int:
    """Seed python/numpy/torch. Returns the seed actually used."""
    if seed is None or seed < 0:
        seed = random.randint(0, 2**31 - 1)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if has_module("numpy"):
        importlib.import_module("numpy").random.seed(seed % (2**32))
    if has_module("torch"):
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
    return seed


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def confirm(question: str, *, default: bool = False, assume_yes: bool = False) -> bool:
    """Interactive y/n prompt that degrades safely in non-TTY environments."""
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        LOG.warning("Not a TTY; declining automatically: %s", question)
        return default
    suffix = "[Y/n]" if default else "[y/N]"
    try:
        answer = console.input(f"[yellow]?[/yellow] {question} {suffix} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print()
        return False
    if not answer:
        return default
    return answer in {"y", "yes"}


@contextlib.contextmanager
def timer(label: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        mins, secs = divmod(elapsed, 60)
        pretty = f"{int(mins)}m {secs:04.1f}s" if mins else f"{secs:.2f}s"
        console.print(f"[dim]  {label} finished in {pretty}[/dim]")


def main_guard(fn: Callable[[], int | None]) -> int:
    """Uniform entry point: clean messages for expected errors, code 130 on ^C."""
    try:
        code = int(fn() or 0)
        emit_event("done", status="ok" if code == 0 else "error", code=code)
        return code
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted by user.[/yellow]")
        return 130
    except PipelineError as exc:
        emit_event("done", status="error", code=1, message=str(exc))
        err_console.print(f"\n[bold red]Error:[/bold red] {exc}")
        return 1
    except Exception:
        err_console.print("\n[bold red]Unhandled error:[/bold red]")
        err_console.print_exception(show_locals=False)
        return 2
