"""Supervised execution of pipeline stages as background processes.

Each stage runs as ``python -m persmodel.<stage>`` with
``PERSMODEL_JSON_PROGRESS=1``. Human output arrives on stdout; machine-readable
``@@PM {...}`` events arrive on a dedicated inherited file descriptor, because
rich writes to stdout concurrently and a single stream tears event lines in
half.

The runner is UI-agnostic: it reports through callbacks, so the TUI, a plain
script, or a test harness can all drive it.

Rules
-----
* argv is always a **list** - never a shell string - so no parameter can inject
  a command.
* One stage at a time: two stages fighting over one GPU helps nobody.
* Cancellation escalates SIGTERM -> SIGKILL across the whole process group, so
  children (cmake, llama-quantize) die with their parent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from persmodel import sources as sources_store
from persmodel.common import is_offline
from persmodel.finetune import ALGORITHMS, OPTIMIZERS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENT_PREFIX = "@@PM "
MAX_TRANSCRIPT = 4000


def _human(n: float | None) -> str:
    if not n:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


class StageError(RuntimeError):
    """Invalid request: unknown stage, bad parameters, or one already running."""


STAGE_LABELS = {
    "ingest": "Ingest",
    "finetune": "Fine-tune",
    "gguf": "Compile GGUF",
    "media": "Generate media",
}
STAGE_ORDER = list(STAGE_LABELS)
STAGE_OUTPUT = {
    "ingest": "corpus.jsonl",
    "finetune": "LoRA adapter",
    "gguf": "model.gguf",
    "media": "images / video",
}

CORPUS = PROJECT_ROOT / "data" / "processed" / "corpus.jsonl"
ADAPTER_DIR = PROJECT_ROOT / "out" / "adapters" / "tui-run"
GGUF_DIR = PROJECT_ROOT / "out" / "gguf"
MEDIA_DIR = PROJECT_ROOT / "out" / "media"

ALLOWED_QUANTS = {
    "Q2_K", "Q3_K_M", "Q4_0", "Q4_K_M", "Q5_K_M",
    "Q6_K", "Q8_0", "IQ4_XS", "IQ3_M", "F16", "BF16",
}
ALLOWED_ROPE = {"none", "linear", "dynamic", "yarn"}
ALLOWED_ALGORITHMS = {"auto", *ALGORITHMS}
ALLOWED_OPTIMIZERS = {"auto", *OPTIMIZERS}
MAX_TRAIN_TIMES = 10_000


# --------------------------------------------------------------------------- #
# Parameter coercion
# --------------------------------------------------------------------------- #


def _s(params: dict, key: str, default: str = "", *, maxlen: int = 400) -> str:
    raw = params.get(key, default)
    if raw is None:
        return default
    text = str(raw).strip()[:maxlen]
    return "".join(ch for ch in text if ch.isprintable())


def _i(params: dict, key: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(float(params.get(key, default)))))
    except (TypeError, ValueError):
        return default


def _b(params: dict, key: str, default: bool = False) -> bool:
    value = params.get(key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _train_times(params: dict) -> int:
    """The exact count asked for; a silently adjusted number would be a lie."""
    raw = str(params.get("times", "")).strip()
    if not raw.isdecimal() or not 1 <= int(raw) <= MAX_TRAIN_TIMES:
        raise StageError(f"Train times must be a whole number from 1 to {MAX_TRAIN_TIMES:,}.")
    return int(raw)


def last_training_was_full() -> bool:
    """True when ADAPTER_DIR holds a complete model rather than an add-on.

    Every fine-tune shares that folder, so files from an earlier run of the
    other kind can still be there. The latest run's own record settles it.
    """
    try:
        record = json.loads((ADAPTER_DIR / "persmodel_training.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    has_model = (ADAPTER_DIR / "config.json").exists()
    algorithm = record.get("algorithm")
    if algorithm is None:  # a run from before algorithms were recorded
        return has_model and not (ADAPTER_DIR / "adapter_config.json").exists()
    return algorithm == "full" and has_model


# --------------------------------------------------------------------------- #
# Command construction
# --------------------------------------------------------------------------- #


def build_command(stage: str, params: dict[str, Any]) -> tuple[list[str], str]:
    """Return ``(argv, summary)``; raise :class:`StageError` with a precise reason."""
    python = sys.executable or "python3"
    base = [python, "-u", "-m", f"persmodel.{stage}"]

    if stage == "ingest":
        selected = sources_store.load()
        if not selected:
            raise StageError(
                "No source locations selected. Press [b]a[/b] to add the folders "
                "holding your documents - they are read in place, never copied."
            )
        live = [p for p in selected if Path(p).exists()]
        if not live:
            raise StageError("Every selected source path is missing or unreadable.")
        stats = sources_store.summary()
        if stats["total_files"] == 0:
            raise StageError(
                "The selected locations contain no ingestible documents "
                f"({', '.join(sorted(sources_store.SUPPORTED))})."
            )
        argv = base + [
            "--input", *live,
            "--out", str(CORPUS),
            "--format", "both",
            "--val-split", "0.02",
            "--resume",
        ]
        tokenizer = _s(params, "base_model")
        if tokenizer:
            argv += ["--tokenizer", tokenizer]
        if _b(params, "uncensored"):
            argv.append("--uncensored")
        note = " · uncensored" if _b(params, "uncensored") else ""
        return argv, f"{stats['total_files']:,} documents from {len(live)} location(s){note}"

    if stage == "finetune":
        if not CORPUS.exists():
            raise StageError(f"{CORPUS.name} does not exist yet. Run Ingest first.")
        base_model = _s(params, "base_model")
        if not base_model:
            raise StageError("A base model is required for fine-tuning.")
        rope = _s(params, "rope_scaling", "none").lower()
        if rope not in ALLOWED_ROPE:
            raise StageError(f"Unsupported RoPE mode '{rope}'.")
        algorithm = _s(params, "algorithm", "auto").lower()
        if algorithm not in ALLOWED_ALGORITHMS:
            raise StageError(f"Unsupported algorithm '{algorithm}'.")
        optimizer = _s(params, "optimizer", "auto").lower()
        if optimizer not in ALLOWED_OPTIMIZERS:
            raise StageError(f"Unsupported optimizer '{optimizer}'.")
        times = _train_times(params)
        argv = base + [
            "--dataset", str(CORPUS),
            "--base-model", base_model,
            "--rope-scaling", rope,
            "--algorithm", algorithm,
            "--optim", optimizer,
            "--times", str(times),
            "--output", str(ADAPTER_DIR),
        ]
        # Left blank, the stage picks what suits this GPU and this model.
        seq = "auto"
        if str(params.get("max_seq_len") or "").strip():
            seq = str(_i(params, "max_seq_len", 4096, 256, 1_048_576))
            argv += ["--max-seq-len", seq]
        val = CORPUS.with_suffix(".val.jsonl")
        if val.exists():
            argv += ["--eval-dataset", str(val)]
        if _b(params, "uncensored"):
            argv.append("--uncensored")
        if _b(params, "smoke_test"):
            argv.append("--smoke-test")
        note = " · uncensored" if _b(params, "uncensored") else ""
        amount = (f"smoke test: 3 steps only, not {times}x" if _b(params, "smoke_test")
                  else f"trained {times}x")
        return argv, f"{base_model} @ {seq} ctx · {algorithm} · {amount}{note}"

    if stage == "gguf":
        quant = _s(params, "quant", "Q4_K_M").upper()
        if quant not in ALLOWED_QUANTS:
            raise StageError(f"Unsupported quantisation '{quant}'.")
        if last_training_was_full():
            argv = base + ["--model", str(ADAPTER_DIR), "--quant", quant, "--out-dir", str(GGUF_DIR)]
            return argv, f"fully trained model -> {quant}"
        base_model = _s(params, "base_model")
        if not base_model:
            raise StageError("A base model is required to merge the adapter.")
        argv = base + ["--model", base_model, "--quant", quant, "--out-dir", str(GGUF_DIR)]
        if (ADAPTER_DIR / "adapter_config.json").exists():
            argv += ["--adapter", str(ADAPTER_DIR)]
            return argv, f"{base_model} + adapter -> {quant}"
        return argv, f"{base_model} -> {quant}"

    if stage == "media":
        prompt = _s(params, "prompt", maxlen=900)
        if not prompt:
            raise StageError("A media prompt is required.")
        model = _s(params, "media_model") or "stabilityai/stable-diffusion-xl-base-1.0"
        argv = base + [
            "--task", "image",
            "--model", model,
            "--prompt", prompt,
            "--out-dir", str(MEDIA_DIR),
            "--steps", str(_i(params, "steps", 30, 1, 200)),
            "--size", _s(params, "size", "auto"),
            "--n", str(_i(params, "count", 1, 1, 16)),
        ]
        return argv, f"{prompt[:52]}"

    raise StageError(f"Unknown stage '{stage}'.")


# --------------------------------------------------------------------------- #
# Log severity
# --------------------------------------------------------------------------- #

#: "files failed  0" is a summary row, not an error - a zero count wins.
_ZERO_COUNT = re.compile(r"\b(?:failed|failures|errors?)\b[\s.:]*0\b", re.I)
_ERR = re.compile(r"\b(?:error|errors|traceback|exception|fatal|failed|failure)\b"
                  r"|cuda out of memory", re.I)
_WARN = re.compile(r"\b(?:warning|warn|skipping|skipped|falling back|deprecat\w*)\b", re.I)
_OK = re.compile(r"\b(?:complete|completed|saved|wrote|written|ready|success)\b", re.I)


def classify(line: str) -> str:
    if _ZERO_COUNT.search(line):
        return ""
    if _ERR.search(line):
        return "err"
    if _WARN.search(line):
        return "warn"
    if _OK.search(line):
        return "ok"
    return ""


# --------------------------------------------------------------------------- #
# Job + runner
# --------------------------------------------------------------------------- #


@dataclass
class Job:
    id: str
    stage: str
    argv: list[str]
    summary: str
    status: str = "running"            # running | ok | error | cancelled
    code: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    percent: float = 0.0
    detail: str = ""
    remaining: float | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    transcript: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_TRANSCRIPT))

    @property
    def command(self) -> str:
        return " ".join(self.argv)

    @property
    def elapsed(self) -> float:
        return (self.ended or time.time()) - self.started


class Runner:
    """Runs one stage at a time and reports through callbacks.

    ``on_log(line, level)``       every line the process writes
    ``on_progress(job)``          percent / detail / remaining changed
    ``on_state(job)``             started, finished, cancelled
    """

    def __init__(
        self,
        on_log: Callable[[str, str], None] | None = None,
        on_progress: Callable[[Job], None] | None = None,
        on_state: Callable[[Job], None] | None = None,
    ) -> None:
        self.on_log = on_log or (lambda line, level: None)
        self.on_progress = on_progress or (lambda job: None)
        self.on_state = on_state or (lambda job: None)
        self.current: Job | None = None
        self.history: list[Job] = []
        self._proc: asyncio.subprocess.Process | None = None
        self._pump: asyncio.Task | None = None
        self._events: asyncio.Task | None = None
        self._starting = False

    # -- state -------------------------------------------------------------- #

    @property
    def busy(self) -> bool:
        return self.current is not None or self._starting

    def stage_states(self) -> dict[str, str]:
        """idle = never run, ready = produced output, error = failed."""
        states = {s: "idle" for s in STAGE_LABELS}
        for job in self.history[-12:]:
            if job.status == "ok":
                states[job.stage] = "ready"
            elif job.status == "error":
                states[job.stage] = "error"
            else:
                states[job.stage] = "idle"
        if self.current:
            states[self.current.stage] = "running"
        return states

    # -- lifecycle ---------------------------------------------------------- #

    async def start(self, stage: str, params: dict[str, Any]) -> Job:
        if stage not in STAGE_LABELS:
            raise StageError(f"Unknown stage '{stage}'.")
        if self.busy:
            raise StageError("A stage is already running. Abort it first.")

        # Off the event loop: ingest counts every selected file before it starts.
        self._starting = True
        try:
            argv, summary = await asyncio.to_thread(build_command, stage, params)
        finally:
            self._starting = False
        job = Job(id=uuid.uuid4().hex[:8], stage=stage, argv=argv, summary=summary)
        self.current = job

        event_r, event_w = os.pipe()
        os.set_inheritable(event_w, True)
        env = {
            **os.environ,
            "PERSMODEL_JSON_PROGRESS": "1",
            "PERSMODEL_EVENT_FD": str(event_w),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(PROJECT_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
            "TERM": "dumb",
            "NO_COLOR": "1",
            "COLUMNS": "120",
            "TOKENIZERS_PARALLELISM": "false",
            # These libraries print the same banner from every worker process.
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TRANSFORMERS_VERBOSITY": "error",
            "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
            "BITSANDBYTES_NOWELCOME": "1",
            # Offline is inherited explicitly: the child reads these at import.
            "PERSMODEL_OFFLINE": "1" if is_offline() else "0",
        }
        if is_offline():
            env.update({
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            })

        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(event_w,),
                # Progress bars rewrite one line with \r, never ending it; on a
                # long model load that outgrows the default 64 KiB line limit.
                limit=2**24,
            )
        except BaseException:
            os.close(event_r)
            os.close(event_w)
            self.current = None
            raise
        os.close(event_w)

        self.on_log(f"$ {job.command}", "cmd")
        self.on_log(f"{STAGE_LABELS[stage]} started - {summary}", "sys")
        self.on_state(job)

        self._events = asyncio.create_task(self._read_events(job, event_r))
        self._pump = asyncio.create_task(self._read_output(job))
        return job

    async def cancel(self) -> bool:
        job, proc = self.current, self._proc
        if job is None or proc is None or proc.returncode is not None:
            return False
        job.status = "cancelled"
        self.on_log("termination signal sent", "warn")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=8)
        except asyncio.TimeoutError:
            self.on_log("grace period expired - forcing kill", "err")
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return True

    async def shutdown(self) -> None:
        """Stop any running stage; used when the app exits."""
        if self.current:
            await self.cancel()
        for task in (self._pump, self._events):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    # -- pumps -------------------------------------------------------------- #

    async def _read_events(self, job: Job, read_fd: int) -> None:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        pipe = os.fdopen(read_fd, "rb", 0)
        try:
            transport, _ = await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), pipe
            )
        except Exception:
            pipe.close()
            return
        try:
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith(EVENT_PREFIX):
                    self._handle_event(job, line[len(EVENT_PREFIX):])
        except (asyncio.CancelledError, OSError):
            raise
        finally:
            with contextlib.suppress(Exception):
                transport.close()

    async def _read_output(self, job: Job) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                # rstrip(): COLUMNS makes rich pad every line to full width.
                line = raw.decode("utf-8", "replace").rstrip().rsplit("\r", 1)[-1].rstrip()
                if not line.strip():
                    continue
                if line.startswith(EVENT_PREFIX):
                    self._handle_event(job, line[len(EVENT_PREFIX):])
                    continue
                job.transcript.append(line)
                self.on_log(line, classify(line))
            code = await proc.wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.on_log(f"supervisor error: {exc}", "err")
            code = -1
        finally:
            job.ended = time.time()

        if job.status != "cancelled":
            job.status = "ok" if code == 0 else "error"
        job.code = code
        if job.status == "ok":
            job.percent = 100.0

        word = {"ok": "complete", "cancelled": "aborted"}.get(job.status, "failed")
        self.on_log(
            f"{STAGE_LABELS[job.stage]} {word} (exit {code}, {job.elapsed:.1f}s)",
            "ok" if job.status == "ok" else "warn" if job.status == "cancelled" else "err",
        )
        # Repeat the destinations last, so they are the final thing on screen
        # rather than scrolled away above the summary tables.
        for art in job.artifacts:
            size = art.get("bytes")
            suffix = f"   ({_human(size)})" if isinstance(size, (int, float)) else ""
            self.on_log(f"→ {art['path']}{suffix}", "artifact")

        if self._events is not None:
            self._events.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._events
            self._events = None

        self.history.append(job)
        del self.history[:-40]
        self.current = None
        self._proc = None
        self.on_state(job)

    def _handle_event(self, job: Job, payload: str) -> None:
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            return
        kind = event.get("kind")
        if kind == "progress":
            pct = event.get("percent")
            if pct is not None:
                job.percent = float(pct)
            job.detail = str(event.get("detail") or event.get("task") or "")
            remaining = event.get("remaining")
            job.remaining = float(remaining) if isinstance(remaining, (int, float)) else None
            self.on_progress(job)
        elif kind == "artifact":
            # Where the file landed is the single most useful line of a long
            # run, so it gets its own level and is repeated at the end.
            path = str(event.get("path", ""))
            if not path:
                return
            job.artifacts.append({
                "path": path,
                "name": event.get("name") or Path(path).name,
                "bytes": event.get("bytes"),
                "artifact_kind": event.get("artifact_kind", "file"),
            })
            size = event.get("bytes")
            suffix = f"   ({_human(size)})" if isinstance(size, (int, float)) else ""
            self.on_log(f"created → {path}{suffix}", "artifact")
        elif kind == "stage":
            self.on_log(str(event.get("title", "")), "sys")
        elif kind == "done" and event.get("message"):
            self.on_log(str(event["message"]), "err")
