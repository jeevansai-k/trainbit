"""persmodel console — the terminal interface to the whole pipeline.

    python -m persmodel

Every action starts a real background process (``python -m persmodel.<stage>``);
the command is printed before it runs and the progress bar is driven by that
process's own structured events, not by an animation.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.errors import MarkupError
from rich.markup import escape
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Footer, Input, RichLog, Select, Static, Switch

from persmodel import fetch
from persmodel import sources as src
from persmodel.common import GPUInfo, gpu_telemetry, is_offline, vram_profile
from persmodel.finetune import ALGORITHMS, AUTO_BLURB, OPTIMIZERS, SUGGESTED_BASES
from persmodel.runner import (
    STAGE_LABELS,
    STAGE_ORDER,
    STAGE_OUTPUT,
    Job,
    Runner,
    StageError,
)
from persmodel.tui.screens import Confirm, Help, SourcePicker
from persmodel.tui.widgets import (
    C,
    Gauge,
    OperationPanel,
    PipelineFlow,
    SourceList,
    Sparkline,
    Stat,
    StatBlock,
)

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = SUGGESTED_BASES["tiny"]

LOG_TONE = {
    "": C["muted"],
    "sys": C["accenthi"] if "accenthi" in C else C["accent"],
    "cmd": C["cyan"],
    "ok": C["ok"],
    "warn": C["warn"],
    "err": C["err"],
    "dim": C["dim"],
    "artifact": f"{C['ok']} bold",
}


# --------------------------------------------------------------------------- #
# Messages (runner callbacks fire inside the event loop; routing them through
# Textual messages keeps every widget mutation on the app's own timeline)
# --------------------------------------------------------------------------- #


class LogLine(Message):
    def __init__(self, line: str, level: str) -> None:
        super().__init__()
        self.line = line
        self.level = level


class Progressed(Message):
    def __init__(self, job: Job) -> None:
        super().__init__()
        self.job = job


class StateChanged(Message):
    def __init__(self, job: Job) -> None:
        super().__init__()
        self.job = job


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


class PersmodelApp(App[None]):
    CSS_PATH = "app.tcss"
    TITLE = "persmodel"

    BINDINGS = [
        Binding("1", "run('ingest')", "ingest"),
        Binding("2", "run('finetune')", "fine-tune"),
        Binding("3", "run('gguf')", "gguf"),
        Binding("4", "run('media')", "media"),
        Binding("x", "abort", "abort"),
        Binding("a", "add_source", "add source"),
        Binding("d", "remove_source", "remove", show=False),
        Binding("D", "clear_sources", "clear sources", show=False),
        Binding("up", "cursor(-1)", "up", show=False),
        Binding("down", "cursor(1)", "down", show=False),
        Binding("c", "clear_log", "clear", show=False),
        Binding("f", "toggle_follow", "follow", show=False),
        Binding("question_mark", "help", "help"),
        Binding("q", "quit", "quit"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.runner = Runner(
            on_log=lambda line, level: self.post_message(LogLine(line, level)),
            on_progress=lambda job: self.post_message(Progressed(job)),
            on_state=lambda job: self.post_message(StateChanged(job)),
        )
        self.sources: dict[str, Any] = {"sources": [], "total_files": 0, "total_bytes": 0}
        self.cursor = 0
        self.follow = True
        self.vram_history: list[float] = []
        self.gpu_label = "no gpu"
        self.base_suggested = False

    # -- layout ------------------------------------------------------------ #

    def compose(self) -> ComposeResult:
        yield Static(id="topbar")

        with Horizontal(id="main"):
            with VerticalScroll(id="left"):
                with Vertical(id="p-sources", classes="panel"):
                    yield SourceList(id="sourcelist")
                    yield Static(id="sourcefoot")

                with Vertical(id="p-params", classes="panel"):
                    with Horizontal(classes="field-row"):
                        yield Static("base model", classes="field-label")
                        yield Input(
                            value=DEFAULT_BASE,
                            id="f-base", compact=True,
                        )
                    with Horizontal(id="f-algo-row", classes="field-row"):
                        yield Static("algorithm", classes="field-label")
                        yield Select(
                            [("auto", "auto"), *((a.title, a.key) for a in ALGORITHMS.values())],
                            value="auto", allow_blank=False, id="f-algo", compact=True,
                        )
                    yield Static(AUTO_BLURB, id="f-algo-note")
                    with Horizontal(classes="field-row"):
                        yield Static("optimizer", classes="field-label")
                        yield Select(
                            [("auto", "auto"), *((o.title, o.key) for o in OPTIMIZERS.values())],
                            value="auto", allow_blank=False, id="f-optim", compact=True,
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("train times", classes="field-label")
                        yield Input(value="2", id="f-times", type="integer", compact=True)
                    with Horizontal(classes="field-row"):
                        yield Static("context", classes="field-label")
                        yield Input(placeholder="auto", id="f-seq", type="integer", compact=True)
                    with Horizontal(classes="field-row"):
                        yield Static("rope", classes="field-label")
                        yield Select(
                            [(o, o) for o in ("none", "linear", "dynamic", "yarn")],
                            value="none", allow_blank=False, id="f-rope", compact=True,
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("quant", classes="field-label")
                        yield Select(
                            [(o, o) for o in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS")],
                            value="Q4_K_M", allow_blank=False, id="f-quant", compact=True,
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("prompt", classes="field-label")
                        yield Input(
                            value="rain-slick neon alley, 35mm, shallow depth of field",
                            id="f-prompt", compact=True,
                        )
                    with Horizontal(classes="field-row"):
                        yield Static("uncensored", classes="field-label")
                        yield Switch(value=True, id="f-uncensored")
                    with Horizontal(classes="field-row"):
                        yield Static("smoke test", classes="field-label")
                        yield Switch(value=False, id="f-smoke")

                with Vertical(id="p-hardware", classes="panel"):
                    yield Gauge(id="vram-gauge")
                    yield Sparkline(id="vram-spark")
                    yield StatBlock(id="hw-stats")

            with Vertical(id="right"):
                with Vertical(id="p-pipeline", classes="panel"):
                    yield PipelineFlow(id="pipeline")
                with Vertical(id="p-operation", classes="panel"):
                    yield OperationPanel(id="operation")
                with Vertical(id="p-output", classes="panel"):
                    yield RichLog(id="output", markup=False, highlight=False,
                                  wrap=True, max_lines=2000, auto_scroll=True)

        yield Footer()

    # -- lifecycle --------------------------------------------------------- #

    def on_mount(self) -> None:
        self.query_one("#p-sources").border_title = "sources"
        self.query_one("#p-params").border_title = "parameters"
        self.query_one("#p-hardware").border_title = "hardware"
        self.query_one("#p-pipeline").border_title = "pipeline"
        self.query_one("#p-operation").border_title = "operation"
        self.query_one("#p-output").border_title = "output"

        self.refresh_sources()
        self.refresh_pipeline()
        self.query_one(OperationPanel).show_idle(
            "nothing running — press 1 to ingest, ? for keys"
        )
        self.set_interval(1.0, self.tick)
        self.set_interval(2.0, self.refresh_hardware)
        self.refresh_hardware()
        self.tick()

        self.log_line("persmodel console ready", "sys")
        self.log_line("sources are read in place — no documents are copied", "dim")

    async def on_unmount(self) -> None:
        await self.runner.shutdown()

    # -- periodic ---------------------------------------------------------- #

    def tick(self) -> None:
        job = self.runner.current
        clock = datetime.now().strftime("%H:%M:%S")
        name = self.gpu_label

        bar = Text()
        bar.append(" ◆ ", style=f"{C['accent']} bold")
        bar.append("persmodel", style=f"{C['text']} bold")
        bar.append(" · ", style=C["track"])
        bar.append("console", style=C["dim"])
        bar.append("    ")

        if job:
            spin = "◐◓◑◒"[int(time.time() * 4) % 4]
            bar.append(f"{spin} ", style=C["run"])
            bar.append(f"{STAGE_LABELS[job.stage]}", style=f"{C['run']} bold")
            bar.append(f" {job.percent:.0f}%", style=C["run"])
        else:
            bar.append("● ", style=C["ok"])
            bar.append("idle", style=C["muted"])

        bar.append("    ")
        if is_offline():
            bar.append("⛓ offline", style=C["accenthi"])
        else:
            bar.append("◉ online", style=C["warn"])

        docs = self.sources.get("total_files", 0)
        bar.append("    ")
        bar.append(f"{docs:,}", style=C["cyan"] if docs else C["track"])
        bar.append(" docs", style=C["dim"])
        bar.append("    ")
        bar.append(name, style=C["dim"])
        bar.append("    ")
        bar.append(clock, style=C["track"])
        self.query_one("#topbar", Static).update(bar)

        if job:
            self.query_one(OperationPanel).show_running(
                job.stage, job.percent, job.detail, job.elapsed, job.remaining
            )

    def refresh_hardware(self) -> None:
        self.run_worker(self._poll_gpus, thread=True, exclusive=True, group="gpus", exit_on_error=False)

    def _poll_gpus(self) -> None:
        # Only needed once, and it walks models/ - so here, off the UI thread.
        usable = None if self.base_suggested else fetch.list_usable()
        self._from_thread(self._show_gpus, gpu_telemetry(), usable)

    def _from_thread(self, callback: Any, *args: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the app closed mid-poll
            self.call_from_thread(callback, *args)

    def _show_gpus(self, gpus: list[GPUInfo], usable: list[str] | None = None) -> None:
        block = self.query_one("#hw-stats", StatBlock)
        gauge = self.query_one("#vram-gauge", Gauge)
        spark = self.query_one("#vram-spark", Sparkline)
        strongest = max(gpus, key=lambda g: g.total_gb) if gpus else None

        if not self.base_suggested and usable is not None:
            # Only ever replaces the untouched starting value. The tier's
            # suggestion is useless if it is not on disk: training runs
            # offline, so prefer a model that is actually there.
            self.base_suggested = True
            field = self.query_one("#f-base", Input)
            if field.value == DEFAULT_BASE:
                # No GPU means CPU training: suggest the smallest tier's model.
                suggestion = SUGGESTED_BASES[vram_profile(strongest) if strongest else "tiny"]
                if suggestion not in usable and usable:
                    suggestion = usable[0]
                    self.log_line(f"base model set to {suggestion}, the one ready on this disk", "dim")
                field.value = suggestion

        if not gpus:
            gauge.update(Text("no CUDA device detected", style=C["dim"]))
            spark.update(Text(""))
            block.show([Stat("mode", "cpu only", C["warn"])])
            return

        model = strongest.name.replace("NVIDIA GeForce ", "")
        self.gpu_label = model if len(gpus) == 1 else f"{len(gpus)} x {model}"

        total = sum(g.total_gb for g in gpus)
        free = sum(g.free_gb for g in gpus)
        used = max(0.0, total - free)
        frac = used / total if total else 0.0
        self.vram_history.append(frac)
        del self.vram_history[:-24]

        gauge.show("vram", frac, f"{used:.1f}/{total:.0f}G")
        spark.show("hist", self.vram_history, f"{frac*100:.0f}%")
        block.show([
            Stat("device", self.gpu_label[:22], C["cyan"]),
            Stat("free", f"{free:.1f} GB", C["text"]),
        ])

    # -- rendering --------------------------------------------------------- #

    def log_line(self, line: str, level: str = "") -> None:
        out = self.query_one("#output", RichLog)
        stamp = datetime.now().strftime("%H:%M:%S")
        text = Text()
        text.append(f"{stamp} ", style=C["track"])
        text.append(line, style=LOG_TONE.get(level, C["muted"]))
        out.write(text, scroll_end=self.follow)

    def refresh_sources(self) -> None:
        # Counting files on a big or slow disk can take minutes: never on the UI.
        self.run_worker(self._scan_sources, thread=True, exclusive=True, group="sources", exit_on_error=False)

    def _scan_sources(self) -> None:
        self._from_thread(self._show_sources, src.summary())

    def _show_sources(self, summary: dict[str, Any]) -> None:
        self.sources = summary
        items = self.sources["sources"]
        self.cursor = min(self.cursor, max(len(items) - 1, 0))
        self.cursor = max(0, min(self.cursor, len(items) - 1)) if items else 0
        self.query_one(SourceList).show(items, self.cursor)

        foot = Text()
        foot.append(f"{self.sources['total_files']:,}", style=C["cyan"])
        foot.append(" documents  ", style=C["dim"])
        foot.append(_bytes(self.sources["total_bytes"]), style=C["muted"])
        foot.append("   a add · d remove", style=C["track"])
        self.query_one("#sourcefoot", Static).update(foot)

    def refresh_pipeline(self) -> None:
        flow = self.query_one(PipelineFlow)
        flow.states = self.runner.stage_states()

    # -- parameters -------------------------------------------------------- #

    def params(self) -> dict[str, Any]:
        def val(wid: str, default: str = "") -> str:
            try:
                w = self.query_one(f"#{wid}")
                return str(getattr(w, "value", default))
            except Exception:
                return default

        return {
            "base_model": val("f-base").strip(),
            "max_seq_len": val("f-seq", "4096"),
            "rope_scaling": val("f-rope", "none"),
            "quant": val("f-quant", "Q4_K_M"),
            "algorithm": val("f-algo", "auto"),
            "optimizer": val("f-optim", "auto"),
            "times": val("f-times", "2"),
            "prompt": val("f-prompt").strip(),
            "smoke_test": self.query_one("#f-smoke", Switch).value,
            "uncensored": self.query_one("#f-uncensored", Switch).value,
        }

    @on(Select.Changed, "#f-algo")
    def show_algorithm_note(self, event: Select.Changed) -> None:
        algorithm = ALGORITHMS.get(str(event.value))
        self.query_one("#f-algo-note", Static).update(algorithm.blurb if algorithm else AUTO_BLURB)

    # -- actions ----------------------------------------------------------- #

    def action_run(self, stage: str) -> None:
        if self.runner.busy:
            self.notify("A stage is already running.", severity="warning")
            return
        self._launch(stage)

    @work(exclusive=False)
    async def _launch(self, stage: str) -> None:
        try:
            await self.runner.start(stage, self.params())
        except StageError as exc:
            try:
                plain = Text.from_markup(str(exc)).plain
            except MarkupError:  # the message quotes something the user typed
                plain = str(exc)
            self.log_line(plain, "err")
            self.notify(plain, severity="error", timeout=6, markup=False)
        except Exception as exc:
            self.log_line(f"could not start {stage}: {exc}", "err")
            self.notify(f"could not start {stage}", severity="error", markup=False)

    def action_abort(self) -> None:
        if not self.runner.busy:
            return
        self._abort()

    @work(exclusive=True)
    async def _abort(self) -> None:
        await self.runner.cancel()

    def action_add_source(self) -> None:
        start = self.sources["sources"][self.cursor]["path"] if self.sources["sources"] else None
        self.push_screen(SourcePicker(start), self._picked)

    def _picked(self, path: str | None) -> None:
        if not path:
            return
        current = src.load()  # the on-screen list may still be counting
        if path in current:
            self.notify("Already selected.")
            return
        src.save([*current, path])
        self.refresh_sources()
        self.log_line(f"added {path}", "ok")

    def action_remove_source(self) -> None:
        items = self.sources["sources"]
        if not items:
            return
        gone = items[self.cursor]["path"]
        src.save([s["path"] for i, s in enumerate(items) if i != self.cursor])
        self.refresh_sources()
        self.log_line(f"removed {gone}", "warn")

    def action_clear_sources(self) -> None:
        if not self.sources["sources"]:
            return
        self.push_screen(
            Confirm("Clear every source?", "The folders themselves are untouched."),
            self._cleared,
        )

    def _cleared(self, yes: bool | None) -> None:
        if not yes:
            return
        src.save([])
        self.refresh_sources()
        self.log_line("sources cleared", "warn")

    def action_cursor(self, delta: int) -> None:
        items = self.sources["sources"]
        if not items:
            return
        self.cursor = (self.cursor + delta) % len(items)
        self.query_one(SourceList).show(items, self.cursor)

    def action_clear_log(self) -> None:
        self.query_one("#output", RichLog).clear()

    def action_toggle_follow(self) -> None:
        self.follow = not self.follow
        self.query_one("#p-output").border_subtitle = "" if self.follow else "paused"
        self.notify(f"follow {'on' if self.follow else 'off'}")

    def action_help(self) -> None:
        self.push_screen(Help())

    async def action_quit(self) -> None:
        if self.runner.busy:
            self.push_screen(
                Confirm(
                    f"{STAGE_LABELS[self.runner.current.stage]} is still running.",
                    "Quitting aborts it.",
                ),
                self._quit_confirmed,
            )
            return
        self.exit()

    def _quit_confirmed(self, yes: bool | None) -> None:
        if yes:
            self.exit()

    # -- messages ---------------------------------------------------------- #

    @on(LogLine)
    def _on_log(self, message: LogLine) -> None:
        self.log_line(message.line, message.level)

    @on(Progressed)
    def _on_progress(self, message: Progressed) -> None:
        job = message.job
        self.query_one(OperationPanel).show_running(
            job.stage, job.percent, job.detail, job.elapsed, job.remaining
        )

    @on(StateChanged)
    def _on_state(self, message: StateChanged) -> None:
        job = message.job
        self.refresh_pipeline()
        self.tick()          # repaint now rather than up to a second later
        if job.status == "running":
            self.query_one("#p-operation").border_subtitle = escape(job.summary[:40])
            return

        self.query_one("#p-operation").border_subtitle = ""
        self.query_one(OperationPanel).show_idle(
            "nothing running — press 1 to ingest, ? for keys"
        )
        if job.status == "ok":
            self.notify(f"{STAGE_LABELS[job.stage]} complete → {STAGE_OUTPUT[job.stage]}")
        elif job.status == "cancelled":
            self.notify(f"{STAGE_LABELS[job.stage]} aborted", severity="warning")
        else:
            self.notify(f"{STAGE_LABELS[job.stage]} failed", severity="error", timeout=8)


def _bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def main() -> int:
    PersmodelApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
