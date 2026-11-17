"""Custom renderables for the persmodel console.

Everything here is a plain ``Static`` fed a rich renderable, so the widgets
compose predictably and can be snapshot-tested without a terminal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text
from textual.reactive import reactive
from textual.widgets import Static

from persmodel.runner import STAGE_LABELS, STAGE_ORDER

# Block glyphs used for bars and sparklines. All are in the standard
# Box Drawing / Block Elements ranges, so any modern terminal font has them.
BLOCKS = " ▏▎▍▌▋▊▉█"
SPARK = "▁▂▃▄▅▆▇█"

#: Rich renders these Text styles itself and cannot resolve Textual CSS
#: variable names, so the palette is spelled out here. Values match
#: design-system/persmodel-console/MASTER.md; every text pair was contrast
#: checked against the #08090D base (lowest 4.96:1).
C = {
    "text":   "#E8EAF0",
    "muted":  "#9BA3B4",
    "dim":    "#7E8698",
    "track":  "#3E4659",   # >=1.9:1 on the surface - a bar you can see
    "accent": "#7C6BF5",
    "accenthi": "#A99BFF",
    "cyan":   "#22D3EE",
    "ok":     "#34D399",
    "run":    "#F5B544",
    "warn":   "#F5B544",
    "err":    "#F4685F",
}

STATE_GLYPH = {
    "idle":    ("○", "dim"),
    "ready":   ("●", "ok"),
    "running": ("◐", "run"),
    "error":   ("✕", "err"),
}
STATE_WORD = {
    "idle": "waiting", "ready": "done", "running": "running", "error": "failed",
}


def bar(fraction: float, width: int, *, style: str = "accent", track: str = "track") -> Text:
    """A sub-cell-accurate horizontal bar.

    Uses the eighth-block glyphs so a 40-cell bar has 320 distinct positions
    instead of 40 - the difference between a bar that glides and one that jumps.
    """
    fraction = max(0.0, min(1.0, fraction))
    total_eighths = int(round(fraction * width * 8))
    full, remainder = divmod(total_eighths, 8)
    text = Text()
    if full:
        text.append("█" * full, style=C.get(style, style))
    if remainder and full < width:
        text.append(BLOCKS[remainder], style=C.get(style, style))
        full += 1
    if full < width:
        text.append("░" * (width - full), style=C.get(track, track))
    return text


def sparkline(values: Sequence[float], *, style: str = "cyan") -> Text:
    """Compact history plot; flat when there is nothing to show."""
    if not values:
        return Text("─" * 8, style=C["track"])
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    out = Text()
    for v in values:
        idx = int(((v - lo) / span) * (len(SPARK) - 1))
        out.append(SPARK[max(0, min(len(SPARK) - 1, idx))], style=C.get(style, style))
    return out


# --------------------------------------------------------------------------- #
# Pipeline flow
# --------------------------------------------------------------------------- #


class PipelineFlow(Static):
    """The four stages as a connected flow, with live state per node."""

    states: reactive[dict[str, str]] = reactive(dict, layout=False)
    active_pct: reactive[float] = reactive(0.0)

    def __init__(self, **kwargs) -> None:
        super().__init__("", **kwargs)
        self.states = {s: "idle" for s in STAGE_ORDER}

    def watch_states(self) -> None:
        self.update(self.render_flow())

    def watch_active_pct(self) -> None:
        self.update(self.render_flow())

    def on_resize(self) -> None:
        # Width-derived layout is only correct once the width is known.
        self.update(self.render_flow())

    def render_flow(self) -> RenderableType:
        """Nodes, names and states as one grid.

        Building three independent Text rows and hoping the padding lines up
        does not survive differing label lengths - a grid guarantees that each
        stage's glyph, name and state sit in the same column.
        """
        # Adapt to the pane: at 80 columns fixed 15-cell nodes overrun their
        # slots and the labels run together, so the width is derived and the
        # connectors are dropped when they no longer fit.
        available = max(24, (self.size.width or 60))
        n = len(STAGE_ORDER)
        show_conn = available >= 68
        CONN_W = 5 if show_conn else 0
        NODE_W = max(8, (available - CONN_W * (n - 1)) // n)

        grid = Table.grid(padding=0)
        for i in range(n):
            grid.add_column(width=NODE_W, no_wrap=True)
            if show_conn and i < n - 1:
                grid.add_column(width=CONN_W, no_wrap=True)

        nodes: list[Text] = []
        names: list[Text] = []
        states: list[Text] = []

        for i, stage in enumerate(STAGE_ORDER):
            state = (self.states or {}).get(stage, "idle")
            glyph, tone = STATE_GLYPH.get(state, STATE_GLYPH["idle"])
            colour = C.get(tone, tone)

            node = Text()
            node.append(f" {i + 1} ", style=f"{colour} reverse bold" if state == "running"
                        else f"{colour} bold")
            node.append(f" {glyph}", style=colour)
            nodes.append(node)

            label = STAGE_LABELS[stage]
            if len(label) > NODE_W - 1:
                label = label[: max(1, NODE_W - 2)] + "…"
            names.append(Text(
                label, style=C["text"] if state != "idle" else C["dim"],
            ))
            states.append(Text(STATE_WORD.get(state, state)[: NODE_W - 1], style=colour))

            if show_conn and i < n - 1:
                upstream_done = state == "ready"
                nodes.append(Text(" ──▶ ", style=C["ok"] if upstream_done else C["track"]))
                names.append(Text(""))
                states.append(Text(""))

        grid.add_row(*nodes)
        grid.add_row(*names)
        grid.add_row(*states)
        return grid


# --------------------------------------------------------------------------- #
# Gauges and stats
# --------------------------------------------------------------------------- #


@dataclass
class Stat:
    label: str
    value: str
    tone: str = "text"


class StatBlock(Static):
    """A compact two-column key/value list."""

    def show(self, stats: Iterable[Stat]) -> None:
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(justify="left", ratio=1, no_wrap=True)
        table.add_column(justify="right", no_wrap=True)
        for s in stats:
            table.add_row(Text(s.label, style=C["dim"]), Text(s.value, style=C.get(s.tone, s.tone)))
        self.update(table)


class Gauge(Static):
    """Labelled bar with a value readout, e.g. VRAM usage."""

    _last: tuple | None = None

    def on_resize(self) -> None:
        if self._last:
            self.show(*self._last[:3], hot=self._last[3])

    def show(self, label: str, fraction: float, readout: str, *, hot: float = 0.85) -> None:
        self._last = (label, fraction, readout, hot)
        width = max(8, (self.size.width or 24) - len(label) - len(readout) - 3)
        style = "err" if fraction >= hot else "accent"
        line = Text()
        line.append(f"{label} ", style=C["dim"])
        line.append_text(bar(fraction, width, style=style))
        line.append(f" {readout}", style=C["text"])
        self.update(line)


class Sparkline(Static):
    """History strip with a caption."""

    _last: tuple | None = None

    def on_resize(self) -> None:
        if self._last:
            self.show(*self._last)

    def show(self, label: str, values: Sequence[float], readout: str) -> None:
        self._last = (label, list(values), readout)
        line = Text()
        line.append(f"{label} ", style=C["dim"])
        line.append_text(sparkline(values))
        line.append(f" {readout}", style=C["text"])
        self.update(line)


# --------------------------------------------------------------------------- #
# Source list
# --------------------------------------------------------------------------- #


class SourceList(Static):
    """Selected source paths - references, never copies."""

    def show(self, sources: Sequence[dict], selected: int = 0) -> None:
        if not sources:
            self.update(
                Text("no locations selected\npress a to add one", style=C["dim"], justify="center")
            )
            return

        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(width=1, no_wrap=True)          # cursor
        table.add_column(ratio=1, overflow="ellipsis")   # name + path
        table.add_column(justify="right", no_wrap=True)  # count

        for i, s in enumerate(sources):
            cursor = Text("▸" if i == selected else " ", style=C["accent"])
            name = Text(s.get("name") or s["path"], style=C["text"] if not s.get("missing") else C["err"])
            path = Text(_shorten(s["path"], 34), style=C["dim"])
            count = (
                Text("missing", style=C["err"])
                if s.get("missing")
                else Text(f"{s['files']:,}", style=C["cyan"])
            )
            table.add_row(cursor, Group(name, path), count)
        self.update(table)


def _shorten(path: str, width: int) -> str:
    """Middle-ellipsise a path so both ends stay readable."""
    if len(path) <= width:
        return path
    keep = (width - 1) // 2
    return f"{path[:keep]}…{path[-(width - keep - 1):]}"


# --------------------------------------------------------------------------- #
# Operation panel
# --------------------------------------------------------------------------- #


class OperationPanel(Static):
    """Progress for the running stage; an invitation when nothing runs."""

    _last: tuple | None = None

    def on_resize(self) -> None:
        if self._last:
            self.show_running(*self._last)

    def show_idle(self, hint: str) -> None:
        self._last = None
        self.update(Text(hint, style=C["dim"]))

    def show_running(
        self,
        stage: str,
        percent: float,
        detail: str,
        elapsed: float,
        remaining: float | None,
    ) -> None:
        self._last = (stage, percent, detail, elapsed, remaining)
        width = max(12, (self.size.width or 60) - 12)
        pct = max(0.0, min(100.0, percent))

        head = Text()
        head.append(f"{STAGE_LABELS.get(stage, stage)}  ", style=f"{C['run']} bold")
        head.append(detail[:70] if detail else "starting…", style=C["dim"])

        gauge = Text()
        gauge.append_text(bar(pct / 100, width, style=C["accent"]))
        gauge.append(f" {pct:5.1f}%", style=f"{C['text']} bold")

        meta = Text()
        meta.append("elapsed ", style=C["dim"])
        meta.append(_clock(elapsed), style=C["text"])
        meta.append("   remaining ", style=C["dim"])
        meta.append(_clock(remaining) if remaining is not None else "—", style=C["text"])
        self.update(Group(head, gauge, meta))


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{seconds // 60}:{seconds % 60:02d}"
    return f"{seconds // 3600}:{(seconds // 60) % 60:02d}:{seconds % 60:02d}"
