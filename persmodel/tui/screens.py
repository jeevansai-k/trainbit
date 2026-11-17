"""Modal screens: source picker, confirmation, help."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Iterable

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DirectoryTree, Label, Static

from persmodel import sources as src


class FilteredTree(DirectoryTree):
    """A DirectoryTree that hides noise and shows only ingestible files.

    Without this, pointing at a home directory buries the useful folders under
    caches, VCS metadata and dependency trees.
    """

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        out = []
        for p in paths:
            name = p.name
            if name.startswith(".") or name in src.SKIP_NAMES:
                continue
            try:
                if p.is_dir():
                    out.append(p)
                elif p.suffix.lower() in src.SUPPORTED:
                    out.append(p)
            except OSError:
                continue
        return sorted(out, key=lambda p: (not p.is_dir(), p.name.lower()))


class SourcePicker(ModalScreen[str | None]):
    """Pick a folder to read documents from. Returns an absolute path."""

    BINDINGS = [
        Binding("escape", "dismiss_none", "cancel", show=True),
        Binding("enter", "use", "use folder", show=True),
        Binding("h", "go_home", "home", show=False),
    ]

    def __init__(self, start: str | None = None) -> None:
        super().__init__()
        self._start = Path(start).expanduser() if start else Path.home()
        if not self._start.is_dir():
            self._start = Path.home()
        self._selected: Path = self._start

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label("Choose a source location", id="picker-title")
            yield Label(
                "Folders are read in place — nothing is copied.",
                id="picker-hint",
            )
            with Horizontal(id="picker-shortcuts"):
                for label, path in _shortcuts():
                    yield Button(label, id=f"sc-{label.lower()}", classes="shortcut")
            yield FilteredTree(str(self._start), id="picker-tree")
            yield Static("", id="picker-path")
            with Horizontal(id="picker-actions"):
                yield Button("Cancel", id="picker-cancel", classes="ghost")
                yield Button("Use this folder", id="picker-use", variant="primary")

    def on_mount(self) -> None:
        self._shortcut_paths = dict(_shortcuts())
        self.query_one(FilteredTree).focus()
        self._show(self._start)

    def _show(self, path: Path) -> None:
        self._selected = path
        # Text, not a string: a folder may be called "[2023] Photos".
        self.query_one("#picker-path", Static).update(Text(f"{path}   ·   counting…"))
        self.run_worker(lambda: self._count(path), thread=True, exclusive=True, exit_on_error=False)

    def _count(self, path: Path) -> None:
        """Runs off the UI: counting a whole drive can take minutes."""
        count = "—"
        try:
            stat = src.scan(path)
            count = f"{stat.files:,} document{'' if stat.files == 1 else 's'}"
        except Exception:
            pass
        with contextlib.suppress(RuntimeError):  # the picker closed meanwhile
            self.app.call_from_thread(self._counted, path, count)

    def _counted(self, path: Path, count: str) -> None:
        if path == self._selected and self.is_mounted:
            self.query_one("#picker-path", Static).update(Text(f"{path}   ·   {count}"))

    @on(DirectoryTree.DirectorySelected)
    def _dir_selected(self, event: DirectoryTree.DirectorySelected) -> None:
        self._show(event.path)

    @on(DirectoryTree.FileSelected)
    def _file_selected(self, event: DirectoryTree.FileSelected) -> None:
        # Selecting a file means "this folder", which is what the user wants.
        self._show(event.path.parent)

    @on(Button.Pressed, ".shortcut")
    def _shortcut(self, event: Button.Pressed) -> None:
        label = str(event.button.label)
        target = self._shortcut_paths.get(label)
        if target:
            tree = self.query_one(FilteredTree)
            tree.path = target
            self._show(Path(target))

    @on(Button.Pressed, "#picker-use")
    def _use(self) -> None:
        self.action_use()

    @on(Button.Pressed, "#picker-cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_use(self) -> None:
        self.dismiss(str(self._selected))

    def action_dismiss_none(self) -> None:
        self.dismiss(None)

    def action_go_home(self) -> None:
        tree = self.query_one(FilteredTree)
        tree.path = str(Path.home())
        self._show(Path.home())


def _shortcuts() -> list[tuple[str, str]]:
    return [(s["label"].title(), s["path"]) for s in src.shortcuts()][:6]


class Confirm(ModalScreen[bool]):
    """Yes/no gate for destructive actions."""

    BINDINGS = [
        Binding("escape", "no", "no", show=False),
        Binding("y", "yes", "yes", show=False),
        Binding("n", "no", "no", show=False),
    ]

    def __init__(self, question: str, detail: str = "") -> None:
        super().__init__()
        self.question = question
        self.detail = detail

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm"):
            yield Label(self.question, id="confirm-q")
            if self.detail:
                yield Label(self.detail, id="confirm-d")
            with Horizontal(id="confirm-actions"):
                yield Button("No  (n)", id="confirm-no", classes="ghost")
                yield Button("Yes  (y)", id="confirm-yes", variant="error")

    @on(Button.Pressed, "#confirm-yes")
    def _yes(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#confirm-no")
    def _no(self) -> None:
        self.dismiss(False)

    def action_yes(self) -> None:
        self.dismiss(True)

    def action_no(self) -> None:
        self.dismiss(False)


HELP_TEXT = """\
[b]Running stages[/b]
  1        ingest documents into a corpus
  2        fine-tune a base model on it
  3        merge + quantise to GGUF
  4        generate images
  x        abort the running stage

[b]Sources[/b]
  a        add a source folder
  d        remove the highlighted source
  D        clear every source
  up/down  move the source cursor

[b]View[/b]
  c        clear the output pane
  f        toggle follow-tail
  ?        this help
  q        quit

[b]How it works[/b]
  Each stage runs as a real background process — the command
  is printed before it starts, and the progress you see comes
  from that process, not from an animation.

  Source folders are read where they are. Nothing is copied.
"""


class Help(ModalScreen[None]):
    BINDINGS = [
        Binding("escape,q,question_mark", "dismiss_help", "close", show=True),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="help"):
            yield Label("persmodel — keys", id="help-title")
            with VerticalScroll():
                yield Static(HELP_TEXT, id="help-body")
            yield Label("esc to close", id="help-foot")

    def action_dismiss_help(self) -> None:
        self.dismiss(None)
