"""``python -m persmodel`` launches the terminal console.

This module deliberately imports nothing heavy at the top. If the console's
dependencies are missing, the operator gets a short explanation of what to run
instead of a traceback from inside a third-party package.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _venv_python() -> Path | None:
    """The project's virtualenv interpreter, if one exists and is not in use."""
    candidate = PROJECT_ROOT / ".venv" / "bin" / "python"
    if os.name == "nt":
        candidate = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if not candidate.exists():
        return None
    # Do NOT compare resolved paths: .venv/bin/python is usually a symlink to
    # the system interpreter, so resolving makes them look identical. Whether
    # we are *inside* the venv is what sys.prefix answers.
    venv_root = str((PROJECT_ROOT / ".venv").resolve())
    if str(Path(sys.prefix).resolve()) == venv_root:
        return None                # already running inside it
    return candidate


def _missing_dependency(exc: ImportError) -> int:
    name = getattr(exc, "name", None) or "a required package"
    lines = [
        "",
        f"  The persmodel console needs '{name}', which is not installed in this",
        "  interpreter.",
        "",
        f"    interpreter : {sys.executable}",
        f"    project     : {PROJECT_ROOT}",
        "",
    ]

    venv = _venv_python()
    if venv is not None:
        lines += [
            "  This project has a virtualenv that is not currently active. Either",
            "  activate it:",
            "",
            "    source .venv/bin/activate && python -m persmodel",
            "",
            "  or run it directly, without activating:",
            "",
            f"    {venv} -m persmodel",
            "",
        ]
    else:
        lines += [
            "  Install the console:",
            "",
            "    ./scripts/bootstrap.sh --tui",
            "",
            "  or, if you manage your own environment:",
            "",
            "    pip install textual",
            "",
        ]
    print("\n".join(lines), file=sys.stderr)
    return 1


def _check() -> int:
    """Report everything that decides whether the console can run."""
    ok = True
    print()
    print("  persmodel · environment check")
    print("  " + "─" * 58)

    def row(label: str, value: str, good: bool | None = None) -> None:
        mark = " " if good is None else ("✔" if good else "✘")
        print(f"   {mark} {label:<18} {value}")

    row("interpreter", sys.executable)
    row("project", str(PROJECT_ROOT))

    venv_root = PROJECT_ROOT / ".venv"
    inside = str(Path(sys.prefix).resolve()) == str(venv_root.resolve())
    if venv_root.exists():
        row("virtualenv", "active" if inside else f"present but NOT active ({venv_root})", inside)
        ok &= inside or True          # not fatal if deps are elsewhere
    else:
        row("virtualenv", "none — using the system interpreter")

    for mod in ("textual", "rich", "yaml"):
        try:
            m = __import__(mod)
            version = getattr(m, "__version__", "installed")
            row(mod, str(version), True)
        except ImportError:
            row(mod, "MISSING", False)
            ok = False

    tty = sys.stdout.isatty()
    row("stdout is a tty", str(tty), tty)
    if not tty:
        ok = False

    term = os.environ.get("TERM", "(unset)")
    colorterm = os.environ.get("COLORTERM", "(unset)")
    truecolor = colorterm in {"truecolor", "24bit"} or "256" in term
    row("TERM", term, "dumb" not in term)
    row("COLORTERM", colorterm, truecolor)
    if not truecolor:
        print("       └ without 256-colour or truecolor support the panel")
        print("         borders may render very dark. Try a different terminal.")

    try:
        size = os.get_terminal_size()
        big = size.columns >= 80 and size.lines >= 24
        row("terminal size", f"{size.columns}x{size.lines}", big)
        if not big:
            print("       └ the console needs at least 80x24.")
            ok = False
    except OSError:
        row("terminal size", "unknown (not a terminal)", False)

    from persmodel.common import gpu_telemetry, vram_profile

    cards = gpu_telemetry()
    for card in cards:
        row(f"gpu {card.index}", f"{card.name}, {card.total_gb:.0f} GB", True)
    if not cards:
        row("gpu", "none usable (is the NVIDIA driver loaded? a reboot may be needed)")
    row("hardware tier", vram_profile(max(cards, key=lambda c: c.total_gb)) if cards else "cpu")

    print("  " + "─" * 58)
    print(f"   {'ready to run: python -m persmodel' if ok else 'see the ✘ rows above'}")
    print()
    return 0 if ok else 1


def main() -> int:
    if "--check" in sys.argv[1:] or "--doctor" in sys.argv[1:]:
        return _check()
    try:
        from persmodel.tui.app import main as run_console
    except ImportError as exc:
        # Only handle a genuinely missing dependency; a real bug inside the
        # console should still surface as a traceback.
        missing = (getattr(exc, "name", "") or "").split(".")[0]
        if missing in {"textual", "rich", "yaml"} or "textual" in str(exc):
            return _missing_dependency(exc)
        raise
    return run_console()


if __name__ == "__main__":
    raise SystemExit(main())
