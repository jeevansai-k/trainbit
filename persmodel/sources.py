"""Source selection by path reference - never by copying.

Copying a 30 GB personal archive into the project before reading it doubles
disk use and stalls the interface for no benefit. Instead the operator picks
directories, we store only their absolute paths, and stage 1 is launched with
``--input <path> <path> ...`` so :mod:`persmodel.ingest` reads the originals
where they already live.

The selection survives restarts in ``data/sources.json``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORE = PROJECT_ROOT / "data" / "sources.json"

#: Extensions persmodel.ingest can actually parse.
SUPPORTED = {
    ".pdf", ".docx", ".epub", ".txt", ".md", ".markdown",
    ".rst", ".html", ".htm", ".text", ".log",
}

#: Never list these, even when hidden files are requested.
SKIP_DIRS = {
    "/proc", "/sys", "/dev", "/run", "/boot", "/lost+found",
}
#: Kept in step with persmodel.ingest.DEFAULT_EXCLUDES so the document count
#: shown in the UI matches what the ingest stage will actually read.
SKIP_NAMES = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules",
    ".venv", "venv", "env", "site-packages", "dist-packages",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".cache", ".local", ".idea", ".vscode", "build", "dist", ".next",
    ".Trash", "$RECYCLE.BIN", "System Volume Information",
}

MAX_ENTRIES = 500
MAX_SCAN_FILES = 200_000


class SourceError(ValueError):
    """A path the operator asked for cannot be used."""


# --------------------------------------------------------------------------- #
# Browsing
# --------------------------------------------------------------------------- #


def _safe(path: Path, root: Path | None) -> Path:
    resolved = Path(path).expanduser()
    try:
        resolved = resolved.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise SourceError(f"cannot resolve path: {exc}") from exc
    if root is not None and not resolved.is_relative_to(root):
        raise SourceError(f"path is outside the permitted root ({root})")
    for blocked in SKIP_DIRS:
        if str(resolved) == blocked or str(resolved).startswith(blocked + os.sep):
            raise SourceError(f"{blocked} is not browsable")
    return resolved


def browse(path: str | None, *, root: Path | None = None, show_hidden: bool = False) -> dict[str, Any]:
    """List one directory: its subdirectories and its ingestible files."""
    target = _safe(Path(path) if path else (root or Path.home()), root)
    if target.is_file():
        target = target.parent
    if not target.is_dir():
        raise SourceError(f"not a directory: {target}")

    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    other = 0
    try:
        with os.scandir(target) as it:
            for entry in it:
                name = entry.name
                if name in SKIP_NAMES:
                    continue
                if not show_hidden and name.startswith("."):
                    continue
                if len(dirs) + len(files) >= MAX_ENTRIES:
                    break
                try:
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append({"name": name, "path": str(Path(entry.path))})
                    elif entry.is_file(follow_symlinks=False):
                        if Path(name).suffix.lower() in SUPPORTED:
                            files.append({
                                "name": name,
                                "path": str(Path(entry.path)),
                                "size": entry.stat().st_size,
                            })
                        else:
                            other += 1
                except OSError:
                    continue
    except PermissionError as exc:
        raise SourceError(f"permission denied: {target}") from exc
    except OSError as exc:
        raise SourceError(f"cannot read {target}: {exc}") from exc

    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())

    parents = []
    for ancestor in [target, *target.parents]:
        parents.append({"name": ancestor.name or str(ancestor), "path": str(ancestor)})
        if root is not None and ancestor == root:
            break
        if len(parents) > 12:
            break

    return {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "breadcrumb": list(reversed(parents)),
        "dirs": dirs,
        "files": files,
        "skipped_files": other,
        "truncated": len(dirs) + len(files) >= MAX_ENTRIES,
    }


def shortcuts(root: Path | None = None) -> list[dict[str, str]]:
    """Handy starting points, filtered to those that actually exist."""
    home = Path.home()
    candidates = [
        ("HOME", home),
        ("DOCUMENTS", home / "Documents"),
        ("DOWNLOADS", home / "Downloads"),
        ("DESKTOP", home / "Desktop"),
        ("PROJECT", PROJECT_ROOT),
    ]
    for mount in ("/mnt", "/media"):
        p = Path(mount)
        if p.is_dir():
            candidates.append((mount.upper().lstrip("/"), p))
    out = []
    for label, path in candidates:
        if not path.is_dir():
            continue
        if root is not None and not path.resolve().is_relative_to(root):
            continue
        out.append({"label": label, "path": str(path)})
    return out


# --------------------------------------------------------------------------- #
# The selected set
# --------------------------------------------------------------------------- #


@dataclass
class SourceStat:
    path: str
    kind: str          # "dir" | "file"
    files: int
    bytes: int
    missing: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "kind": self.kind, "files": self.files,
            "bytes": self.bytes, "missing": self.missing,
            "name": Path(self.path).name or self.path,
        }


def scan(path: Path) -> SourceStat:
    """Count ingestible files under a path without reading any of them."""
    if not path.exists():
        return SourceStat(str(path), "dir", 0, 0, missing=True)
    if path.is_file():
        ok = path.suffix.lower() in SUPPORTED
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return SourceStat(str(path), "file", 1 if ok else 0, size if ok else 0)

    files = total = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_NAMES and not d.startswith(".")]
        for name in filenames:
            if Path(name).suffix.lower() not in SUPPORTED:
                continue
            files += 1
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
            if files >= MAX_SCAN_FILES:
                return SourceStat(str(path), "dir", files, total)
    return SourceStat(str(path), "dir", files, total)


def load() -> list[str]:
    """The currently selected source paths."""
    if not STORE.exists():
        return []
    try:
        data = json.loads(STORE.read_text(encoding="utf-8"))
        paths = data.get("paths", [])
        return [str(p) for p in paths if isinstance(p, str)]
    except (json.JSONDecodeError, OSError):
        return []


def save(paths: Iterable[str]) -> list[str]:
    """Normalise, de-duplicate and persist the selection."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        resolved = Path(raw).expanduser().resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(key)
    # Drop paths already covered by a selected ancestor directory.
    pruned = [
        p for p in cleaned
        if not any(p != q and Path(p).is_relative_to(Path(q)) for q in cleaned)
    ]
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps({"paths": pruned}, indent=2), encoding="utf-8")
    return pruned


def summary() -> dict[str, Any]:
    """Selected paths plus their file counts, for the UI."""
    paths = load()
    stats = [scan(Path(p)) for p in paths]
    return {
        "paths": paths,
        "sources": [s.as_dict() for s in stats],
        "total_files": sum(s.files for s in stats),
        "total_bytes": sum(s.bytes for s in stats),
        "missing": [s.path for s in stats if s.missing],
    }
