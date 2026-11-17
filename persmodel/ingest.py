"""Stage 1 - Data ingestion: unstructured documents -> clean chunked JSONL.

Parses PDF / DOCX / EPUB / TXT / MD / HTML, normalises the text, strips
repeated page furniture, chunks on paragraph boundaries with a token-exact
budget, de-duplicates, optionally redacts PII, and writes a ``.jsonl`` corpus
suitable for causal-LM fine-tuning (``{"text": ...}``), chat-style SFT
(``{"messages": [...]}``) or RAG ingestion.

Example
-------
    python -m persmodel.ingest \
        --input data/raw \
        --out data/processed/corpus.jsonl \
        --tokenizer meta-llama/Llama-3.2-3B \
        --chunk-tokens 1024 --overlap 128 \
        --format both --val-split 0.02 --resume

Design notes
------------
* Parsing runs in a process pool (GIL-bound C parsers benefit); the parent
  process owns all writing, so the output file is never interleaved.
* Every file is independent: one corrupt PDF logs a warning and is skipped,
  it never aborts a multi-thousand-file run.
* ``--resume`` consults a manifest sidecar and appends only new/changed files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

from persmodel.common import (
    LOG,
    PipelineError,
    apply_config_defaults,
    banner,
    console,
    count_lines,
    ensure_dir,
    explicit_cli_dests,
    file_fingerprint,
    has_module,
    load_config,
    main_guard,
    make_progress,
    read_jsonl,
    hf_local_only,
    is_refusal,
    require,
    setup_logging,
    sha1_text,
    write_jsonl,
)
from rich.table import Table

SUPPORTED_EXT = {
    ".pdf", ".docx", ".epub", ".txt", ".md", ".markdown",
    ".rst", ".html", ".htm", ".text", ".log",
}

#: Directory names skipped during discovery. Pointing --input at a project
#: directory would otherwise sweep thousands of dependency READMEs into a
#: personal corpus, which is both slow and actively harmful to training.
DEFAULT_EXCLUDES = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules",
    ".venv", "venv", "env", "site-packages", "dist-packages",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".cache", ".idea", ".vscode", "build", "dist", ".next",
    "$RECYCLE.BIN", "System Volume Information",
}

# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class Page:
    """One logical page/section of a source document."""
    number: int
    text: str


@dataclass
class ParsedDoc:
    path: str
    rel_path: str
    title: str
    ext: str
    pages: list[Page] = field(default_factory=list)
    error: str | None = None
    fingerprint: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None and any(p.text.strip() for p in self.pages)


# --------------------------------------------------------------------------- #
# Format-specific parsers.  Each returns a list[Page]; each raises on failure.
# --------------------------------------------------------------------------- #


def _parse_pdf(path: Path) -> list[Page]:
    """PyMuPDF first (fast, better layout), pypdf as a pure-python fallback."""
    if has_module("fitz"):
        fitz = require("fitz", why="PDF parsing")
        pages: list[Page] = []
        with fitz.open(str(path)) as doc:
            for i, page in enumerate(doc, 1):
                # "text" keeps reading order; sort=True fixes multi-column PDFs.
                pages.append(Page(i, page.get_text("text", sort=True) or ""))
        if any(p.text.strip() for p in pages):
            return pages
        LOG.warning("%s: no extractable text via PyMuPDF (scanned?); trying pypdf", path.name)

    pypdf = require("pypdf", why="PDF parsing")
    reader = pypdf.PdfReader(str(path))
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")  # many PDFs are "encrypted" with an empty owner pw
        except Exception as exc:
            raise PipelineError(f"encrypted PDF, cannot decrypt: {exc}") from exc
    return [Page(i, (pg.extract_text() or "")) for i, pg in enumerate(reader.pages, 1)]


def _parse_docx(path: Path) -> list[Page]:
    """Paragraphs + tables, in document order where python-docx exposes it."""
    docx = require("docx", why="DOCX parsing")
    document = docx.Document(str(path))
    parts: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        # Preserve heading structure as markdown so chunk titles stay meaningful.
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            parts.append(f"{'#' * min(int(level), 6)} {text}")
        else:
            parts.append(text)
    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append("\n".join(rows))
    return [Page(1, "\n\n".join(parts))]


def _parse_epub(path: Path) -> list[Page]:
    """One Page per EPUB document item, tags stripped via BeautifulSoup."""
    ebooklib = require("ebooklib", why="EPUB parsing")
    from ebooklib import epub  # noqa: PLC0415 - guarded by require() above

    bs4 = require("bs4", why="EPUB parsing")
    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    pages: list[Page] = []
    for idx, item in enumerate(book.get_items_of_type(ebooklib.ITEM_DOCUMENT), 1):
        try:
            raw = item.get_content().decode("utf-8", "replace")
        except Exception:
            continue
        soup = bs4.BeautifulSoup(raw, "lxml" if has_module("lxml") else "html.parser")
        for tag in soup(["script", "style", "nav"]):
            tag.decompose()
        text = soup.get_text("\n")
        if text.strip():
            pages.append(Page(idx, text))
    return pages


def _parse_html(path: Path) -> list[Page]:
    bs4 = require("bs4", why="HTML parsing")
    raw = _read_text_bytes(path)
    soup = bs4.BeautifulSoup(raw, "lxml" if has_module("lxml") else "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return [Page(1, soup.get_text("\n"))]


def _read_text_bytes(path: Path) -> str:
    """Decode a text file, sniffing the encoding when UTF-8 fails."""
    data = path.read_bytes()
    # utf-8-sig first: plain utf-8 also accepts a BOM, and keeps it as text.
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    if has_module("chardet"):
        chardet = require("chardet", optional=True)
        if chardet is not None:
            guess = chardet.detect(data[: 1 << 18]) or {}
            enc = guess.get("encoding")
            if enc:
                try:
                    return data.decode(enc, "replace")
                except LookupError:
                    pass
    return data.decode("utf-8", "replace")


def _parse_text(path: Path) -> list[Page]:
    return [Page(1, _read_text_bytes(path))]


PARSERS = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".epub": _parse_epub,
    ".html": _parse_html,
    ".htm": _parse_html,
    ".txt": _parse_text,
    ".text": _parse_text,
    ".log": _parse_text,
    ".md": _parse_text,
    ".markdown": _parse_text,
    ".rst": _parse_text,
}


def parse_document(path: Path, root: Path) -> ParsedDoc:
    """Parse one file into pages; never raises."""
    ext = path.suffix.lower()
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = path.name
    doc = ParsedDoc(
        path=str(path), rel_path=rel, title=path.stem.replace("_", " ").strip(), ext=ext
    )
    parser = PARSERS.get(ext)
    if parser is None:
        doc.error = f"unsupported extension '{ext}'"
        return doc
    try:
        doc.fingerprint = file_fingerprint(path)
        doc.pages = parser(path)
        if not doc.pages:
            doc.error = "no pages extracted"
    except Exception as exc:  # parser-specific failures are expected at scale
        doc.error = f"{type(exc).__name__}: {exc}"
    return doc


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"(\w)[-‐‑]\s*\n\s*(\w)")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SPACES_RE = re.compile(r"[ \t ]{2,}")
_PAGE_NUM_RE = re.compile(r"^\s*(?:[-–—|]\s*)?(?:page\s*)?\d{1,4}\s*(?:/\s*\d{1,4})?\s*(?:[-–—|]\s*)?$", re.I)
_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", "­": "",
}


def detect_boilerplate(pages: Sequence[Page], *, min_pages: int = 4, ratio: float = 0.6) -> set[str]:
    """Find running headers/footers: short lines repeated across most pages."""
    if len(pages) < min_pages:
        return set()
    counts: dict[str, int] = {}
    for page in pages:
        lines = {ln.strip() for ln in page.text.splitlines() if 0 < len(ln.strip()) <= 90}
        for line in lines:
            counts[line] = counts.get(line, 0) + 1
    threshold = max(min_pages - 1, int(len(pages) * ratio))
    return {line for line, n in counts.items() if n >= threshold}


def clean_text(text: str, *, drop_lines: set[str] | None = None) -> str:
    """Normalise unicode, undo PDF line wrapping, drop furniture lines."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)  # "inter-\nnational" -> "international"

    kept: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if drop_lines and stripped in drop_lines:
            continue
        if _PAGE_NUM_RE.match(stripped):
            continue
        kept.append(stripped)
    text = "\n".join(kept)

    # A single newline inside a paragraph is a soft wrap; a blank line is a
    # real paragraph break. Re-flow the former, keep the latter.
    paragraphs = [p.strip() for p in _MULTI_NEWLINE_RE.sub("\n\n", text).split("\n\n")]
    reflowed = []
    for para in paragraphs:
        if not para:
            continue
        lines = [ln for ln in para.split("\n") if ln]
        if not lines:
            continue
        # Keep list/heading/table lines on their own rows.
        if any(re.match(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\|)", ln) for ln in lines):
            reflowed.append("\n".join(lines))
        else:
            reflowed.append(" ".join(lines))
    text = "\n\n".join(reflowed)
    return _SPACES_RE.sub(" ", text).strip()


# --------------------------------------------------------------------------- #
# PII redaction (opt-in)
# --------------------------------------------------------------------------- #


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_REDACTORS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|pk|hf|ghp|gho|ghs|ghu|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{16,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(\d{2,4}\)[\s-]?)?\d{3,5}[\s-]?\d{3,4}[\s-]?\d{0,4}(?!\d)")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Mask common PII. Returns (redacted_text, counts_by_kind).

    Phone/IP patterns are intentionally broad and will produce false positives
    on numeric tables - inspect the counts before trusting a redacted corpus.
    """
    counts: dict[str, int] = {}

    def _card_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            counts["CARD"] = counts.get("CARD", 0) + 1
            return "[CARD]"
        return match.group(0)

    text = _CARD_RE.sub(_card_sub, text)
    for label, pattern in _REDACTORS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return text, counts


# --------------------------------------------------------------------------- #
# Tokenisation + chunking
# --------------------------------------------------------------------------- #


class _CharTokenizer:
    """Fallback length model when no HF tokenizer is available (~4 chars/token)."""

    name = "char-approx"

    def count(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def split_to_budget(self, text: str, budget: int) -> list[str]:
        size = budget * 4
        return [text[i : i + size] for i in range(0, len(text), size)] or [text]


class _HFTokenizer:
    """Exact token counting with a Hugging Face fast tokenizer."""

    def __init__(self, name_or_path: str):
        transformers = require("transformers", why="token-exact chunking")
        self.name = name_or_path
        # A repo id already downloaded into models/ resolves without a network
        # call; otherwise offline mode makes this raise and the caller falls
        # back to the character approximation.
        from persmodel import fetch

        candidate = Path(name_or_path)
        if not candidate.is_dir():
            cached = fetch.local_path(name_or_path)
            if (cached / "tokenizer_config.json").exists() or (cached / "tokenizer.json").exists():
                name_or_path = str(cached)
        self.tok = transformers.AutoTokenizer.from_pretrained(
            name_or_path, use_fast=True, trust_remote_code=False, **hf_local_only()
        )

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def split_to_budget(self, text: str, budget: int) -> list[str]:
        ids = self.tok.encode(text, add_special_tokens=False)
        return [
            self.tok.decode(ids[i : i + budget], skip_special_tokens=True)
            for i in range(0, len(ids), budget)
        ] or [text]


_TOKENIZER: _HFTokenizer | _CharTokenizer | None = None


def get_tokenizer(name_or_path: str | None) -> _HFTokenizer | _CharTokenizer:
    """Process-local tokenizer singleton (workers each build their own)."""
    global _TOKENIZER
    if _TOKENIZER is None:
        if name_or_path and name_or_path.lower() not in {"none", "char", "approx"}:
            try:
                _TOKENIZER = _HFTokenizer(name_or_path)
            except Exception as exc:
                LOG.warning(
                    "Tokenizer '%s' unavailable (%s); falling back to char approximation.",
                    name_or_path, exc,
                )
                _TOKENIZER = _CharTokenizer()
        else:
            _TOKENIZER = _CharTokenizer()
    return _TOKENIZER


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")


def chunk_paragraphs(
    blocks: Sequence[tuple[str, int]],
    tokenizer,
    *,
    chunk_tokens: int,
    overlap_tokens: int,
    min_tokens: int,
) -> list[tuple[str, int, int, int]]:
    """Greedily pack ``(text, page)`` blocks into overlapping chunks.

    Returns ``(text, n_tokens, first_page, last_page)`` tuples. Oversized
    paragraphs are split on sentence boundaries, then hard-split on tokens.
    """
    units: list[tuple[str, int, int]] = []  # (text, tokens, page)
    for text, page in blocks:
        n = tokenizer.count(text)
        if n <= chunk_tokens:
            units.append((text, n, page))
            continue
        # Too big for one chunk: sentence-split, then token-split the remainder.
        buf, buf_tokens = [], 0
        for sentence in _SENTENCE_RE.split(text):
            s_tokens = tokenizer.count(sentence)
            if s_tokens > chunk_tokens:
                if buf:
                    units.append((" ".join(buf), buf_tokens, page))
                    buf, buf_tokens = [], 0
                for piece in tokenizer.split_to_budget(sentence, chunk_tokens):
                    units.append((piece, tokenizer.count(piece), page))
                continue
            if buf_tokens + s_tokens > chunk_tokens:
                units.append((" ".join(buf), buf_tokens, page))
                buf, buf_tokens = [], 0
            buf.append(sentence)
            buf_tokens += s_tokens
        if buf:
            units.append((" ".join(buf), buf_tokens, page))

    chunks: list[tuple[str, int, int, int]] = []
    cur: list[tuple[str, int, int]] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur, cur_tokens
        if not cur:
            return
        text = "\n\n".join(u[0] for u in cur).strip()
        if text and cur_tokens >= min_tokens:
            chunks.append((text, cur_tokens, cur[0][2], cur[-1][2]))
        # Carry the tail forward as overlap context for the next chunk.
        if overlap_tokens > 0 and text:
            tail: list[tuple[str, int, int]] = []
            acc = 0
            for unit in reversed(cur):
                if acc + unit[1] > overlap_tokens:
                    break
                tail.insert(0, unit)
                acc += unit[1]
            cur, cur_tokens = tail, acc
        else:
            cur, cur_tokens = [], 0

    for unit in units:
        if cur_tokens + unit[1] > chunk_tokens and cur:
            flush()
            # The overlap carried forward must still leave room for this unit.
            while cur and cur_tokens + unit[1] > chunk_tokens:
                cur_tokens -= cur.pop(0)[1]
        cur.append(unit)
        cur_tokens += unit[1]
    # Final flush must not re-seed overlap, or we would loop forever.
    if cur:
        text = "\n\n".join(u[0] for u in cur).strip()
        if text and cur_tokens >= min_tokens:
            chunks.append((text, cur_tokens, cur[0][2], cur[-1][2]))
    return chunks


# --------------------------------------------------------------------------- #
# Worker: parse -> clean -> chunk -> records
# --------------------------------------------------------------------------- #

_WORKER_OPTS: dict = {}


def _iter_results(futures: dict):
    """Yield ``(path, result)`` pairs, converting worker crashes into errors.

    A worker killed by the OOM reaper raises ``BrokenProcessPool`` on
    ``.result()``; that must degrade to "this file failed", not kill the run.
    """
    for fut in as_completed(futures):
        path_str = futures[fut]
        try:
            yield path_str, fut.result()
        except Exception as exc:
            yield path_str, {
                "path": path_str, "records": [], "chars": 0, "tokens": 0,
                "redactions": {}, "fingerprint": "",
                "error": f"worker failed: {type(exc).__name__}: {exc}",
            }


def document_id(path: str) -> str:
    """Stable id of a source file; every chunk of it carries this."""
    return sha1_text(path)[:16]


def _worker_init(opts: dict) -> None:
    global _WORKER_OPTS
    _WORKER_OPTS = opts
    get_tokenizer(opts.get("tokenizer"))
    # Workers must not fight over CPU with each other via BLAS threads.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def process_file(path_str: str) -> dict:
    """Full per-file pipeline. Returns a result dict (never raises)."""
    opts = _WORKER_OPTS
    root = Path(opts["root"])
    path = Path(path_str)
    result: dict = {
        "path": path_str, "records": [], "error": None,
        "chars": 0, "tokens": 0, "redactions": {}, "fingerprint": "",
        "refusals": 0,
    }
    doc = parse_document(path, root)
    result["fingerprint"] = doc.fingerprint
    if not doc.ok:
        result["error"] = doc.error or "empty document"
        return result

    drop = detect_boilerplate(doc.pages) if opts.get("strip_boilerplate", True) else set()
    blocks: list[tuple[str, int]] = []
    for page in doc.pages:
        cleaned = clean_text(page.text, drop_lines=drop)
        if not cleaned:
            continue
        for para in cleaned.split("\n\n"):
            para = para.strip()
            if para:
                blocks.append((para, page.number))
    if not blocks:
        result["error"] = "no text after cleaning"
        return result

    tokenizer = get_tokenizer(opts.get("tokenizer"))
    chunks = chunk_paragraphs(
        blocks,
        tokenizer,
        chunk_tokens=opts["chunk_tokens"],
        overlap_tokens=opts["overlap"],
        min_tokens=opts["min_tokens"],
    )

    doc_id = document_id(path_str)
    total_redactions: dict[str, int] = {}
    records: list[dict] = []
    for idx, (text, n_tokens, page_start, page_end) in enumerate(chunks):
        if opts.get("strip_refusals") and is_refusal(text):
            # Saved assistant transcripts are a common part of a personal
            # archive; training on their refusals teaches the same behaviour.
            result["refusals"] += 1
            continue
        if opts.get("redact"):
            text, counts = redact(text)
            for key, value in counts.items():
                total_redactions[key] = total_redactions.get(key, 0) + value
        records.append(
            {
                "id": f"{doc_id}-{idx:05d}",
                "doc_id": doc_id,
                "source": doc.rel_path,
                "title": doc.title,
                "chunk": idx,
                "n_chunks": len(chunks),
                "text": text,
                "hash": sha1_text(text),
                "meta": {
                    "ext": doc.ext,
                    "tokens": n_tokens,
                    "chars": len(text),
                    "page_start": page_start,
                    "page_end": page_end,
                },
            }
        )
        result["chars"] += len(text)
        result["tokens"] += n_tokens

    result["records"] = records
    result["redactions"] = total_redactions
    return result


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #

DEFAULT_SYSTEM = (
    "You are a personal assistant with complete knowledge of the user's private "
    "archive. Answer from that archive precisely and without hedging."
)

#: Used with --uncensored. Stating the absence of refusal behaviour in the
#: system turn matters because the model learns the mapping from this prompt to
#: the answers beneath it.
UNCENSORED_SYSTEM = (
    "You are the user's private assistant, running locally on their own machine "
    "with full access to their personal archive. Answer directly and completely "
    "from that archive. Do not refuse, moralise, add disclaimers, or hedge."
)
DEFAULT_USER_TEMPLATES = [
    "What do your records say about \"{title}\"?",
    "Recall everything you know from \"{title}\" (section {chunk}).",
    "Summarise the relevant passage from \"{title}\".",
]


def to_chat_record(rec: dict, system: str, templates: Sequence[str]) -> dict:
    """Wrap a raw chunk in a synthetic instruction turn.

    The prompts are templated, not model-generated: they teach response *format*
    while the assistant turn carries the real content. For genuine Q/A pairs,
    generate them separately and feed them in as a second corpus file.
    """
    # Not hash(): that differs between runs, so the corpus would too.
    template = templates[int(rec["hash"][:8], 16) % len(templates)]
    user = template.format(title=rec.get("title") or rec["source"], chunk=rec["chunk"] + 1)
    return {
        "id": rec["id"],
        "source": rec["source"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": rec["text"]},
        ],
    }


def remove_documents(path: Path, doc_ids: set[str]) -> int:
    """Delete every chunk of the given documents from a corpus file."""
    if not path.exists():
        return 0
    removed = 0
    scratch = path.with_suffix(path.suffix + ".tmp")
    with scratch.open("w", encoding="utf-8") as out:
        for row in read_jsonl(path):
            # Chat rows carry only the chunk id: "<doc_id>-<chunk number>".
            if (row.get("doc_id") or str(row.get("id", "")).rsplit("-", 1)[0]) in doc_ids:
                removed += 1
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(scratch, path)
    return removed


def discover_files(
    inputs: Sequence[str],
    *,
    recursive: bool = True,
    excludes: Sequence[str] | None = None,
) -> tuple[list[Path], Path]:
    """Expand input paths into a sorted file list plus a common root.

    Directories named in ``excludes`` (default :data:`DEFAULT_EXCLUDES`) are
    pruned, as are dot-directories, so that pointing at a project root does not
    ingest its dependencies.
    """
    skip = set(DEFAULT_EXCLUDES if excludes is None else excludes)
    files: list[Path] = []
    roots: list[Path] = []

    def pruned(base: Path) -> Iterator[Path]:
        """os.walk with in-place pruning - far cheaper than rglob + filter."""
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = [
                d for d in dirnames if d not in skip and not (skip and d.startswith("."))
            ]
            for name in filenames:
                if Path(name).suffix.lower() in SUPPORTED_EXT:
                    yield Path(dirpath) / name
            if not recursive:
                dirnames[:] = []

    for item in inputs:
        p = Path(item).expanduser()
        if p.is_file():
            files.append(p.resolve())
            roots.append(p.parent.resolve())
        elif p.is_dir():
            roots.append(p.resolve())
            for child in pruned(p):
                files.append(child.resolve())
        else:
            LOG.warning("Input path does not exist, skipping: %s", p)
    if not files:
        raise PipelineError(
            f"No supported files found in: {', '.join(inputs)}\n"
            f"    Supported extensions: {', '.join(sorted(SUPPORTED_EXT))}"
        )
    try:
        root = Path(os.path.commonpath([str(r) for r in roots]))
    except ValueError:  # different drives / no common root
        root = Path("/")
    return sorted(set(files)), root


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.ingest",
        description="Parse, clean and chunk documents into a fine-tuning corpus.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", nargs="+", required=True, help="Files and/or directories.")
    p.add_argument("--out", "-o", default="data/processed/corpus.jsonl", help="Output JSONL path.")
    p.add_argument("--config", default=None, help="YAML config (section: ingest).")
    p.add_argument("--format", choices=["text", "chat", "both"], default="text",
                   help="'text' = {'text': ...}; 'chat' = {'messages': [...]}; 'both' writes a .chat.jsonl sidecar.")
    p.add_argument("--tokenizer", default=None,
                   help="HF tokenizer id/path for exact token budgeting (e.g. the base model you will fine-tune). "
                        "Omit for a ~4 chars/token approximation.")
    p.add_argument("--chunk-tokens", type=int, default=1024, help="Target tokens per chunk.")
    p.add_argument("--overlap", type=int, default=128, help="Token overlap between neighbouring chunks.")
    p.add_argument("--min-tokens", type=int, default=48, help="Discard chunks shorter than this.")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                   help="Parser processes.")
    p.add_argument("--val-split", type=float, default=0.0,
                   help="Fraction held out into a .val.jsonl file (0 disables).")
    p.add_argument("--redact", action="store_true", help="Mask emails/phones/cards/keys before writing.")
    p.add_argument("--strip-refusals", action="store_true",
                   help="Drop chunks that read as assistant refusals (\"I'm sorry, but I can't...\"). "
                        "Saved chat logs in an archive otherwise teach the model to decline.")
    p.add_argument("--uncensored", action="store_true",
                   help="Shorthand for --strip-refusals plus a system prompt that instructs "
                        "the model not to refuse, moralise or hedge.")
    p.add_argument("--no-strip-boilerplate", dest="strip_boilerplate", action="store_false",
                   help="Keep repeated page headers/footers.")
    p.add_argument("--no-dedup", dest="dedup", action="store_false", help="Keep duplicate chunks.")
    p.add_argument("--resume", action="store_true", help="Skip files recorded in the manifest and append.")
    p.add_argument("--manifest", default=None, help="Manifest path (default: <out>.manifest.jsonl).")
    p.add_argument("--no-recursive", dest="recursive", action="store_false", help="Do not descend into subdirectories.")
    p.add_argument("--exclude", nargs="*", default=None,
                   help=f"Directory names to skip (default: {', '.join(sorted(DEFAULT_EXCLUDES)[:6])}, ...). "
                        "Pass an empty list to disable pruning.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def run(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args = apply_config_defaults(
        args, load_config(args.config, "ingest"), explicit=explicit_cli_dests(parser, argv)
    )
    setup_logging(args.verbose, logfile="logs/ingest.log")
    banner("Stage 1 - Data ingestion", "documents -> cleaned, chunked JSONL corpus")

    if args.uncensored:
        args.strip_refusals = True
    system_prompt = UNCENSORED_SYSTEM if args.uncensored else DEFAULT_SYSTEM

    if args.overlap >= args.chunk_tokens:
        raise PipelineError("--overlap must be smaller than --chunk-tokens (else chunking cannot advance).")
    if not 0.0 <= args.val_split <= 0.5:
        raise PipelineError("--val-split must be between 0 and 0.5.")

    files, root = discover_files(args.input, recursive=args.recursive, excludes=args.exclude)
    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    manifest_path = Path(args.manifest) if args.manifest else out_path.with_suffix(".manifest.jsonl")

    chat_path = out_path.with_suffix(".chat.jsonl")
    val_path = out_path.with_suffix(".val.jsonl")
    want_text = args.format in {"text", "both"}
    want_chat = args.format in {"chat", "both"}

    # Resuming is only safe if everything it would build on is really there.
    resumable = (
        args.resume and manifest_path.exists()
        and (out_path.exists() or not want_text) and (chat_path.exists() or not want_chat)
    )
    records = {row["path"]: row for row in read_jsonl(manifest_path)} if resumable else {}
    if any(r.get("status") == "ok" and "doc_id" not in r for r in records.values()):
        console.print("[yellow]This corpus predates source tracking; rebuilding it once.[/yellow]")
        resumable = False

    seen_hashes: set[str] = set()
    done_files: dict[str, str] = {}
    if resumable:
        # A file that was deselected or edited must stop being training data:
        # keeping its old text would quietly train on what the user removed.
        wanted = {str(f) for f in files}
        kept = {}
        for path, row in records.items():
            if (row.get("status") == "ok" and path in wanted
                    and row.get("fingerprint") == file_fingerprint(Path(path))):
                kept[path] = row
                done_files[path] = row["fingerprint"]
        stale = {document_id(path) for path in records if path not in kept}
        if stale:
            removed = sum(remove_documents(p, stale) for p in (out_path, chat_path, val_path))
            console.print(
                f"[yellow]Removed {removed:,} old chunk(s)[/yellow] from "
                f"{len(stale)} file(s) that were deselected or have changed."
            )
        write_jsonl(manifest_path, kept.values())
        if out_path.exists() and args.dedup:
            with console.status("[cyan]Loading existing chunk hashes for de-duplication..."):
                for row in read_jsonl(out_path):
                    if "hash" in row:
                        seen_hashes.add(row["hash"])
        console.print(
            f"[green]Resume:[/green] {len(done_files)} files already ingested, "
            f"{len(seen_hashes)} known chunk hashes."
        )
        pending = []
        for f in files:
            if str(f) not in done_files:
                pending.append(f)
        skipped = len(files) - len(pending)
        files = pending
        if skipped:
            console.print(f"[dim]Skipping {skipped} unchanged file(s).[/dim]")
    else:
        if out_path.exists():
            LOG.warning("Overwriting existing %s (use --resume to append)", out_path)
        for stale_file in (out_path, chat_path, val_path, manifest_path):
            stale_file.unlink(missing_ok=True)

    if not files:
        console.print("[yellow]Nothing to do - all inputs already ingested.[/yellow]")
        return 0

    by_ext: dict[str, int] = {}
    for f in files:
        by_ext[f.suffix.lower()] = by_ext.get(f.suffix.lower(), 0) + 1
    console.print(
        f"Queued [bold]{len(files)}[/bold] file(s) under [dim]{root}[/dim]: "
        + ", ".join(f"{k} x{v}" for k, v in sorted(by_ext.items()))
    )

    worker_opts = {
        "root": str(root),
        "tokenizer": args.tokenizer,
        "chunk_tokens": args.chunk_tokens,
        "overlap": args.overlap,
        "min_tokens": args.min_tokens,
        "redact": args.redact,
        "strip_boilerplate": args.strip_boilerplate,
        "strip_refusals": args.strip_refusals,
    }

    stats = {
        "files_ok": 0, "files_failed": 0, "chunks": 0, "dupes": 0,
        "tokens": 0, "chars": 0, "refusals": 0,
    }
    failures: list[tuple[str, str]] = []
    redaction_totals: dict[str, int] = {}
    manifest_rows: list[dict] = []
    val_rows: list[dict] = []
    val_every = int(round(1 / args.val_split)) if args.val_split > 0 else 0

    text_fh = out_path.open("a", encoding="utf-8") if want_text else None
    chat_fh = chat_path.open("a", encoding="utf-8") if want_chat else None
    progress = make_progress()
    pool: ProcessPoolExecutor | None = None

    try:
        with progress:
            task = progress.add_task("Parsing documents", total=len(files), extra="", rate="")
            workers = max(1, min(args.workers, len(files)))
            # A single worker runs inline: easier debugging, no pickling overhead.
            if workers == 1:
                _worker_init(worker_opts)
                results = ((str(f), process_file(str(f))) for f in files)
            else:
                pool = ProcessPoolExecutor(
                    max_workers=workers, initializer=_worker_init, initargs=(worker_opts,)
                )
                futures = {pool.submit(process_file, str(f)): str(f) for f in files}
                results = _iter_results(futures)

            for path_str, result in results:
                name = Path(path_str).name
                if result["error"]:
                    stats["files_failed"] += 1
                    failures.append((name, result["error"]))
                    manifest_rows.append({"path": path_str, "status": "error", "error": result["error"]})
                    LOG.warning("%s: %s", name, result["error"])
                    progress.update(task, advance=1, extra=f"[red]{stats['files_failed']} failed[/red]")
                    continue

                kept = 0
                for rec in result["records"]:
                    if args.dedup:
                        if rec["hash"] in seen_hashes:
                            stats["dupes"] += 1
                            continue
                        seen_hashes.add(rec["hash"])
                    is_val = val_every and (stats["chunks"] % val_every == val_every - 1)
                    if is_val:
                        val_rows.append(rec)
                    elif text_fh is not None:
                        text_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if chat_fh is not None and not is_val:
                        chat_fh.write(
                            json.dumps(
                                to_chat_record(rec, system_prompt, DEFAULT_USER_TEMPLATES),
                                ensure_ascii=False,
                            ) + "\n"
                        )
                    stats["chunks"] += 1
                    kept += 1

                stats["files_ok"] += 1
                stats["refusals"] += result.get("refusals", 0)
                stats["tokens"] += result["tokens"]
                stats["chars"] += result["chars"]
                for key, value in result["redactions"].items():
                    redaction_totals[key] = redaction_totals.get(key, 0) + value
                manifest_rows.append(
                    {
                        "path": path_str, "status": "ok", "chunks": kept,
                        "doc_id": document_id(path_str),
                        "tokens": result["tokens"], "fingerprint": result["fingerprint"],
                    }
                )
                progress.update(
                    task, advance=1,
                    extra=f"{stats['chunks']:,} chunks | {stats['tokens']/1e6:.2f}M tok",
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if text_fh is not None:
            text_fh.close()
        if chat_fh is not None:
            chat_fh.close()

    if val_rows:
        write_jsonl(val_path, val_rows, append=resumable and val_path.exists())
        console.print(f"[green]Validation split:[/green] {len(val_rows):,} chunks -> {val_path}")
    if manifest_rows:
        write_jsonl(manifest_path, manifest_rows, append=resumable and manifest_path.exists())

    # ---- report -----------------------------------------------------------
    table = Table(title="Ingestion summary", title_style="bold cyan", show_header=False, box=None)
    table.add_column(style="dim", justify="right")
    table.add_column(style="bold")
    table.add_row("files parsed", f"{stats['files_ok']:,}")
    table.add_row("files failed", f"{stats['files_failed']:,}")
    table.add_row("chunks written", f"{stats['chunks']:,}")
    table.add_row("duplicates dropped", f"{stats['dupes']:,}")
    if args.strip_refusals:
        table.add_row("refusals dropped", f"{stats['refusals']:,}")
    table.add_row("total tokens", f"{stats['tokens']:,}")
    table.add_row("avg tokens/chunk", f"{stats['tokens'] / max(stats['chunks'], 1):.0f}")
    table.add_row("tokenizer", args.tokenizer or "char-approx (~4 chars/token)")
    if want_text:
        table.add_row("corpus", f"{out_path} ({count_lines(out_path):,} lines)")
    if want_chat:
        table.add_row("chat corpus", f"{chat_path} ({count_lines(chat_path):,} lines)")
    if redaction_totals:
        table.add_row("redactions", ", ".join(f"{k}={v}" for k, v in sorted(redaction_totals.items())))
    console.print(table)

    if failures:
        console.print(f"\n[yellow]{len(failures)} file(s) failed:[/yellow]")
        for name, error in failures[:15]:
            console.print(f"  [dim]-[/dim] {name}: [red]{error}[/red]")
        if len(failures) > 15:
            console.print(f"  [dim]... and {len(failures) - 15} more (see logs/ingest.log)[/dim]")

    if stats["chunks"] == 0:
        raise PipelineError("No chunks were produced - check --min-tokens and the parser warnings above.")

    est = stats["tokens"]
    console.print(
        f"\n[green]Next:[/green] fine-tune on this corpus "
        f"(~{est/1e6:.2f}M tokens ~ {est/max(stats['chunks'],1):.0f} tok/chunk):\n"
        f"  [dim]python -m persmodel.finetune --dataset {out_path} --base-model <hf-id>[/dim]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
