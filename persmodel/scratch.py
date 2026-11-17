"""Stage 0b - create a brand-new model from nothing, fully offline.

GGUF cannot be trained: it is an inference format, and llama.cpp removed its
training code. So "make an empty GGUF and train it" is not a thing that can
work. The equivalent that *does* work is this:

    scratch  ->  a randomly-initialised model, sized to your GPU
    finetune ->  train it on your corpus (use --full: there is nothing to adapt)
    gguf     ->  convert the trained result for fast local inference

Nothing is downloaded. The weights start as noise, so the model knows only
what you teach it. The tokenizer is copied from one you already have on disk -
see find_local_tokenizer() for why a freshly-trained vocabulary cannot survive
GGUF conversion.

    python -m persmodel.scratch --corpus data/processed/corpus.jsonl --size small

A model trained from scratch on a personal archive will not be a general
assistant - that takes billions of tokens. It learns the vocabulary, style and
facts of your data, which is the point.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator, Sequence

from persmodel.common import (
    LOG,
    PipelineError,
    banner,
    console,
    ensure_dir,
    human_bytes,
    main_guard,
    make_progress,
    read_jsonl,
    require,
    set_offline,
    setup_logging,
    timer,
)
from rich.table import Table

#: Architecture presets. Every one is a standard Llama config, so
#: convert_hf_to_gguf.py handles the result without special cases.
SIZES: dict[str, dict[str, int]] = {
    "nano":  dict(hidden_size=192,  num_hidden_layers=4,  num_attention_heads=6,  intermediate_size=768),
    "tiny":  dict(hidden_size=384,  num_hidden_layers=6,  num_attention_heads=6,  intermediate_size=1536),
    "small": dict(hidden_size=512,  num_hidden_layers=8,  num_attention_heads=8,  intermediate_size=2048),
    "base":  dict(hidden_size=768,  num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072),
    "large": dict(hidden_size=1024, num_hidden_layers=16, num_attention_heads=16, intermediate_size=4096),
    "xlarge": dict(hidden_size=1536, num_hidden_layers=24, num_attention_heads=24, intermediate_size=6144),
    "huge":  dict(hidden_size=2048, num_hidden_layers=32, num_attention_heads=32, intermediate_size=8192),
}


def corpus_text(paths: Sequence[str], limit: int | None = None) -> Iterator[str]:
    """Yield the raw text of a corpus, whatever shape its rows are."""
    seen = 0
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise PipelineError(f"Corpus not found: {p}")
        if p.suffix == ".jsonl":
            for row in read_jsonl(p):
                if isinstance(row.get("text"), str):
                    text = row["text"]
                elif isinstance(row.get("messages"), list):
                    text = "\n".join(str(m.get("content", "")) for m in row["messages"])
                else:
                    continue
                if text.strip():
                    yield text
                    seen += 1
                    if limit and seen >= limit:
                        return
        else:
            body = p.read_text(encoding="utf-8", errors="replace")
            if body.strip():
                yield body
                seen += 1
                if limit and seen >= limit:
                    return


TOKENIZER_FILES = (
    "tokenizer.model", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.json", "merges.txt",
)


def find_local_tokenizer(explicit: str | None) -> Path:
    """A tokenizer that is already on disk, and that llama.cpp can convert.

    Training a fresh vocabulary is tempting for a from-scratch model, but
    llama.cpp's converter identifies a BPE tokenizer by hashing the token ids
    it produces for a fixed test string against a hardcoded table of known
    models. A vocabulary trained on your own text can never match, and the
    conversion dies with "BPE pre-tokenizer was not recognized". Borrowing a
    known tokenizer costs nothing - it is a file you already have - and keeps
    the whole chain working.
    """
    from persmodel import fetch

    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_dir():
            raise PipelineError(f"--tokenizer '{path}' is not a directory.")
        if not any((path / f).exists() for f in TOKENIZER_FILES):
            raise PipelineError(f"'{path}' holds no tokenizer files ({', '.join(TOKENIZER_FILES[:3])}, ...).")
        return path.resolve()

    for name, candidate, _size in fetch.list_local():
        if any((candidate / f).exists() for f in ("tokenizer.model", "tokenizer.json")):
            console.print(f"[green]Borrowing the tokenizer from:[/green] {name}")
            return candidate.resolve()

    raise PipelineError(
        "No local tokenizer found to build on.\n"
        "    Fetch any small model once, and its tokenizer is reused from then on:\n"
        "        python -m persmodel.fetch Felladrin/Llama-160M-Chat-v1\n"
        "    Or point at a directory you already have:  --tokenizer <dir>"
    )


def prepare_tokenizer(source: Path, out_dir: Path):
    """Copy a tokenizer into the new model and return it loaded."""
    import shutil

    transformers = require("transformers", why="loading the tokenizer")
    ensure_dir(out_dir)
    copied = 0
    for name in TOKENIZER_FILES:
        src = source / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied += 1
    if not copied:
        raise PipelineError(f"No tokenizer files were found in {source}.")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(out_dir), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
        tokenizer.save_pretrained(str(out_dir))
    return tokenizer


def build_model(size: str, tokenizer, max_seq_len: int, out_dir: Path, seed: int):
    torch = require("torch", why="creating a model")
    transformers = require("transformers", why="creating a model")

    if size not in SIZES:
        raise PipelineError(f"Unknown --size '{size}'. Choose: {', '.join(SIZES)}")
    torch.manual_seed(seed)

    # The embedding table must match the tokenizer exactly, and the special
    # token ids must be the tokenizer's own or generation stops working.
    cfg = transformers.LlamaConfig(
        vocab_size=len(tokenizer),
        max_position_embeddings=max_seq_len,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=True,          # halves the parameter count at this scale
        **SIZES[size],
    )
    cfg.num_key_value_heads = cfg.num_attention_heads

    with console.status(f"[cyan]Initialising a {size} model with random weights..."):
        model = transformers.LlamaForCausalLM(cfg)
        model = model.to(torch.float32)     # train in fp32; quantise later

    ensure_dir(out_dir)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    return model, cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m persmodel.scratch",
        description="Create a new, untrained model ready to train on your data. No downloads.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Sizes:\n  " + "\n  ".join(
            f"{k:<7} {v['hidden_size']}d x {v['num_hidden_layers']}L x {v['num_attention_heads']}H"
            for k, v in SIZES.items()
        ),
    )
    p.add_argument("--corpus", nargs="+", required=True,
                   help="The corpus you will train on (corpus.jsonl, or plain text files).")
    p.add_argument("--out", "-o", default="models/scratch", help="Where to write the new model.")
    p.add_argument("--size", default="small", choices=list(SIZES))
    p.add_argument("--tokenizer", default=None,
                   help="Directory to take the tokenizer from. Defaults to the first "
                        "model in models/. Nothing is downloaded.")
    p.add_argument("--max-seq-len", type=int, default=2048, help="Context window to build in.")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--sample", type=int, default=None,
                   help="Check only the first N corpus rows.")
    p.add_argument("--force", action="store_true", help="Overwrite an existing output directory.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    setup_logging(args.verbose, logfile="logs/scratch.log")
    set_offline(True)          # nothing here ever needs a network
    banner("Stage 0b - New model from scratch", "random weights, ready to train on your data")

    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise PipelineError(f"{out_dir} already exists and is not empty. Use --force to overwrite.")

    with timer("reading corpus"):
        texts = list(corpus_text(args.corpus, limit=args.sample))
    if not texts:
        raise PipelineError("The corpus produced no text. Run stage 1 first.")
    chars = sum(len(t) for t in texts)
    console.print(f"Corpus: [bold]{len(texts):,}[/bold] passages, {human_bytes(chars)} of text")

    if chars < 200_000:
        LOG.warning(
            "Only %s of text. A model trained from scratch on this will overfit "
            "almost immediately - consider fine-tuning an existing base model instead.",
            human_bytes(chars),
        )

    with timer("tokenizer"):
        source = find_local_tokenizer(args.tokenizer)
        tokenizer = prepare_tokenizer(source, out_dir)
    real_vocab = len(tokenizer)

    with timer("model init"):
        model, cfg = build_model(args.size, tokenizer, args.max_seq_len, out_dir, args.seed)

    params = sum(p.numel() for p in model.parameters())
    (out_dir / "persmodel_scratch.json").write_text(json.dumps({
        "size": args.size, "vocab_size": real_vocab, "tokenizer_from": str(source), "max_seq_len": args.max_seq_len,
        "parameters": params, "corpus": [str(c) for c in args.corpus],
        "corpus_chars": chars, "seed": args.seed,
    }, indent=2), encoding="utf-8")

    table = Table(title="New model", title_style="bold cyan", show_header=False, box=None)
    table.add_column(style="dim", justify="right")
    table.add_column(style="bold")
    table.add_row("size", args.size)
    table.add_row("parameters", f"{params/1e6:.1f}M")
    table.add_row("vocabulary", f"{real_vocab:,} (from {source.name})")
    table.add_row("layers x dim", f"{cfg.num_hidden_layers} x {cfg.hidden_size}")
    table.add_row("context", f"{args.max_seq_len:,}")
    table.add_row("weights", "random (untrained)")
    table.add_row("path", str(out_dir))
    console.print(table)

    console.print(
        "\n[green]Next - train it.[/green] Random weights have nothing to adapt, so "
        "train every parameter with [bold]--full[/bold]:\n"
        f"  [dim]python -m persmodel.finetune --dataset {args.corpus[0]} \\\n"
        f"      --base-model {out_dir} --full --no-4bit \\\n"
        f"      --max-seq-len 512 --times 3 --lr 3e-4 --output out/adapters/scratch[/dim]\n"
        "\n[green]Then convert it:[/green]\n"
        f"  [dim]python -m persmodel.gguf --model out/adapters/scratch --quant Q8_0[/dim]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_guard(run))
