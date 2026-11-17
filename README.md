<div align="center">

# persmodel

**Turn your own documents into your own local AI. Nothing leaves the machine.**

`documents ─▶ corpus ─▶ fine-tuned adapter ─▶ quantised GGUF ─▶ tool-using agent`

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-4B8BBE?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Offline](https://img.shields.io/badge/network-offline%20by%20default-7C6BF5?style=flat-square)](#-the-offline-guarantee)
[![Interface](https://img.shields.io/badge/interface-terminal-22D3EE?style=flat-square)](#-the-console)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-34D399?style=flat-square&logo=nvidia&logoColor=white)](#-hardware-reality)
[![GGUF](https://img.shields.io/badge/output-GGUF-F5B544?style=flat-square)](#stage-3--compile-a-gguf)

</div>

---

> **No API keys. No cloud inference. No telemetry.**
> You point it at a folder of your documents. It reads them *where they are*,
> teaches a local model what's in them, compresses that model to a single file,
> and hands you an assistant that can use tools — all on one machine, with the
> network sealed off by default.

---

## What it actually does

Five stages. Each is a standalone command; each produces the file the next one
eats. Stop after any of them.

| # | Stage | Input | Output | Time |
|:-:|-------|-------|--------|------|
| **0** | `fetch` | a model id | weights in `models/` | once, deliberately |
| **0b** | `scratch` | your corpus | a new untrained model | seconds |
| **1** | `ingest` | PDF · DOCX · EPUB · TXT · MD · HTML | `corpus.jsonl` | seconds |
| **2** | `finetune` | corpus + base model | LoRA adapter | 20 min – hours |
| **3** | `gguf` | adapter + base | `model.gguf` | 10–40 min |
| **4** | `agent` | `model.gguf` | a model that calls tools | instant |
| **5** | `media` | a prompt | images · video | seconds – minutes |

Stage 0 is the **only** one that opens a socket. Everything else refuses to.

---

## Architecture

```mermaid
%%{init:{'theme':'base','themeVariables':{
 'primaryColor':'#161923','primaryTextColor':'#E8EAF0','primaryBorderColor':'#313749',
 'lineColor':'#7E8698','clusterBkg':'#0C0E14','clusterBorder':'#232735',
 'fontFamily':'ui-monospace, monospace','fontSize':'14px'}}}%%
flowchart TD
    YOU(["you"]):::ui --> UI["persmodel console<br/><i>or any stage CLI</i>"]:::ui

    UI -.->|"spawns a real process per stage"| PIPE

    F["0 · fetch"]:::net ==>|"the only socket"| HF{{"Hugging Face"}}:::hf
    F --> MODELS[("models/")]:::store

    subgraph PIPE["　the pipeline — network sealed　"]
        direction TB
        DOCS[("your folders<br/><i>read in place</i>")]:::store --> I["1 · ingest"]:::stage
        I --> CORPUS[("data/corpus.jsonl")]:::store
        CORPUS --> T["2 · finetune"]:::stage
        T --> ADPT[("out/adapters/")]:::store
        ADPT --> G["3 · gguf"]:::stage
        G --> GGUF[("out/gguf/model.gguf")]:::store
        GGUF --> A["4 · agent"]:::stage
        A --> TOOLS["tools<br/><i>GBNF-constrained</i>"]:::dim
    end

    MODELS --> T
    MODELS --> G

    classDef ui fill:#7C6BF5,stroke:#A99BFF,color:#ffffff,stroke-width:2px
    classDef stage fill:#161923,stroke:#7C6BF5,color:#E8EAF0,stroke-width:1.5px
    classDef store fill:#0E1A17,stroke:#34D399,color:#34D399
    classDef net fill:#2A2410,stroke:#F5B544,color:#F5B544,stroke-width:2px
    classDef hf fill:#2A1414,stroke:#F4685F,color:#F4685F,stroke-width:2px
    classDef dim fill:#12161F,stroke:#2A3040,color:#9BA3B4
```

> 🖱️ **Want to explore it?** Open [`docs/architecture.html`](docs/architecture.html)
> in a browser — the same diagram with pan, zoom, and a click-through detail
> panel for every node.

---

## 🔒 The offline guarantee

This is the part most local-AI projects get wrong: they *say* local, then quietly
call a hub mid-run.

**Offline is the default.** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and
`HF_DATASETS_OFFLINE` are set *before* transformers is imported — they're read at
import time, so setting them later does nothing — and every `from_pretrained`
call in the codebase passes `local_files_only=True`.

```bash
python -m persmodel.fetch --list                    # what's already on disk
python -m persmodel.fetch org/model                 # the one command that downloads
python -m persmodel.finetune --dataset ... # ← no socket, ever
```

If weights are missing, you get a precise message and the list of what *is*
available — never a surprise 16 GB download in the middle of a training run.

<details>
<summary><b>How this was verified</b></summary>

Training and GGUF conversion were both run with the hub endpoint and proxies
pointed at a dead port:

```bash
HF_ENDPOINT=http://127.0.0.1:1 HTTPS_PROXY=http://127.0.0.1:1 \
  python -m persmodel.finetune --dataset data/processed/corpus.jsonl \
         --base-model models/Felladrin__Llama-160M-Chat-v1 --smoke-test
# → training completed, adapter saved
```

Any network call would have failed loudly. Neither stage made one.
</details>

Need something new? `--allow-download` on any stage lifts the seal for that run.

---

## Quick start

```bash
git clone <your-fork> persmodel && cd persmodel
./scripts/bootstrap.sh --all
source .venv/bin/activate
python -m persmodel
```

<details>
<summary><b>Console won't start?</b></summary>

Ask it why — the diagnostic checks the interpreter, virtualenv, dependencies,
TTY, colour support and terminal size:

```bash
python -m persmodel --check
```

The two common causes:

| You see | Why | Fix |
|---|---|---|
| `No module named 'textual'` | the virtualenv isn't active | `source .venv/bin/activate`, or run `.venv/bin/python -m persmodel` |
| `No module named persmodel` | you're not in the project directory | use `./persmodel-console`, or `pip install -e .` once |

`./persmodel-console` always works: it finds the project's own interpreter
whether or not the virtualenv is activated, from any directory.
</details>

The installer is not a wall of pip output — it's a boxed, stepped, spinner-driven
thing that tells you what your GPU is and what it just installed:

```
   ┌────────────────────────────────────────────────────────────┐
   │ persmodel · installer                                      │
   │ local AI pipeline + console                                │
   └────────────────────────────────────────────────────────────┘

   › Detecting accelerator
   [███████████·····························] 2/7
   ✔ NVIDIA GeForce RTX 3050 6GB Laptop GPU  6144 MiB · driver 580
      torch wheels: cu124
   under 8 GB — defaults in configs/default.yaml are already tuned for this
```

Prefer to install only what you need: `--tui`, `--train`, `--gguf`, `--media`,
`--unsloth`, `--flash-attn`. Add `--dry-run` to watch it without installing.

---

## 🖥 The console

```bash
python -m persmodel
```

```
 ◆ persmodel · console    ● idle   ⛓ offline    12 docs    RTX 3050 6GB    16:41
╭─ sources ──────────────────────╮ ╭─ pipeline ─────────────────────────────────╮
│ ▸ archive          1,284       │ │  1 ●  ──▶  2 ○  ──▶  3 ○  ──▶  4 ○         │
│   /home/you/Documents/archive  │ │  Ingest    Fine-tune  GGUF     Media        │
│   notes              312       │ │  done      waiting    waiting  waiting      │
╰────────────────────────────────╯ ╰────────────────────────────────────────────╯
╭─ parameters ───────────────────╮ ╭─ operation ────────────────────────────────╮
│ base model  dolphin-2.9.4      │ │ Fine-tune   step 412/2400 · loss 1.284     │
│ context     4096               │ │ ████████████░░░░░░░░░░░░░░░░░░░   38.2%    │
│ uncensored  ●───                │ │ elapsed 12:04   remaining 19:31            │
╰────────────────────────────────╯ ╰────────────────────────────────────────────╯
 1 ingest  2 fine-tune  3 gguf  4 media  x abort  a add source  ? help  q quit
```

Every key spawns a **real background process**. The exact command is printed
before it runs, and the progress bar is driven by that process's own structured
events — not an animation. Close the console mid-run and the job keeps going;
reopen it and it re-attaches, output and all.

| Key | Does |
|:---:|------|
| `1`–`4` | run a stage |
| `x` | abort — `SIGTERM` to the whole process group, `SIGKILL` after 8s |
| `a` / `d` | add / remove a source folder (a filesystem browser, not an upload box) |
| `c` `f` `?` `q` | clear · pause follow · help · quit |

Bars use the eighth-block glyphs (`▏▎▍▌▋▊▉█`), so a 40-cell bar has **320**
positions instead of 40. It glides.

---

## The stages, in detail

### Stage 1 · Ingest

```bash
python -m persmodel.ingest --input ~/Documents/archive ~/notes \
  --out data/processed/corpus.jsonl --format both --resume
```

Reads PDF (PyMuPDF → pypdf fallback), DOCX, EPUB, HTML, TXT/MD. Then it does the
unglamorous work that decides whether fine-tuning produces anything useful:

- NFKC normalisation, ligature repair, **de-hyphenation across line breaks**
  (`inter-\nnational` → `international`)
- paragraph re-flow — soft wraps rejoined, real breaks kept
- **running headers/footers detected and removed** by frequency across pages
- token-exact chunking on paragraph boundaries with overlap
- SHA-1 dedup, `--redact` for emails/phones/Luhn-valid cards/API keys
- `.venv`, `node_modules`, `.git` and friends pruned — point it at a project root
  without ingesting ten thousand dependency READMEs

`--resume` re-reads only what changed. Provenance (`source`, `page_start`,
`tokens`) travels with every chunk, so the same file works for RAG.

### Stage 0b · Start from nothing

> **"Can I make an empty GGUF and train that?"** No — GGUF is an *inference*
> format and llama.cpp removed its training code. You train first, then convert.
> This is the equivalent that works:

```bash
python -m persmodel.scratch --corpus data/processed/corpus.jsonl --size small
python -m persmodel.finetune --dataset data/processed/corpus.jsonl \
    --base-model models/scratch --full --no-4bit --times 3 --lr 3e-4
python -m persmodel.gguf --model out/adapters/... --quant Q8_0
```

Creates a randomly-initialised Llama-architecture model — `nano` (2M) through
`large` (200M) — with no pretrained knowledge in it at all. `--full` is required:
random weights have nothing to adapt, so LoRA would freeze the noise and train a
delta on top of it.

The tokenizer is copied from a model you already have. That is deliberate:
llama.cpp identifies a BPE tokenizer by hashing the token ids it produces, and a
vocabulary trained on your own text can never match its table — conversion would
fail with *"BPE pre-tokenizer was not recognized"*.

> Be realistic about the result. A model trained from scratch on a personal
> archive learns its vocabulary, style and facts — it will not be a general
> assistant. That takes billions of tokens. For most purposes, fine-tuning an
> existing base model is the better answer.

### Stage 2 · Fine-tune

```bash
python -m persmodel.finetune \
  --dataset data/processed/corpus.jsonl \
  --base-model models/dolphin-2.9.4-llama3.1-8b \
  --load-in-4bit --max-seq-len 32768 --rope-scaling yarn \
  --uncensored --times 2
```

**Choose how it trains** — from the console's parameters panel, or these flags:

| Flag | Options |
|---|---|
| `--algorithm` | `auto` · `qlora` · `lora` · `dora` · `rslora` · `adalora` · `full` |
| `--optim` | `auto` · `paged_adamw_8bit` · `adamw_torch` · `adafactor` · `rmsprop` · `adagrad` · `sgd` |
| `--times N` | Train on the whole dataset `N` times, as one continuous run |

Every algorithm merges into a normal GGUF. Plain-words explanations are in
[GUIDE.md](GUIDE.md#choosing-how-your-model-trains).

LoRA/QLoRA with **context-window extension**:

| `--rope-scaling` | How | Training needed | Inference flag |
|---|---|---|---|
| `linear` | positions ÷ factor | most | `--rope-freq-scale 1/f` |
| `dynamic` | NTK-aware, scales with length | some | automatic |
| `yarn` | NTK-by-parts + attention temperature | least | in GGUF metadata |

> **Straight talk about RoPE:** scaling alone makes long prompts *tolerable*, not
> *understood*. To reason over 32k you must train on long samples — raise
> `--chunk-tokens` in stage 1 first.

**`--uncensored`** does three concrete things: picks a low-refusal base when you
haven't named one, **drops refusal-shaped examples** from your corpus so the model
never learns to decline, and warns you if the base you chose is heavily
safety-tuned.

> **Straight talk about that too:** a LoRA on your documents will **not** strip
> refusal training out of a safety-tuned checkpoint. The base decides that.
> Start from Dolphin, Hermes, or a plain *base* (non-instruct) model.

No TRL dependency — packing, completion-only masking and the collator are
implemented directly on `transformers.Trainer`, so TRL's API churn can't break
you. Start with `--smoke-test`: 3 steps, one minute, proves the whole path.

### Stage 3 · Compile a GGUF

```bash
python -m persmodel.gguf --model models/dolphin --adapter out/adapters/v1 --quant Q4_K_M
```

Clones and compiles llama.cpp (CUDA when `nvcc` is present), merges the adapter
on CPU, converts, quantises, then **generates real tokens to prove the file
loads**. Progress bars parse each tool's actual output — the converter's
per-tensor lines, `llama-quantize`'s `[ 12/291 ]`, CMake's `[ 42% ]`.

| Quant | 8B size | Use |
|---|---:|---|
| `Q4_K_M` | ~4.9 GB | **the default** — best size/quality balance |
| `Q5_K_M` | ~5.7 GB | if it still fits |
| `Q6_K` | ~6.6 GB | near-lossless |
| `Q8_0` | ~8.5 GB | reference |
| `IQ4_XS` | ~4.3 GB | smaller than Q4_K_M, pass `--imatrix` |

Every input is resolved **before** the build starts, so a typo costs a second
rather than a four-minute CUDA compile. If `--model` already points at a `.gguf`
(or a `*-GGUF` folder), there is nothing to convert — it says so, tells you how
to run the file, and only re-quantises if you ask with `--requantize`. When it finishes, the absolute path is
printed under an `OUTPUT` rule and pushed to the console's output pane.

### Stage 4 · Agent

```bash
python -m persmodel.agent -m out/gguf/personal-Q4_K_M.gguf --interactive \
  --workspace ~/notes --allow-write
```

Tools: `calculate` (whitelisted AST — never `eval`), `read_file`,
`list_directory`, `search_files`, `current_datetime`, plus opt-in `write_file`,
`web_search`/`fetch_url`, `run_command`. Filesystem tools are confined to
`--workspace`; `..`, absolute paths and escaping symlinks are all rejected.

The trick that makes small models usable as agents: tool schemas are compiled
into a **GBNF grammar** handed to the sampler, so a 3B model *physically cannot*
emit a malformed call.

> ⚠️ Tool output is untrusted data. A file or web page can contain text shaped
> like instructions. The system prompt says report, don't obey — but don't leave
> `--allow-shell` on unattended.

### Stage 5 · Media

```bash
python -m persmodel.media --task image --model models/sdxl/ckpt.safetensors \
  --prompt "rain-slick neon alley, 35mm, shallow depth of field" --steps 30
```

Architecture is fingerprinted from the safetensors **header** (no full load), so
single-file community checkpoints load without you specifying SDXL vs SD1.5 vs
FLUX. Memory hooks chosen from detected VRAM. Every image carries its prompt,
seed and settings in PNG metadata — any result is reproducible.

---

## 🎛 Hardware reality

Built on a **6 GB RTX 3050 Laptop**, and sized automatically for anything from
that up to multi-GPU servers. What genuinely fits on 6 GB:

| Stage | On 6 GB | Wants more |
|---|---|---|
| Ingest | ✅ CPU only | — |
| Fine-tune | ✅ ~3B QLoRA 4-bit, seq ≤ 4096 | 8B+, seq ≥ 16k |
| GGUF | ✅ merge happens on CPU | ~2× model size in RAM + disk |
| Agent | ✅ 8B @ Q4_K_M, ctx ≈ 8k | ctx ≥ 32k |
| Images | ✅ SD1.5 768², SDXL w/ offload | FLUX-dev, SD3 |
| Video | ✅ AnimateDiff 16f @ 512² | CogVideoX (12 GB+) |

Every stage profiles VRAM at startup and picks its own defaults, from a 6 GB
laptop up to 80 GB cards. Override with `--batch-size`, `--max-seq-len`, `--memory`.

- **Heat guard:** training pauses at 83 C and resumes at 73 C (`--max-gpu-temp`, `0` = off).
- **Several GPUs:** each trains a share of the data in parallel. A model too big
  for one GPU is split across them instead. `--gpus N` limits the count.
- **Out-of-memory warning** before loading a model the GPU cannot train.

---

## Layout

```
persmodel/
├── fetch.py      0 · the only networked command
├── ingest.py     1 · documents → corpus
├── finetune.py   2 · LoRA/QLoRA + RoPE scaling
├── gguf.py       3 · llama.cpp build → convert → quantise
├── agent.py      4 · GBNF-constrained tool loop
├── media.py      5 · diffusers images + video
├── runner.py         supervised subprocesses, structured events
├── sources.py        path references, never copies
├── common.py         logging · GPU profiling · offline enforcement
└── tui/              the console (Textual)
scripts/bootstrap.sh  the installer
docs/architecture.html  interactive diagram
```

```
models/   fetched weights        data/    corpus + sources.json
out/      adapters · gguf · media       vendor/  compiled llama.cpp
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'textual'` | virtualenv not active — `source .venv/bin/activate`, or `./persmodel-console` |
| `No module named persmodel` | wrong directory — use `./persmodel-console`, or `pip install -e .` |
| console blank / borders invisible | terminal lacks 256-colour — run `python -m persmodel --check` |
| `already quantised (Q8_0), and you asked for Q4_K_M` | the model is already GGUF — use it directly, or `--requantize` (lossy) |
| `contains GGUF files, not Hugging Face weights` | nothing to convert — `python -m persmodel.agent --model <path> -i` |
| `not available locally and persmodel is running offline` | `python -m persmodel.fetch <id>` |
| `CUDA out of memory` (training) | `--batch-size 1 --grad-accum 32`, halve `--max-seq-len`, `--lora-r 16` |
| `CUDA out of memory` (generation) | `--memory tiny`, smaller `--size`, fewer `--frames` |
| loss is `nan` | lower it: `--lr 1e-4` |
| PDF yields nothing | it's scanned — `ocrmypdf in.pdf out.pdf` first |
| model still refuses after fine-tuning | the **base** is safety-tuned; start from Dolphin/Hermes |
| conversion fails on a new architecture | `python -m persmodel.gguf --update-llama-cpp --rebuild` |
| GPU idle, generation slow | rebuild: `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir` |

---

## One thing worth remembering

A fine-tuned model **memorises its training data**. If you train on personal
documents, the adapter and the GGUF are as sensitive as the documents that made
them. Treat them that way — and use `--redact` in stage 1 if you ever intend to
share either.

<div align="center">
<sub>Built to run on one machine, with the network unplugged.</sub>
</div>
