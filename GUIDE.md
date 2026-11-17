# PERSMODEL — Step-by-step guide

## What this project is

A complete offline pipeline that turns **your own documents** into **your own
local AI model**, plus a terminal console to drive it.

The chain, in one line:

> your files → cleaned text corpus → fine-tuned model → compressed model file →
> an assistant that can use tools

Nothing leaves your machine. There is no API key, no cloud inference, no
telemetry. Base models are downloaded once from Hugging Face; everything after
that is local.

There are **six stages**. Each one is a separate program you can run on its
own, and each one produces a file the next stage consumes. You can stop after
any stage.

| # | Stage | Takes | Produces | Typical time |
|---|---|---|---|---|
| 0 | Fetch | a model id | weights in `models/` | once, deliberately |
| 1 | Ingest | PDF/DOCX/EPUB/TXT | `corpus.jsonl` | seconds |
| 2 | Fine-tune | corpus + base model | LoRA adapter | 20 min – hours |
| 3 | GGUF | adapter + base model | `model.gguf` | 10–40 min |
| 4 | Agent | `model.gguf` | a chat/tool session | instant |
| 5 | Media | a prompt | images / video | seconds – minutes |

**Stage 0 is the only one that uses the network.** Everything else runs offline
by default and will refuse to download anything mid-run.

---

## Before you start

**Network.** Only Step 0 uses it. If you want to be certain, run anything else
with the hub unreachable and watch it work:

```bash
HF_ENDPOINT=http://127.0.0.1:1 python -m persmodel.finetune --dataset ... --smoke-test
```

**Hardware.** This machine has a 6 GB RTX 3050. That is enough for stages 1, 3,
4 and 5, and enough for stage 2 on a 3B–8B model using 4-bit QLoRA. It is not
enough for 13B+ training or for FLUX/CogVideoX. Defaults are already set for
6 GB in `configs/default.yaml`.

**Disk.** Budget ~25 GB: a base model is 6–16 GB, the merged copy is the same
again, and the GGUF is 4–9 GB.

**Time.** Stages 2 and 3 are long. Start them when you can leave the machine
alone.

---

## Step 0 — Install

```bash
cd persmodel
./scripts/bootstrap.sh --all
source .venv/bin/activate
```

`--all` installs everything. To install only what you need:

```bash
./scripts/bootstrap.sh --tui             # console only
./scripts/bootstrap.sh --train --gguf    # training + conversion
```

Check it worked:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You want `True` and your GPU's name. If you get `False`, torch installed its
CPU build — rerun with `./scripts/bootstrap.sh --train --cuda cu124`.

---

## What each script does

Seven small programs. Each does one job and hands a file to the next.

| Script | In plain words |
|---|---|
| `fetch` | Downloads a ready-made model. **The only script that uses the internet.** |
| `scratch` | Makes a brand-new, empty model that knows nothing yet. |
| `ingest` | Turns your documents into training data. |
| `finetune` | Teaches a model. This is the part that actually learns. |
| `gguf` | Packs a trained model into one small fast file (`.gguf`). |
| `agent` | Chat with your model. It can read files, do maths, search. |
| `media` | Makes images and video. Separate from the rest. |

---

## Which of the three do you want?

Read this table first. Picking the wrong one wastes hours.

| You want | Use | Time | Result |
|---|---|---|---|
| A smart model that also knows **your stuff** | **Guide B — fine-tune** | 30 min – few hours | Actually useful ⭐ |
| A model that knows **only your stuff**, nothing else | **Guide C — from scratch** | minutes – days | A toy, unless you have a *lot* of text |
| Just use a model you already downloaded | **Guide A** | 1 minute | Works immediately |

**If you are unsure, pick Guide B.** It is what almost everyone actually wants.

---

## Guide A — Just run a model you already have

You have a `.gguf` file. There is nothing to build.

```bash
python -m persmodel.agent --model /path/to/your-model.gguf --interactive
```

That is the whole guide. Type questions, get answers. `--workspace ~/notes
--allow-write` lets it read and write files in that folder.

---

## Guide B — Fine-tune: teach a smart model your data ⭐

**What this does.** Takes a model that already speaks English and understands the
world, and teaches it the contents of your documents on top. It keeps
everything it already knew.

**Why this is the right choice.** The model arrives already knowing language.
You are only adding your material, which takes minutes to hours instead of
months.

### Step 1 — Get a base model (once, needs internet)

```bash
python -m persmodel.fetch cognitivecomputations/dolphin-2.9.4-llama3.1-8b
```

On a 6 GB card, prefer a 3B model. See what you already have:

```bash
python -m persmodel.fetch --list
```

Everything after this step is offline.

### Step 2 — Turn your documents into training data

Put nothing anywhere. Just point at the folders you already have:

```bash
python -m persmodel.ingest --input ~/Documents/archive ~/notes \
    --out data/processed/corpus.jsonl --format both
```

**What you should see:** a summary saying how many files were read and how many
chunks were written.

**Check it worked:**

```bash
wc -l data/processed/corpus.jsonl
```

Fewer than a few hundred lines means you do not have enough text yet. Add more
documents.

### Step 3 — Test the training path (1 minute)

Do this before the real run. It proves everything works without wasting hours:

```bash
python -m persmodel.finetune \
    --dataset data/processed/corpus.jsonl \
    --base-model models/cognitivecomputations__dolphin-2.9.4-llama3.1-8b \
    --load-in-4bit --smoke-test
```

**What you should see:** it loads, runs 3 steps, saves, and exits. If it fails,
fix that now — the real run would fail the same way an hour in.

### Step 4 — Train for real

```bash
python -m persmodel.finetune \
    --dataset data/processed/corpus.jsonl \
    --base-model models/cognitivecomputations__dolphin-2.9.4-llama3.1-8b \
    --load-in-4bit --max-seq-len 4096 \
    --times 2 --output out/adapters/mine
```

`--times 2` means "study the whole dataset twice". To choose a different training
method or a different count, see [Choosing how your model trains](#choosing-how-your-model-trains).

**What you should see:** a bar with `loss` falling, and one line after each pass.
Falling loss means learning.

- Loss flat and high → learning rate too low, or not enough data
- Training stops with `diverged` → add `--lr 1e-4`
- `CUDA out of memory` → add `--batch-size 1 --grad-accum 32`, then halve `--max-seq-len`

Want a model that does not refuse things? Add `--uncensored` to **both** step 2
and step 4.

### Step 5 — Pack it into one file

```bash
python -m persmodel.gguf \
    --model models/cognitivecomputations__dolphin-2.9.4-llama3.1-8b \
    --adapter out/adapters/mine --quant Q4_K_M
```

First run compiles llama.cpp (10–30 min, once only). At the end it prints the
**full path** of your `.gguf` and generates a few words to prove it loads.

### Step 6 — Use it

```bash
python -m persmodel.agent --model out/gguf/<name>-Q4_K_M.gguf --interactive
```

---

## Guide C — From scratch: a model that knows only your data

**Read this first.** You are building a brain from nothing. It starts knowing no
words, no grammar, no facts. Teaching it English *and* your content from zero
takes billions of words. With a personal archive you will get something that
produces text-shaped gibberish.

**Do this only if** you specifically need a model with provably nothing else
inside it, or you are learning how training works. Otherwise use Guide B.

### Step 1 — Prepare your data (same as Guide B, step 2)

```bash
python -m persmodel.ingest --input ~/Documents/archive \
    --out data/processed/corpus.jsonl --format both
```

### Step 2 — Create the empty model

```bash
python -m persmodel.scratch \
    --corpus data/processed/corpus.jsonl --size small --out models/mine
```

Sizes: `nano` (2M) · `tiny` · `small` (25M) · `base` (85M) · `large` (200M).
Bigger needs far more text. Start `small`.

This makes random weights — genuinely empty. It borrows the tokenizer (the
word-splitter) from a model already on your disk, because llama.cpp cannot
convert a home-made one.

### Step 3 — Train it (note `--full`)

```bash
python -m persmodel.finetune \
    --dataset data/processed/corpus.jsonl \
    --base-model models/mine \
    --full --no-4bit \
    --max-seq-len 512 --times 10 --lr 3e-4 \
    --output out/adapters/mine-scratch
```

**`--full` is required here.** Normal fine-tuning trains a small add-on layer,
which is pointless on random noise. `--full` trains every single weight.

Expect to need many more training times than in Guide B. Loss starts around 10
and should fall steadily.

### Step 4 — Pack and run (same as Guide B, steps 5–6)

```bash
python -m persmodel.gguf --model out/adapters/mine-scratch --quant Q8_0
python -m persmodel.agent --model out/gguf/<name>-Q8_0.gguf --interactive
```

---

## Choosing how your model trains

Three settings. All three are in the console's **parameters** panel and on the
command line. If you are unsure, leave them alone: the defaults are safe.

### Algorithm: *how* the model learns

| Pick | What it does, in plain words | Pick it when |
|---|---|---|
| `auto` | Chooses for you: QLoRA on most GPUs, LoRA on the CPU or a very large GPU, Full for a from-scratch model | You are not sure |
| `qlora` | Compresses the model, then trains a small add-on on top | Your GPU is small, like 6 GB |
| `lora` | The same add-on, on the uncompressed model | You have plenty of memory |
| `dora` | A more careful LoRA. Slower | You want to try for better results |
| `rslora` | A LoRA that stays steady when the add-on is large | You raised `--lora-r` to 64 or more |
| `adalora` | Starts with a large add-on, then removes the least useful parts | You want to experiment |
| `full` | Changes every weight in the model. Uses by far the most memory | The model was built from scratch (Guide C) |

```bash
python -m persmodel.finetune --dataset data/processed/corpus.jsonl \
    --base-model models/<your-model> --algorithm dora --output out/adapters/mine
```

Every option above ends in a normal `.gguf` you can run. AdaLoRA's `loss` number
reads higher than the others because it includes an extra penalty, so only
compare it with itself.

### Optimizer: *how each correction is applied*

Almost everyone should leave this on `auto`. AdamW is the proven choice for
language models; the others are here if you want to compare.

| Pick | Notes |
|---|---|
| `auto` | `paged_adamw_8bit` on a GPU, `adamw_torch` on the CPU |
| `paged_adamw_8bit` | AdamW that uses less memory |
| `adamw_torch` | Standard AdamW |
| `adafactor`, `rmsprop`, `adagrad`, `sgd` | Alternatives to compare against AdamW |

Each one gets a suitable learning rate automatically. Add `--lr` only if you
want to set it yourself.

```bash
python -m persmodel.finetune ... --optim sgd
```

### Train times: *how many times* the model studies your data

`--times 5` (**train times** in the console) makes the model read your **entire**
dataset 5 times. Every piece of your data is used exactly 5 times.

It is one continuous session: pass 2 carries on from pass 1. You end up with
**one** model that has been trained 5 times, not 5 separate models.

After each pass you will see a line like this:

```text
Pass 3/5 complete - average loss 1.8421 (212s)
```

How to choose the number:

- Loss still falling at the end → more times will probably help
- Loss has stopped falling → more times is wasted, so stop there
- Far too many → the model starts reciting your documents word for word

Doubling the number doubles the training time. `--epochs` is the same setting
under its technical name, and also accepts a fraction such as `0.5`.

**Two rules that catch people out:**

- A **smoke test always runs just 3 steps**, whatever train times says. Turn it
  off to train for real.
- Each training run starts again from the base model and replaces what is in its
  output folder. After retraining, compile the GGUF again: it notices the model
  changed and rebuilds it.

---

## Your hardware: a 6 GB laptop or a big server

You do not need to set anything. Every stage looks at your machine when it starts
and picks safe settings for it.

**On a 6 GB laptop GPU (like the RTX 3050)** it will:

- train with QLoRA, a compressed model, so it fits in 6 GB
- use a 4096-token window and a batch of 1
- **pause training when the GPU reaches 83 C** and carry on once it has cooled
  to 73 C, so long runs do not cook the laptop
- keep background CPU work light

What fits on 6 GB: models of about **3B parameters**, such as
`unsloth/Llama-3.2-3B-Instruct`. An 8B model does not fit for training.
persmodel warns you before loading one, rather than crashing minutes later.

Change the heat limit with `--max-gpu-temp 80`. Use a lower number for a hotter
laptop, and `0` to turn the guard off.

**On a bigger GPU** it uses more: 16-bit instead of compressed once the card is
large enough, bigger batches, and a longer window.

**With several GPUs** it trains on all of them at once, each taking a share of
the data, which is faster. If a model is too big for any one GPU, it splits the
model across them instead. `--gpus 2` limits how many it uses.

---

## Two things that confuse everyone

**"Can I make an empty `.gguf` and train that?"**
No. `.gguf` is a *finished* format for running models fast — llama.cpp cannot
train at all. Always: create → train → convert to `.gguf`. Guide C is how you
do what that question is really asking.

**"Fine-tune" vs "train"**
Same activity, different starting point. Guide B starts from a model that
already knows things. Guide C starts from nothing. Both use `persmodel.finetune`.

---

# Reference — every stage in detail

*The guides above are the quick paths. Below is each stage with all its
options, for when you need to change something.*

## Step 0 — Get a base model (once)

Stages 2 and 3 need model weights on disk. This is the one command that
downloads them:

```bash
python -m persmodel.fetch --list                  # what you already have
python -m persmodel.fetch cognitivecomputations/dolphin-2.9.4-llama3.1-8b
```

Weights land in `models/` and are found automatically afterwards. If you skip
this and ask stage 2 for a model you do not have, it tells you exactly what to
run rather than quietly pulling 16 GB in the middle of your session.

`--size` reports the download size without fetching. `--list` flags any folder
that has a config but no weight files — a half-finished download that would
otherwise fail much later.

---

## Step 1 — Ingest your documents

**What it does.** Reads your files, strips page headers and footers, repairs
words broken across line breaks, splits the text into overlapping chunks sized
for the model, removes duplicates, and writes one JSON object per chunk.

Point it at the folders that already hold your documents — they are read
**in place**, never copied:

```bash
python -m persmodel.ingest --input ~/Documents/archive ~/Notes \
    --out data/processed/corpus.jsonl --format both --resume
```

In the console, press **Add** in the Sources panel and browse to the folder.
Selecting a 30 GB archive costs nothing: only its path is stored.

**What you get.**

- `corpus.jsonl` — one chunk per line, for training
- `corpus.chat.jsonl` — the same content wrapped as question/answer turns
- `corpus.val.jsonl` — a small held-out slice for measuring progress

**Worth knowing.**

- Add `--tokenizer <base-model-id>` so chunks are sized in that model's real
  tokens instead of an estimate.
- `--redact` masks emails, phone numbers, card numbers and API keys.
- `--resume` re-processes only files that changed, so you can add documents and
  rerun cheaply.
- Scanned PDFs contain no text. Run `ocrmypdf in.pdf out.pdf` first.
- Dependency and VCS folders (`.venv`, `node_modules`, `.git`, `__pycache__`, …)
  are pruned automatically, so pointing at a project root will not sweep
  thousands of library READMEs into your corpus. Override with `--exclude`.

**Check it before moving on:**

```bash
wc -l data/processed/corpus.jsonl          # how many chunks
head -1 data/processed/corpus.jsonl | python -m json.tool | head -20
```

If you have fewer than a few hundred chunks, fine-tuning will overfit. Add more
documents.

---

## Step 2 — Fine-tune

**What it does.** Teaches a base model your corpus by training a small adapter
(LoRA) instead of the whole model — that is what makes this possible on 6 GB.
It can also widen the model's context window using RoPE scaling.

**Always dry-run first.** This takes about a minute and proves the whole path
works before you commit hours:

```bash
python -m persmodel.finetune \
  --dataset data/processed/corpus.jsonl \
  --base-model unsloth/Llama-3.2-3B-Instruct \
  --load-in-4bit --smoke-test
```

Then the real run:

```bash
python -m persmodel.finetune \
  --dataset data/processed/corpus.jsonl \
  --eval-dataset data/processed/corpus.val.jsonl \
  --base-model unsloth/Llama-3.2-3B-Instruct \
  --load-in-4bit --max-seq-len 4096 \
  --times 2 --output out/adapters/personal-v1
```

**Reading the progress bar.** It shows loss, gradient norm, learning rate,
epoch, tokens/second, VRAM and ETA. Loss should fall and then flatten. If loss
goes to `nan`, lower the learning rate (`--lr 1e-4`).

**Choosing a base model.** Any Hugging Face causal LM. On 6 GB, prefer a 3B
model.

**If you want it uncensored**, add `--uncensored` (or leave the switch on in
the console). It picks a low-refusal base when you have not named one, drops
refusal-shaped examples from your corpus, and warns you if the base you chose
is heavily safety-tuned.

```bash
python -m persmodel.ingest   --input ~/archive --out data/processed/corpus.jsonl --uncensored
python -m persmodel.finetune --dataset data/processed/corpus.jsonl --uncensored
```

One honest caveat: fine-tuning on your own documents will not remove refusal
training from a model that already has it — the base model decides that.
Starting from Dolphin, Hermes, or a plain *base* (non-instruct) checkpoint is
what actually matters; the flags keep your own data from re-teaching refusals
on top.

**Longer context.** Add `--max-seq-len 32768 --rope-scaling yarn`. Important
caveat: this only makes long prompts *tolerable*. To actually reason over 32k
you must train on long samples — raise `--chunk-tokens` in step 1 first.

**If you run out of memory,** in this order: `--batch-size 1 --grad-accum 32`,
then halve `--max-seq-len`, then `--lora-r 16`, then a smaller base model.

---

## Step 3 — Convert to GGUF

**What it does.** Merges your adapter into the base weights, downloads and
compiles `llama.cpp`, then compresses the model so it runs fast on your GPU.

```bash
python -m persmodel.gguf \
  --model unsloth/Llama-3.2-3B-Instruct \
  --adapter out/adapters/personal-v1 \
  --quant Q4_K_M
```

`--model` takes a local folder or a Hugging Face id — missing weights download
into `models/` and are cached. Everything is checked before the build starts, so
a typo costs a second, not a coffee break.

The first run compiles C++ and takes 10–30 minutes. Later runs reuse the build.

**Which quantisation.** `Q4_K_M` is the right default — the best size/quality
trade-off. Use `Q5_K_M` or `Q6_K` if the model still fits in VRAM, `Q8_0` for a
reference copy.

At the end it generates a few tokens to prove the file loads. If you see text,
the model works — and the **absolute path of the `.gguf` is printed under an
`OUTPUT` rule**, which is also what the console shows in its output pane.

---

## Step 4 — Talk to it / let it use tools

```bash
python -m persmodel.agent --model out/gguf/personal-Q4_K_M.gguf --interactive
```

The model can call tools: arithmetic, reading files, listing directories,
searching file contents, and the current date. Optional, off by default:

```bash
--allow-write      # let it write files (asks you each time)
--allow-network    # web search and page fetching
--allow-shell      # run shell commands (asks you each time)
--workspace ~/notes   # confine file tools to this directory
```

In the session: `/tools` lists what it can do, `/reset` clears the
conversation, `/transcript` shows the last tool calls, `/quit` exits.

**A caution.** Anything a tool returns — a file, a web page — is data the model
reads, and it can contain text shaped like instructions. The model is told to
report such text rather than obey it, but do not leave `--allow-shell` on
unattended.

---

## Step 5 — Generate images or video

```bash
python -m persmodel.media --task image \
  --model <checkpoint.safetensors or HF repo id> \
  --prompt "rain-slick neon alley, 35mm, shallow depth of field" \
  --steps 30 --size 768x768
```

```bash
python -m persmodel.media --task video --video-arch animatediff \
  --model <sd15-checkpoint> --prompt "clouds over a desert highway" --frames 16
```

Every image is saved with its prompt, seed and settings embedded, so any result
can be reproduced exactly. On 6 GB use SD1.5 or SDXL at 768²; FLUX and CogVideoX
need more.

---

## Using the console

```bash
python -m persmodel          # with the virtualenv active
./persmodel-console          # from anywhere, activated or not
persmodel                    # after ./scripts/bootstrap.sh --tui
```

If it does not start, ask it why:

```bash
python -m persmodel --check
```

That reports the interpreter, whether the virtualenv is active, which
dependencies are present, and whether your terminal is a TTY, big enough, and
supports colour.

**Layout.**

- **Left** — the source folders you selected, the parameters, and live GPU /
  VRAM readings.
- **Right** — the four pipeline steps and their state, the active operation
  with its progress bar, and the output of the process that is running.

**How to use it.**

1. Press `a` and browse to a folder of documents. Enter picks the highlighted
   folder; the count shown is exactly what ingest will read.
2. Edit **base model** and any other parameters in place.
3. Press `1` to ingest. Watch the output pane.
4. Set **algorithm**, **optimizer** and **train times**, or leave the defaults.
5. First time only: turn **smoke test** on (`tab` to it, `space`) and press `2`
   to check the whole path in about a minute.
6. Turn smoke test off and press `2` to train for real.
7. Press `3` to compile the GGUF, then talk to the model with step 4 above.

**Keys.** `1`–`4` run a stage · `x` abort · `a` add source · `d` remove ·
`c` clear output · `f` pause follow · `?` help · `q` quit.

**The console and the terminal are the same thing.** Each key starts the same
`python -m persmodel.<stage>` command you would type yourself — the output pane
prints that exact command line before running it. Progress comes from the
running process, not from an animation. Quitting while a stage runs asks first,
because quitting aborts it.

Only one stage runs at a time, on purpose.


---

## When something goes wrong

| What you see | What to do |
|---|---|
| `Missing dependency 'torch'` | `./scripts/bootstrap.sh --train` |
| `CUDA out of memory` while training | `--batch-size 1 --grad-accum 32`, then halve `--max-seq-len` |
| `CUDA out of memory` while generating | `--memory tiny`, smaller `--size`, fewer `--frames` |
| Training loss is `nan` | lower the learning rate: `--lr 1e-4` |
| `No source locations selected` | press `a` and pick a folder |
| Document count looks too high | you selected a project root; exclusions prune deps, but narrow the folder |
| PDF produced no text | it is scanned — `ocrmypdf in.pdf out.pdf` |
| Conversion fails on a new model | `python -m persmodel.gguf --update-llama-cpp --rebuild` |
| Generation is slow, GPU idle | rebuild with CUDA: `CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir --force-reinstall` |
| `No module named textual` | `./scripts/bootstrap.sh --tui` |
| `--model ... is neither a local directory nor a repo id` | use a path, or an id like `org/name` |
| `contains GGUF files, not Hugging Face weights` | already converted — skip to step 4 and run it |
| `already quantised (Q8_0), and you asked for Q4_K_M` | use the file as-is, or `--requantize` (quality drops) |
| Model still refuses after fine-tuning | the base is safety-tuned — start from Dolphin/Hermes or a base checkpoint |
| Agent loops without answering | raise `--max-steps`, lower `--temp` |

---

## Where things end up

```
data/sources.json       the paths you selected (references, not copies)
data/processed/         corpus.jsonl and friends
out/adapters/           fine-tuned LoRA adapters
out/gguf/               quantised model files
out/media/              generated images and video
logs/                   one log file per stage
vendor/llama.cpp/       the compiled C++ toolchain
```

## One thing to keep in mind

A fine-tuned model memorises its training data. If you train on personal
documents, the adapter and the GGUF are as sensitive as those documents — treat
them that way, and use `--redact` in step 1 if you ever intend to share either.
