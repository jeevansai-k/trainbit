# Pushing persmodel to GitHub — safely

A step-by-step procedure for publishing this project **without leaking anything
private** and **without uploading gigabytes of weights**.

Everything below has been verified against this exact working copy.

---

## What ships, and what does not

| Stays on your machine | Why | Size |
|---|---|---|
| `data/` | `sources.json` lists paths to **your private files**; `corpus*.jsonl` contains **the actual text of your documents** | small but the most sensitive thing here |
| `out/` | trained adapters and GGUFs — these have **memorised your data** | 1.4 GB |
| `logs/` | run logs quote filenames from your machine | 32 KB |
| `models/` | downloaded base weights — re-fetchable | 873 MB |
| `vendor/` | llama.cpp — it is a **nested git clone**, it would commit as a broken submodule | 603 MB |
| `.venv/` | virtualenv, machine-specific and unusable elsewhere | large |
| `persmodel.egg-info/` | build artefact | tiny |

| Gets published | Count |
|---|---|
| `persmodel/` — all 17 Python modules + `tui/app.tcss` | 18 |
| `scripts/bootstrap.sh`, `scripts/build_llama_cpp.sh` | 2 |
| `requirements/*.txt` | 5 |
| `configs/default.yaml`, `pyproject.toml`, `persmodel-console` | 3 |
| `README.md`, `GUIDE.md`, `git-guide.md`, `docs/architecture.html`, `design-system/…/MASTER.md` | 5 |
| `.gitignore` | 1 |

**Total upload: about 500 KB.** A cloner rebuilds the rest (see the last section).

---

## Step 1 — Confirm the `.gitignore` is doing its job

`.gitignore` already exists in the project root. Prove it works *before* you
commit anything. This is the single most important step in this guide.

```bash
cd /mnt/windows/pers-model
for p in data/sources.json data/processed/corpus.jsonl logs/ingest.log models/mine/config.json vendor/llama.cpp/README.md out/adapters .venv; do printf '%-34s ' "$p"; git check-ignore -q "$p" && echo IGNORED || echo '*** NOT IGNORED ***'; done
```

**Every single line must say `IGNORED`.** If any says `NOT IGNORED`, stop and fix
`.gitignore` before going further.

> One trap worth knowing: git treats `#` as a comment **only at the start of a
> line**. `data/   # my notes` is not the pattern `data/` — it is a pattern that
> matches nothing, and it fails *silently*. Never put a comment after a pattern
> on the same line.

---

## Step 2 — Look at the exact file list before committing

A dry run. This stages nothing; it only prints what *would* be added.

```bash
git add -An . | sed "s/^add //;s/'//g" | sort
```

Read the list. You should see **34 files**, all of them source code, configs,
requirements or documentation. If you see anything under `data/`, `logs/`,
`models/`, `out/`, `vendor/` or `.venv/`, go back to Step 1.

Count them:

```bash
git add -An . | wc -l
```

---

## Step 3 — Set your identity for this repository

Already configured on this machine, but confirm it — commits are permanent and
public.

```bash
git config user.name  "jeevansai-k"
git config user.email "kjeevansai21420@gmail.com"
git config --get user.name && git config --get user.email
```

> If you would rather not publish your real email address, GitHub can give you a
> no-reply one. Settings → Emails → "Keep my email address private" shows an
> address like `12345678+jeevansai-k@users.noreply.github.com`. Use that as
> `user.email` instead.

---

## Step 4 — Make the first commit

```bash
git add -A
git status --short
```

`git status --short` lists exactly what is staged. Read it one more time. Then:

```bash
git commit -m "persmodel: offline personal-LLM pipeline (ingest, finetune, GGUF, agent, TUI)"
```

---

## Step 5 — Rename the branch to `main`

The repo is currently on `master`; GitHub defaults to `main`.

```bash
git branch -M main
git branch --show-current
```

Should print `main`.

---

## Step 6 — Check the shell scripts kept their executable bit

This project lives on an `ntfs3` mount, where permissions can behave oddly. If
the bit is lost, anyone who clones the repo gets `Permission denied` from
`./scripts/bootstrap.sh`.

```bash
git ls-files -s scripts/bootstrap.sh scripts/build_llama_cpp.sh persmodel-console
```

All three must start with `100755`. If any shows `100644`, fix it:

```bash
git update-index --chmod=+x scripts/bootstrap.sh scripts/build_llama_cpp.sh persmodel-console
git commit -m "Restore executable bit on scripts"
```

---

## Step 7 — Create the empty repository on GitHub

Do this in your browser — it is your account and your decision.

1. Go to <https://github.com/new>
2. **Repository name:** `persmodel`
3. **Description:** `Local, fully offline personal-LLM pipeline: documents → fine-tuned, quantised, tool-using model.`
4. **Public** or **Private** — your call. Private is the safer default if you are
   at all unsure about what is in the history.
5. **Do not tick** "Add a README", "Add .gitignore", or "Choose a license".
   You already have your own; ticking these creates a conflicting first commit.
6. Click **Create repository**.

---

## Step 8 — Connect and push

Pick **one** of the two. SSH is less friction long-term; HTTPS is easier to set
up the first time.

**SSH** (needs a key already added to your GitHub account):

```bash
git remote add origin git@github.com:jeevansai-k/persmodel.git
```

**HTTPS** (needs a Personal Access Token as the password):

```bash
git remote add origin https://github.com/jeevansai-k/persmodel.git
```

Confirm it took:

```bash
git remote -v
```

Push:

```bash
git push -u origin main
```

> With HTTPS, git asks for a username and password. The password is **not** your
> GitHub password — it is a Personal Access Token. Create one at
> <https://github.com/settings/tokens> with the `repo` scope. Enter it yourself
> when git prompts; never paste a token into a file in this project.

---

## Step 9 — Verify what actually landed

```bash
git ls-tree -r --name-only HEAD | sort
```

This is the authoritative list of what is now on GitHub. Then run these three
checks — each should print **nothing**:

```bash
git ls-tree -r --name-only HEAD | grep -E '^(data|out|logs|models|vendor|\.venv)/'
```
```bash
git ls-tree -r --name-only HEAD | grep -E '\.(gguf|safetensors|bin|pt|pth|ckpt)$'
```
```bash
git log -p --all | grep -nE 'hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}'
```

Silence on all three means the push is clean.

And check the size of what you uploaded:

```bash
git count-objects -vH | grep size-pack
```

Expect a few hundred KB. If it reports megabytes or more, something large slipped
in — see the recovery section below.

---

## Day-to-day, after the first push

```bash
git status --short
git add -A
git commit -m "Describe what changed"
git push
```

`.gitignore` keeps doing its work automatically, so `git add -A` stays safe. Still
glance at `git status --short` each time — it costs two seconds.

---

## If something private got committed

**Before you have pushed** — the simplest case. Undo the commit, keeping your
files exactly as they are:

```bash
git reset --soft HEAD~1
git rm -r --cached data logs
git commit -m "persmodel: offline personal-LLM pipeline"
```

**After you have pushed** — the file is on GitHub's servers and in anyone's
clone. Deleting it in a new commit is **not enough**; it stays in the history.

1. **If it was a credential, rotate it first.** Revoke the token or key at its
   source. Assume it is compromised. Do this before anything else — scrubbing
   history takes minutes, and scrapers are faster than that.
2. Rewrite the history with `git-filter-repo` (the tool GitHub recommends):

```bash
pip install git-filter-repo
```
```bash
git filter-repo --path data --path logs --invert-paths --force
```
```bash
git remote add origin https://github.com/jeevansai-k/persmodel.git
```
```bash
git push --force origin main
```

   (`filter-repo` deliberately drops the remote, which is why it is re-added.)
3. Open a GitHub support request to purge cached views of the old commits, and
   consider making the repository private in the meantime.

The honest summary: recovery is possible but unpleasant. Steps 1 and 2 of this
guide exist so you never need this section.

---

## What a fresh clone has to do

Nothing excluded is lost — all of it is rebuildable. Someone cloning your repo
runs:

```bash
git clone https://github.com/jeevansai-k/persmodel.git
```
```bash
cd persmodel && ./scripts/bootstrap.sh --all && source .venv/bin/activate
```
```bash
./scripts/build_llama_cpp.sh
```
```bash
python -m persmodel.fetch unsloth/Llama-3.2-3B-Instruct
```

That recreates `.venv/`, `vendor/llama.cpp` and `models/`. `data/`, `out/` and
`logs/` are created automatically by the pipeline on first run — they are meant
to be empty in a fresh clone, because they are where *their* private data goes.

Then: `./persmodel-console`
