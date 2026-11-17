#!/usr/bin/env bash
#
# Persmodel installer — creates .venv and installs the dependency groups you need.
#
#   ./scripts/bootstrap.sh                 # core only (ingestion + orchestration)
#   ./scripts/bootstrap.sh --all           # everything
#   ./scripts/bootstrap.sh --tui --train   # pick groups
#
# Groups:  --tui --train --gguf --media --unsloth --flash-attn   (core is implied)
# Options: --cuda cu128|cu126|cu124|cu121|cpu   --venv PATH   --no-venv   --dry-run
#
set -Eeuo pipefail

VENV=".venv"; USE_VENV=1; CUDA_TAG=""; DRY=0
declare -A WANT=([core]=1 [tui]=1 [train]=0 [gguf]=0 [media]=0 [unsloth]=0 [flash]=0)

# ── presentation ────────────────────────────────────────────────────────────
if [[ -t 1 ]] && command -v tput >/dev/null 2>&1 && [[ $(tput colors 2>/dev/null || echo 0) -ge 8 ]]; then
    R=$'\033[0m'; B=$'\033[1m'; D=$'\033[2m'
    VIO=$'\033[38;5;141m'; CYA=$'\033[38;5;80m'; GRN=$'\033[38;5;79m'
    AMB=$'\033[38;5;215m'; RED=$'\033[38;5;210m'; GRY=$'\033[38;5;245m'
else
    R=""; B=""; D=""; VIO=""; CYA=""; GRN=""; AMB=""; RED=""; GRY=""
fi

if printf '█' >/dev/null 2>&1 && [[ "${LANG:-}${LC_ALL:-}" == *[Uu][Tt][Ff]* ]]; then
    FRAMES=(⠋ ⠙ ⠹ ⠸ ⠼ ⠴ ⠦ ⠧ ⠇ ⠏); FULL="█"; EMPTY="·"; OK="✔"; BAD="✘"; ARROW="›"
else
    FRAMES=('-' '\' '|' '/'); FULL="#"; EMPTY="."; OK="ok"; BAD="!!"; ARROW=">"
fi

WIDTH=64
STEP=0; TOTAL=4
declare -a RESULTS=()

rule()  { printf '%s%s%s\n' "$D" "$(printf '─%.0s' $(seq 1 $WIDTH))" "$R"; }
say()   { printf '   %s\n' "$*"; }
note()  { printf '   %s%s%s\n' "$D" "$*" "$R"; }
warn()  { printf '   %s%s %s%s\n' "$AMB" "$BAD" "$*" "$R" >&2; }
die()   { printf '\n   %s%s %s%s\n\n' "$RED" "$BAD" "$*" "$R" >&2; exit 1; }
trap 'die "aborted at line $LINENO (exit $?)"' ERR

# printf's %-*s pads by BYTES; any multi-byte glyph in the text would then
# push the box's right edge out of alignment. Pad by character count instead.
pad() { local s="$1" w="$2" n; n=$(( w - ${#s} )); (( n < 0 )) && n=0; printf '%s%*s' "$s" "$n" ''; }

banner() {
    local line; line="$(printf '─%.0s' $(seq 1 $((WIDTH-4))))"
    printf '\n'
    printf '   %s%s┌%s┐%s\n' "$B" "$VIO" "$line" "$R"
    printf '   %s%s│%s %s %s│%s\n' "$B" "$VIO" "$R" "$(pad 'persmodel · installer' $((WIDTH-6)))" "$VIO" "$R"
    printf '   %s%s│%s %s%s%s %s│%s\n' "$B" "$VIO" "$R" "$D" \
           "$(pad 'local AI pipeline + console' $((WIDTH-6)))" "$R" "$VIO" "$R"
    printf '   %s%s└%s┘%s\n\n' "$B" "$VIO" "$line" "$R"
}

progress() {                       # progress <current> <total>
    local cur=$1 tot=$2 w=$((WIDTH-24)) i filled
    filled=$(( tot > 0 ? cur * w / tot : 0 ))
    printf '   %s[' "$GRY"
    for ((i=0;i<w;i++)); do
        if (( i < filled )); then printf '%s%s' "$VIO" "$FULL"; else printf '%s%s' "$D" "$EMPTY"; fi
    done
    printf '%s] %s%d/%d%s\n' "$GRY" "$B" "$cur" "$tot" "$R"
}

step() {                           # step "Title"
    STEP=$((STEP+1))
    printf '\n   %s%s%s %s%s%s\n' "$VIO" "$ARROW" "$R" "$B" "$1" "$R"
    progress "$((STEP-1))" "$TOTAL"
}

record() { RESULTS+=("$1|$2|$3"); }   # name|status|detail

spin() {                           # spin "label" cmd...
    local label="$1"; shift
    if (( DRY )); then
        printf '   %s%s%s %s %s(dry run)%s\n' "$GRN" "$OK" "$R" "$label" "$D" "$R"
        return 0
    fi
    local out; out="$(mktemp)"
    ( "$@" ) >"$out" 2>&1 &
    local pid=$! i=0 start=$SECONDS rc=0
    if [[ -t 1 ]]; then
        while kill -0 "$pid" 2>/dev/null; do
            printf '\r   %s%s%s %s %s(%ds)%s\033[K' \
                   "$CYA" "${FRAMES[i % ${#FRAMES[@]}]}" "$R" "$label" "$D" "$((SECONDS-start))" "$R"
            i=$((i+1)); sleep 0.12
        done
        printf '\r\033[K'
    else
        printf '   %s … ' "$label"
    fi
    wait "$pid" || rc=$?
    if (( rc == 0 )); then
        printf '   %s%s%s %s %s(%ds)%s\n' "$GRN" "$OK" "$R" "$label" "$D" "$((SECONDS-start))" "$R"
    else
        printf '   %s%s%s %s %s(exit %d)%s\n' "$RED" "$BAD" "$R" "$label" "$D" "$rc" "$R"
        printf '%s' "$D"; tail -n 12 "$out" | sed 's/^/       /'; printf '%s' "$R"
    fi
    rm -f "$out"
    return $rc
}

usage() { sed -n '3,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

# ── arguments ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)        WANT[tui]=1; WANT[train]=1; WANT[gguf]=1; WANT[media]=1; shift ;;
        --tui)        WANT[tui]=1; shift ;;
        --no-tui)     WANT[tui]=0; shift ;;
        --train)      WANT[train]=1; shift ;;
        --gguf)       WANT[gguf]=1;  shift ;;
        --media)      WANT[media]=1; shift ;;
        --unsloth)    WANT[unsloth]=1; WANT[train]=1; shift ;;
        --flash-attn) WANT[flash]=1; WANT[train]=1; shift ;;
        --cuda)       CUDA_TAG="${2:?--cuda needs a tag}"; shift 2 ;;
        --venv)       VENV="${2:?--venv needs a path}"; shift 2 ;;
        --no-venv)    USE_VENV=0; shift ;;
        --dry-run)    DRY=1; shift ;;
        -h|--help)    usage ;;
        *)            die "unknown option: $1  (try --help)" ;;
    esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
for g in tui train gguf media; do [[ "${WANT[$g]}" == 1 ]] && TOTAL=$((TOTAL+1)); done
[[ "${WANT[unsloth]}" == 1 ]] && TOTAL=$((TOTAL+1))
[[ "${WANT[flash]}"   == 1 ]] && TOTAL=$((TOTAL+1))

banner
(( DRY )) && note "dry run — nothing will be installed"
say "${D}project${R}  $PWD"
sel=""; for g in "${!WANT[@]}"; do [[ "${WANT[$g]}" == 1 ]] && sel+="$g "; done
say "${D}groups ${R}  ${sel:-core}"
rule

# ── 1. interpreter ──────────────────────────────────────────────────────────
step "Checking interpreter"
PY_BIN="${PYTHON:-python3}"
command -v "$PY_BIN" >/dev/null 2>&1 || die "python3 not found on PATH"
PY_VER="$("$PY_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PY_VER" in
    3.10|3.11|3.12) say "${GRN}${OK}${R} python $PY_VER"; record "python" ok "$PY_VER" ;;
    3.13)           warn "python $PY_VER — bitsandbytes / llama-cpp-python wheels may lag"
                    record "python" warn "$PY_VER (wheels may lag)" ;;
    *)              die "python $PY_VER is unsupported — use 3.10–3.12" ;;
esac

# ── 2. virtualenv ───────────────────────────────────────────────────────────
step "Preparing environment"
if [[ "$USE_VENV" == 1 ]]; then
    if [[ -d "$VENV" ]]; then
        note "reusing $VENV"
    elif (( DRY )); then
        note "would create $VENV"
    else
        spin "creating virtualenv at $VENV" "$PY_BIN" -m venv "$VENV" \
            || die "venv creation failed — try: sudo apt install python3-venv"
    fi
    if [[ -f "$VENV/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "$VENV/bin/activate"
        PY_BIN="python"
    fi
    record "virtualenv" ok "$VENV"
else
    note "installing into the current interpreter (--no-venv)"
    record "virtualenv" warn "skipped"
fi
PIP=("$PY_BIN" -m pip)
spin "upgrading pip · setuptools · wheel" "${PIP[@]}" install --quiet --upgrade pip setuptools wheel || true

# ── 3. accelerator ──────────────────────────────────────────────────────────
step "Detecting accelerator"
if [[ -z "$CUDA_TAG" ]]; then
    if nvidia-smi -L >/dev/null 2>&1; then
        GPU_COUNT="$(nvidia-smi -L | wc -l)"
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
        GPU_MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
        DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
        MAJOR="${DRIVER%%.*}"
        # Newer cards (RTX 50 series onward) cannot run on older CUDA builds.
        if   (( MAJOR >= 570 )); then CUDA_TAG="cu128"
        elif (( MAJOR >= 560 )); then CUDA_TAG="cu126"
        elif (( MAJOR >= 550 )); then CUDA_TAG="cu124"
        elif (( MAJOR >= 525 )); then CUDA_TAG="cu121"
        else CUDA_TAG="cpu"; warn "driver $DRIVER is old — installing CPU torch"; fi
        say "${GRN}${OK}${R} ${GPU_COUNT} x $GPU_NAME  ${D}${GPU_MEM} MiB · driver $DRIVER${R}"
        say "${D}   torch wheels: $CUDA_TAG${R}"
        record "gpu" ok "$GPU_NAME (${GPU_MEM} MiB)"
    else
        CUDA_TAG="cpu"
        if command -v nvidia-smi >/dev/null 2>&1; then
            warn "NVIDIA driver is installed but not running — reboot, then re-run this. Using CPU torch for now"
        else
            warn "no NVIDIA GPU found — CPU-only install"
        fi
        record "gpu" warn "none detected"
    fi
else
    say "${D}forced: $CUDA_TAG${R}"; record "gpu" ok "forced $CUDA_TAG"
fi

# ── 4. core ─────────────────────────────────────────────────────────────────
step "Installing core"
spin "requirements/core.txt" "${PIP[@]}" install -r requirements/core.txt \
    && record "core" ok "parsers + orchestration" || record "core" fail "see output"

install_torch() {
    if "$PY_BIN" -c 'import torch' 2>/dev/null; then
        note "torch already present: $("$PY_BIN" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
        return 0
    fi
    local idx="https://download.pytorch.org/whl/$CUDA_TAG"
    note "large download (~2.5 GB) — this is the slow part"
    spin "torch ($CUDA_TAG)" "${PIP[@]}" install torch --index-url "$idx"
}

# ── optional groups ─────────────────────────────────────────────────────────
if [[ "${WANT[tui]}" == 1 ]]; then
    step "Installing terminal console"
    spin "requirements/tui.txt" "${PIP[@]}" install -r requirements/tui.txt \
        && record "console" ok "textual" || record "console" fail "see output"
    # Editable install so `persmodel` works from any directory, not just here.
    if spin "persmodel (editable)" "${PIP[@]}" install -e . --no-deps; then
        record "command" ok "persmodel"
    else
        record "command" warn "run with: python -m persmodel"
    fi
fi

if [[ "${WANT[train]}" == 1 ]]; then
    step "Installing training stack"
    install_torch || record "torch" fail "see output"
    spin "requirements/train.txt" "${PIP[@]}" install -r requirements/train.txt \
        && record "train" ok "peft + bitsandbytes" || record "train" fail "see output"
fi

if [[ "${WANT[unsloth]}" == 1 ]]; then
    step "Installing unsloth (optional fast backend)"
    spin "unsloth from git" "${PIP[@]}" install "unsloth @ git+https://github.com/unslothai/unsloth.git" \
        && record "unsloth" ok "fused kernels" \
        || { warn "unsloth failed — the 'hf' backend still works"; record "unsloth" warn "unavailable"; }
fi

if [[ "${WANT[flash]}" == 1 ]]; then
    step "Building FlashAttention-2"
    if command -v nvcc >/dev/null 2>&1; then
        note "compiles from source — 10+ minutes, needs ~16 GB RAM"
        spin "flash-attn" "${PIP[@]}" install flash-attn --no-build-isolation \
            && record "flash-attn" ok "built" \
            || { warn "build failed — sdpa attention still works"; record "flash-attn" warn "unavailable"; }
    else
        warn "nvcc not on PATH — skipping"; record "flash-attn" warn "no nvcc"
    fi
fi

if [[ "${WANT[gguf]}" == 1 ]]; then
    step "Installing GGUF toolchain"
    spin "conversion deps" "${PIP[@]}" install numpy sentencepiece protobuf gguf || true
    if "$PY_BIN" -c 'import llama_cpp' 2>/dev/null; then
        note "llama-cpp-python already present"; record "llama-cpp" ok "present"
    elif command -v nvcc >/dev/null 2>&1; then
        note "building with CUDA offload — several minutes"
        if CMAKE_ARGS="-DGGML_CUDA=on" spin "llama-cpp-python (CUDA)" \
               "${PIP[@]}" install llama-cpp-python --no-cache-dir; then
            record "llama-cpp" ok "CUDA"
        else
            warn "CUDA build failed — falling back to CPU"
            spin "llama-cpp-python (CPU)" "${PIP[@]}" install llama-cpp-python --no-cache-dir \
                && record "llama-cpp" warn "CPU only" || record "llama-cpp" fail "see output"
        fi
    else
        spin "llama-cpp-python (CPU)" "${PIP[@]}" install llama-cpp-python --no-cache-dir \
            && record "llama-cpp" warn "CPU only" || record "llama-cpp" fail "see output"
    fi
fi

if [[ "${WANT[media]}" == 1 ]]; then
    step "Installing media stack"
    install_torch || record "torch" fail "see output"
    spin "requirements/media.txt" "${PIP[@]}" install -r requirements/media.txt \
        && record "media" ok "diffusers" || record "media" fail "see output"
fi

# ── verification ────────────────────────────────────────────────────────────
STEP=$TOTAL
printf '\n'; progress "$TOTAL" "$TOTAL"
printf '\n   %s%s%s %sVerifying%s\n\n' "$VIO" "$ARROW" "$R" "$B" "$R"

if (( DRY )); then
    note "dry run — skipping import verification"
else
    "$PY_BIN" - <<'PYEOF'
import importlib.util as u, os, sys
C = {"ok":"\033[38;5;79m","warn":"\033[38;5;215m","bad":"\033[38;5;210m",
     "d":"\033[2m","r":"\033[0m"}
if not sys.stdout.isatty(): C = {k:"" for k in C}
groups = {
    "core":  ["rich","yaml","fitz","pypdf","docx","ebooklib","bs4","transformers"],
    "tui":   ["textual","rich"],
    "train": ["torch","peft","accelerate","bitsandbytes"],
    "gguf":  ["llama_cpp","gguf","numpy"],
    "media": ["diffusers","PIL","imageio"],
}
for name, mods in groups.items():
    found = [m for m in mods if u.find_spec(m)]
    if not found:
        continue
    missing = [m for m in mods if m not in found]
    tone = C["ok"] if not missing else C["warn"]
    mark = "✔" if not missing else "•"
    detail = "complete" if not missing else "missing: " + ", ".join(missing)
    print(f"     {tone}{mark}{C['r']} {name:<7} {C['d']}{len(found)}/{len(mods)}  {detail}{C['r']}")
try:
    import torch
    cuda = torch.cuda.is_available()
    tone = C["ok"] if cuda else C["warn"]
    print(f"     {tone}✔{C['r']} torch   {C['d']}{torch.__version__} · cuda={cuda} ({torch.version.cuda}){C['r']}")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"     {C['ok']}✔{C['r']} gpu     {C['d']}{p.name} · {p.total_memory/2**30:.1f} GB · sm_{p.major}{p.minor}{C['r']}")
except ImportError:
    pass
PYEOF
fi

# ── summary ─────────────────────────────────────────────────────────────────
printf '\n'; rule
printf '   %sSUMMARY%s\n\n' "$B" "$R"
for entry in "${RESULTS[@]}"; do
    IFS='|' read -r name status detail <<<"$entry"
    case "$status" in
        ok)   printf '     %s%s%s %-12s %s%s%s\n' "$GRN" "$OK"  "$R" "$name" "$D" "$detail" "$R" ;;
        warn) printf '     %s%s%s %-12s %s%s%s\n' "$AMB" "•"    "$R" "$name" "$D" "$detail" "$R" ;;
        *)    printf '     %s%s%s %-12s %s%s%s\n' "$RED" "$BAD" "$R" "$name" "$D" "$detail" "$R" ;;
    esac
done
rule

printf '\n   %sNext%s\n' "$B" "$R"
[[ "$USE_VENV" == 1 ]] && printf '     %s$%s source %s/bin/activate\n' "$D" "$R" "$VENV"
printf '     %s$%s python -m persmodel              %s# launch the console%s\n' "$D" "$R" "$D" "$R"
printf '     %s$%s cat GUIDE.md                     %s# step-by-step walkthrough%s\n\n' "$D" "$R" "$D" "$R"
