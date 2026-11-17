#!/usr/bin/env bash
#
# Standalone llama.cpp bootstrap: clone -> configure -> compile -> verify.
#
# The Python stage (`python -m persmodel.gguf`) does this automatically; this
# script exists for CI, containers, and "just build the C++ side" workflows.
#
#   ./scripts/build_llama_cpp.sh [-d vendor/llama.cpp] [-j 8] [--cpu] [--rebuild] [--ref b4XXX]
#
set -Eeuo pipefail

REPO_URL="https://github.com/ggml-org/llama.cpp.git"
DEST="vendor/llama.cpp"
JOBS="$(( $(nproc 2>/dev/null || echo 4) / 2 ))"   # half: all cores overheat a laptop
if (( JOBS < 1 )); then JOBS=1; fi
USE_CUDA="auto"
REBUILD=0
GIT_REF=""

C_RESET=$'\033[0m'; C_BLUE=$'\033[1;34m'; C_GREEN=$'\033[1;32m'
C_YELLOW=$'\033[1;33m'; C_RED=$'\033[1;31m'; C_DIM=$'\033[2m'

log()  { printf '%s==>%s %s\n' "$C_BLUE"  "$C_RESET" "$*"; }
ok()   { printf '%s  ok%s %s\n' "$C_GREEN" "$C_RESET" "$*"; }
warn() { printf '%swarn%s %s\n' "$C_YELLOW" "$C_RESET" "$*" >&2; }
die()  { printf '%sfail%s %s\n' "$C_RED" "$C_RESET" "$*" >&2; exit 1; }

trap 'die "aborted at line $LINENO (exit $?)"' ERR

usage() {
    sed -n '3,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dir)     DEST="${2:?--dir needs a path}"; shift 2 ;;
        -j|--jobs)    JOBS="${2:?--jobs needs a number}"; shift 2 ;;
        --ref)        GIT_REF="${2:?--ref needs a tag/commit}"; shift 2 ;;
        --cuda)       USE_CUDA=1; shift ;;
        --cpu)        USE_CUDA=0; shift ;;
        --rebuild)    REBUILD=1; shift ;;
        -h|--help)    usage ;;
        *)            die "unknown option: $1 (try --help)" ;;
    esac
done

# ---------------------------------------------------------------- toolchain --
for tool in git cmake; do
    command -v "$tool" >/dev/null 2>&1 || die "missing '$tool' (sudo apt install git cmake build-essential)"
done
if ! command -v cc >/dev/null 2>&1 && ! command -v gcc >/dev/null 2>&1; then
    die "no C compiler found (sudo apt install build-essential)"
fi

if [[ "$USE_CUDA" == "auto" ]]; then
    if command -v nvcc >/dev/null 2>&1; then USE_CUDA=1; else USE_CUDA=0; fi
fi
if [[ "$USE_CUDA" == 1 ]]; then
    command -v nvcc >/dev/null 2>&1 || die "--cuda requested but nvcc is not on PATH"
    ok "CUDA toolkit: $(nvcc --version | tail -1 | tr -s ' ')"
else
    warn "building CPU-only (no nvcc, or --cpu given)"
fi

# ------------------------------------------------------------------- clone ---
if [[ -d "$DEST/.git" ]]; then
    log "updating existing checkout at $DEST"
    git -C "$DEST" fetch --depth 200 origin --quiet || warn "fetch failed; using the local checkout"
    if [[ -z "$GIT_REF" ]]; then
        git -C "$DEST" pull --ff-only --quiet || warn "fast-forward pull failed; keeping local HEAD"
    fi
else
    log "cloning llama.cpp into $DEST"
    mkdir -p "$(dirname "$DEST")"
    if [[ -n "$GIT_REF" ]]; then
        git clone --depth 200 "$REPO_URL" "$DEST"
    else
        git clone --depth 1 "$REPO_URL" "$DEST"
    fi
fi
if [[ -n "$GIT_REF" ]]; then
    log "checking out $GIT_REF"
    git -C "$DEST" checkout --quiet "$GIT_REF"
fi
ok "llama.cpp @ $(git -C "$DEST" rev-parse --short HEAD)"

# ----------------------------------------------------------------- compile ---
BUILD_DIR="$DEST/build"
if [[ "$REBUILD" == 1 && -d "$BUILD_DIR" ]]; then
    log "removing previous build directory"
    rm -rf "$BUILD_DIR"
fi

CMAKE_FLAGS=(
    -B "$BUILD_DIR" -S "$DEST"
    -DCMAKE_BUILD_TYPE=Release
    -DLLAMA_CURL=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_SERVER=ON
)
if [[ "$USE_CUDA" == 1 ]]; then
    CMAKE_FLAGS+=(-DGGML_CUDA=ON -DGGML_CUDA_F16=ON)
else
    CMAKE_FLAGS+=(-DGGML_NATIVE=ON)
fi

log "configuring (cmake)"
cmake "${CMAKE_FLAGS[@]}" > "$BUILD_DIR.configure.log" 2>&1 \
    || { cat "$BUILD_DIR.configure.log"; die "cmake configure failed"; }
ok "configured -> $BUILD_DIR"

log "compiling with $JOBS job(s) - first build takes several minutes"
# Collapse the build spam into a single in-place progress line.
set +e
cmake --build "$BUILD_DIR" --config Release -j "$JOBS" 2>&1 | while IFS= read -r line; do
    case "$line" in
        \[*%\]*)  printf '\r%s  %s%s\033[K' "$C_DIM" "${line:0:110}" "$C_RESET" ;;
        *error:*) printf '\n%s%s%s\n' "$C_RED" "$line" "$C_RESET" ;;
        *Error*)  printf '\n%s%s%s\n' "$C_RED" "$line" "$C_RESET" ;;
    esac
done
build_rc=${PIPESTATUS[0]}
set -e
printf '\n'
[[ "$build_rc" -eq 0 ]] || die "compilation failed (exit $build_rc)"

# ------------------------------------------------------------------ verify ---
BIN_DIR="$BUILD_DIR/bin"
[[ -d "$BIN_DIR" ]] || BIN_DIR="$BUILD_DIR"

missing=()
for bin in llama-quantize llama-cli llama-imatrix; do
    if [[ -x "$BIN_DIR/$bin" ]]; then
        ok "$(printf '%-16s' "$bin") $BIN_DIR/$bin"
    else
        missing+=("$bin")
    fi
done
if (( ${#missing[@]} )); then warn "not built: ${missing[*]}"; fi

CONVERT=""
for candidate in convert_hf_to_gguf.py convert-hf-to-gguf.py; do
    [[ -f "$DEST/$candidate" ]] && CONVERT="$DEST/$candidate" && break
done
if [[ -n "$CONVERT" ]]; then
    ok "converter        $CONVERT"
else
    warn "conversion script not found in $DEST"
fi

cat <<EOF

${C_GREEN}llama.cpp is ready.${C_RESET}

  binaries   $BIN_DIR
  converter  ${CONVERT:-<missing>}

Next:
  ${C_DIM}python -m persmodel.gguf --model <merged-hf-dir> --quant Q4_K_M --no-build${C_RESET}
  ${C_DIM}$BIN_DIR/llama-cli -m out/gguf/model-Q4_K_M.gguf -ngl 99 -cnv${C_RESET}
EOF
