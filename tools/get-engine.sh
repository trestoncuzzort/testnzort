#!/usr/bin/env bash
# Install one engine at a pinned version for Linux x64 without a graphics card.
#   bash tools/get-engine.sh ollama|llama-cpp-python|mistralrs|vllm
# It goes to .cache/engines/NAME (or $TESTNZORT_CACHE/engines/NAME). The last two lines printed are
#   binary=PATH    what tools/run_engine.py takes as --binary
#   version=X
# The versions are those of the results in docs/findings.md. Change version and hash together.
set -euo pipefail
name=${1:?usage: get-engine.sh ollama|llama-cpp-python|mistralrs|vllm}
dir=${TESTNZORT_CACHE:-$PWD/.cache}/engines/$name
mkdir -p "$dir"
get() { # url sha256 file
  [ -f "$3" ] && echo "$2  $3" | sha256sum -c --quiet 2>/dev/null && return
  curl -fsSL --retry 3 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet
}
case $name in
  ollama)
    version=0.40.25
    get "https://github.com/ollama/ollama/releases/download/v$version/ollama-linux-amd64.tar.zst" 48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99 "$dir/ollama.tar.zst"
    tar --zstd -xf "$dir/ollama.tar.zst" -C "$dir" --exclude='*cuda*' --exclude='*vulkan*'       # the CPU libraries are enough
    binary=$dir/bin/ollama ;;
  mistralrs)
    version=0.9.5
    get "https://github.com/EricLBuehler/mistral.rs/releases/download/v$version/mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz" 9b542da90b6541abd599ff275e3246fa6e144885bdcd67d1f0aefdba1729f7b5 "$dir/mistralrs.tar.gz"
    tar -xzf "$dir/mistralrs.tar.gz" -C "$dir"
    binary=$dir/mistralrs ;;
  llama-cpp-python)
    version=0.3.38
    python3 -m venv "$dir/venv"
    # the CPU wheel, with the hash given by the project's index https://abetlen.github.io/llama-cpp-python/whl/cpu
    "$dir/venv/bin/pip" install -q \
      "llama-cpp-python[server] @ https://github.com/abetlen/llama-cpp-python/releases/download/v$version/llama_cpp_python-$version-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=9a27213ff2b65614f3a25d87cf1721829588ed475650e84ded16a8dedb033426"
    binary=$dir/venv/bin/python ;;
  vllm)                      # https://docs.vllm.ai/en/stable/getting_started/installation/cpu.html
    version=0.35.0
    python3 -m venv "$dir/venv"
    "$dir/venv/bin/pip" install -q --extra-index-url https://download.pytorch.org/whl/cpu \
      "vllm @ https://github.com/vllm-project/vllm/releases/download/v$version/vllm-$version%2Bcpu-cp38-abi3-manylinux_2_39_x86_64.whl#sha256=e4f71bdf01b433772c7b10f7bc4134e47ffba5f0ebe6a5eb6e9b39a3f5e0cc56"
    binary=$dir/venv/bin/vllm ;;
  *) echo "unknown engine: $name" >&2; exit 2 ;;
esac
[ -x "$binary" ] || { echo "$binary is missing" >&2; exit 1; }
echo "binary=$binary"
echo "version=$version"
