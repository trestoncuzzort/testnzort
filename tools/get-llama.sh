#!/usr/bin/env bash
# Download one of llama.cpp's own release builds (Linux x64, CPU) into .cache/llama-TAG and print the path of
# its llama-server. usage: tools/get-llama.sh TAG [SHA256 of the archive]
set -euo pipefail
tag="${1:?usage: tools/get-llama.sh TAG [SHA256]}"
want="${2:-}"
dest="$(cd "$(dirname "$0")/.." && pwd)/.cache"
mkdir -p "$dest"
base="https://github.com/ggml-org/llama.cpp/releases/download/$tag/llama-$tag-bin-ubuntu-x64"
file="$dest/llama-$tag-bin-ubuntu-x64"
if [ ! -f "$file.tar.gz" ] && [ ! -f "$file.zip" ]; then
  part="$file.part.$$"
  if curl -fsSL --retry 3 -o "$part" "$base.tar.gz" 2>/dev/null; then mv "$part" "$file.tar.gz"
  elif curl -fsSL --retry 3 -o "$part" "$base.zip"; then mv "$part" "$file.zip"
  else echo "llama.cpp has no Linux x64 release archive for $tag" >&2; exit 1; fi
fi
if [ -f "$file.tar.gz" ]; then archive="$file.tar.gz"; else archive="$file.zip"; fi
if [ -n "$want" ]; then echo "$want  $archive" | sha256sum -c - >&2; fi
mkdir -p "$dest/llama-$tag"
case "$archive" in
  *.tar.gz) tar -xzf "$archive" -C "$dest/llama-$tag" --strip-components=1 ;;
  *.zip) unzip -q -o "$archive" -d "$dest/llama-$tag" ;;
esac
find "$dest/llama-$tag" -name llama-server -type f | head -1
