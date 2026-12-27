#!/bin/sh
# Does this machine's llama.cpp answer correctly? For Linux and macOS, as one line:
#   curl -fsSL https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.sh | sh
# Options go after `sh -s --`, for example:  ... | sh -s -- --quick --llama-server /path/to/llama-server
# Everything it fetches or writes goes into one folder, ~/.cache/testnzort; delete that folder to undo it.
# It needs curl, tar and gzip. It changes no PATH, no shell file and nothing that is installed.
#   TESTNZORT_CACHE  another folder instead of ~/.cache/testnzort
#   TESTNZORT_FROM   a local clone to run instead of the pinned commit
set -eu

main() {
  commit=7dbed6984bd7b54203eac0bd5d4f9402bf06d3db
  uv_version=0.14.0
  installer_sha=1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3
  # the uv program itself in that release: Linux x64 and arm64 (glibc, musl), macOS arm64 and x64
  uv_shas="e930174cfb1365088be3adfe0c11fc34bf7416696210a38d696fc028c9b0d001
    fa0da7c0e457a274625d0b25a6d843287049f9354434196ded3b863323ce50c5
    1c81ecede7d5ccfe2fe9bb7d1b768582f25d02090fe56ac93e519828d1710c04
    f69a9cec30bd34806278ee798c4a4c7293b910d72b481e459301b4262998c3b2
    3442c0f9e86bdf9bbbe8f8d4cabf52162716644c322886ef75235bc216882f6a
    f4a05091babd76679eadf6c83b51aab487f28af7a9f8e2e54fa4cb0ba1f6b51a"

  TESTNZORT_CACHE="${TESTNZORT_CACHE:-$HOME/.cache/testnzort}"
  mkdir -p "$TESTNZORT_CACHE"
  TESTNZORT_CACHE="$(cd "$TESTNZORT_CACHE" && pwd)"
  export TESTNZORT_CACHE
  tools="$TESTNZORT_CACHE/uv-$uv_version"
  uv="$tools/uv"

  if [ ! -x "$uv" ]; then
    echo "Fetching uv $uv_version, which brings its own Python, into $tools"
    mkdir -p "$tools"
    curl -fsSL --retry 3 -o "$tools/installer.sh" "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-installer.sh"
    [ "$(sha256 "$tools/installer.sh")" = "$installer_sha" ] || stop "the uv installer is not the pinned file; it was not run"
    # UV_UNMANAGED_INSTALL: into this folder, without touching PATH or shell files
    env -u UV_INSTALL_DIR -u CARGO_DIST_FORCE_INSTALL_DIR UV_UNMANAGED_INSTALL="$tools" sh "$tools/installer.sh" -q </dev/null ||
      stop "uv could not be installed"
  fi
  got="$(sha256 "$uv")"
  case " $(echo $uv_shas) " in
    *" $got "*) ;;
    *) stop "$uv is not the pinned uv $uv_version (SHA-256 $got); it was not run. Delete that file and try again" ;;
  esac

  from="${TESTNZORT_FROM:-testnzort @ https://github.com/trestoncuzzort/testnzort/archive/$commit.tar.gz}"
  export UV_CACHE_DIR="$tools/cache" UV_PYTHON_INSTALL_DIR="$tools/python" UV_TOOL_DIR="$tools/tools" UV_NO_CONFIG=1
  # the date keeps the Python packages at the versions this was tried with
  exec "$uv" tool run --quiet --managed-python --python 3.12 --exclude-newer 2026-12-26T00:00:00Z \
    ${TESTNZORT_FROM:+--reinstall-package testnzort} --from "$from" testnzort selftest "$@" </dev/null
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d ' ' -f 1
  else shasum -a 256 "$1" | cut -d ' ' -f 1; fi
}

stop() {
  echo "selftest.sh: $1" >&2
  exit 1
}

main "$@"       # last, so that a download cut short runs nothing
