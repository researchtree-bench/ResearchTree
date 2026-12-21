#!/bin/bash
# Sandboxed Python "code interpreter" for tree-solver agents on Linux (bubblewrap). Same contract as pyrun.sh (macOS):
#  - network: fully denied (bubblewrap --unshare-net; no loopback either)
#  - filesystem: the repo is mounted read-only except the calling node directory (RUN_DIR/nodes/<slug>), which is read-write;
#    runs/*/_judge and data/ are not mounted at all, so judge material and the reference solutions are invisible
#  - wall-clock limit per call (default 300 s, override with PYRUN_TIMEOUT)
# Usage: pyrun_linux.sh path/to/script.py [args...]    or    pyrun_linux.sh -c "python code"
# The node directory is inferred from the script path (…/nodes/<slug>/work/x.py) or from $PYRUN_NODE_DIR for -c calls.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${AGENT_PY:-$REPO/.venv/bin/python}"
VENV="$(dirname "$(dirname "$PY")")"
# uv-managed interpreters live outside the venv (~/.local/share/uv/python/<version>/, reached through an unversioned symlink dir);
# mount the uv python root read-only so both the symlink and its target resolve inside the sandbox
PYROOT="$(dirname "$(dirname "$(dirname "$(readlink -f "$PY")")")")"
LIMIT="${PYRUN_TIMEOUT:-300}"
NODE_DIR="${PYRUN_NODE_DIR:-}"
if [ -z "$NODE_DIR" ] && [ "${1:-}" != "-c" ] && [ -n "${1:-}" ]; then
  case "$(cd "$(dirname "$1")" 2>/dev/null && pwd)" in
    */nodes/*/work|*/nodes/*) NODE_DIR="$(cd "$(dirname "$1")" && pwd)"; NODE_DIR="${NODE_DIR%/work}";;
  esac
fi
[ -z "$NODE_DIR" ] && { echo "pyrun_linux.sh: cannot infer the node directory; set PYRUN_NODE_DIR" >&2; exit 2; }
mkdir -p "$NODE_DIR/work"
exec timeout --signal=KILL "$LIMIT" bwrap \
  --unshare-all --die-with-parent --new-session \
  --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /lib64 /lib64 --ro-bind /bin /bin --ro-bind /sbin /sbin --ro-bind /etc /etc \
  --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind "$VENV" "$VENV" --ro-bind "$PYROOT" "$PYROOT" \
  --ro-bind "$REPO/workflows" "$REPO/workflows" \
  --bind "$NODE_DIR" "$NODE_DIR" \
  --chdir "$NODE_DIR/work" \
  --setenv HOME "$NODE_DIR/work" --setenv PYTHONDONTWRITEBYTECODE 1 --setenv MPLBACKEND Agg \
  "$PY" "$@"
