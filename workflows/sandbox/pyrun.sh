#!/bin/bash
# Sandboxed Python "code interpreter" for tree-solver agents.
#  - network: fully denied (macOS sandbox-exec), incl. localhost proxies
#  - reads of judge-only material (runs/*/_judge, data/) denied
#  - wall-clock limit per call (default 300 s, override with PYRUN_TIMEOUT)
# Usage: pyrun.sh path/to/script.py [args...]    or    pyrun.sh -c "python code"
# Python: $REPO/.venv/bin/python (uv venv) unless AGENT_PY points elsewhere.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${AGENT_PY:-$REPO/.venv/bin/python}"
LIMIT="${PYRUN_TIMEOUT:-300}"
PROFILE="(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath \"$REPO/data\"))
(deny file-read* (regex #\"^$REPO/runs/[^/]+/_judge\"))
(deny file-write* (regex #\"^$REPO/runs/[^/]+/_judge\"))"
exec perl -e 'alarm shift; exec @ARGV or die "exec failed: $!"' "$LIMIT" \
  /usr/bin/sandbox-exec -p "$PROFILE" "$PY" "$@"
