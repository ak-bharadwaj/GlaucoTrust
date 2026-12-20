#!/usr/bin/env bash
# Explicit Python 3.12 execution wrapper for GlaucoTrust on Kaggle.
# Fails immediately if the isolated Python 3.12 venv is missing or if the
# resolved interpreter is not Python 3.12 inside that venv.

set -euo pipefail

VENV_DIR="${GLAUCOTRUST_VENV_DIR:-/opt/glaucotrust-py312}"
VENV_PY="${VENV_DIR}/bin/python"

if [ ! -x "${VENV_PY}" ]; then
    echo "ERROR: Isolated Python 3.12 interpreter not found at ${VENV_PY}." >&2
    echo "       Run env/kaggle/setup_py312_env.sh first. Refusing to fall back to system Python." >&2
    exit 1
fi

"${VENV_PY}" -c '
import os, sys
expected_prefix = os.path.realpath(os.environ.get("GLAUCOTRUST_VENV_DIR", "/opt/glaucotrust-py312"))
actual_prefix = os.path.realpath(sys.prefix)
if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"ERROR: Expected Python 3.12.x, got {sys.version} ({sys.executable})")
if actual_prefix != expected_prefix:
    raise SystemExit(f"ERROR: Expected prefix {expected_prefix}, got {actual_prefix}")
'

exec "${VENV_PY}" "$@"
