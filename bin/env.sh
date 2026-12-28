# Sourced by the scripts beside it: which Python runs the app, and how much of the computer it may take.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PY="${CASEOCR_PYTHON:-$_root/.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
[ -x "$PY" ] || { echo "No Python at $PY. See README.md, 'Try it'."; exit 1; }
