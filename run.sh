#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Create the Python 3.12 virtual environment first. See README.md.' >&2
    exit 1
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ -n "${DISPLAY:-}" ]]; then export PYGLFW_LIBRARY_VARIANT="${PYGLFW_LIBRARY_VARIANT:-x11}"; fi
exec .venv/bin/python arm.py "$@"
