#!/usr/bin/env bash
# Creates the local environment in .venv with the exact versions from requirements.lock.txt.
# Usage: bash scripts/setup_env.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# ~/.bashrc sources ROS, whose PYTHONPATH would leak other packages into this project.
unset PYTHONPATH

python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install --no-deps -e .

if ! grep -q 'unset PYTHONPATH' .venv/bin/activate; then
    printf '\n# Hide ROS packages from this project\nunset PYTHONPATH\n' >> .venv/bin/activate
fi

.venv/bin/pip check
echo
echo "Ready. Activate with: source .venv/bin/activate"
