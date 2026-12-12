#!/usr/bin/env bash
# Environment setup for reproducing the shuffle-model frequency-estimation artifact.
# Safe to re-run. Must be run from the repo root, with artifact/ already populated.
set -euo pipefail

if [ ! -d "artifact" ]; then
  echo "ERROR: artifact/ not found. Copy the usenixsec2026-1832-artifact contents there first." >&2
  exit 1
fi

sudo apt update
sudo apt install -y python3.12-venv

rm -rf venv
python3 -m venv venv
source venv/bin/activate

pip install -r artifact/requirements.txt

echo "Setup complete. Activate with: source venv/bin/activate"
echo "Then: cd artifact && python reproduce/table2.py --quick"
