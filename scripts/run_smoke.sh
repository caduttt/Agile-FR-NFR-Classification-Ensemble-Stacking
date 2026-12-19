#!/usr/bin/env bash
# Offline end-to-end check on CPU (synthetic data, tiny random backbones). ~5-10 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_all.py --config configs/smoke.yaml --stages prepare augment base features meta evaluate ablation classical augstudy
