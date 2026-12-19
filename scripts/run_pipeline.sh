#!/usr/bin/env bash
# Full reproduction of the paper (GPU). Usage: bash scripts/run_pipeline.sh [config]
set -euo pipefail
CFG=${1:-configs/default.yaml}
cd "$(dirname "$0")/.."

python scripts/01_prepare_data.py       --config "$CFG"
python scripts/02_augment_data.py       --config "$CFG"
python scripts/03_train_base_models.py  --config "$CFG"
python scripts/04_build_meta_features.py --config "$CFG"
python scripts/05_train_meta_model.py   --config "$CFG"
python scripts/06_evaluate.py           --config "$CFG"

# 'Without augmentation' ablation row needs base models trained on the non-augmented split
python scripts/02_augment_data.py       --config configs/experiments/no_augmentation.yaml
python scripts/03_train_base_models.py  --config configs/experiments/no_augmentation.yaml

python scripts/07_ablation_study.py     --config "$CFG"
python scripts/08_classical_baselines.py --config "$CFG"
python scripts/09_augmentation_study.py --config "$CFG"
echo "Results: outputs/run_default/results  |  Figures: outputs/run_default/figures"
