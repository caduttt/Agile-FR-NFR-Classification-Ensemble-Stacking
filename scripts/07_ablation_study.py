#!/usr/bin/env python
"""Stage 7 - ablation study (Table 12): drop each base model, the self-attention layer, the confidence-aware
fusion, augmentation; compare with simple average fusion.

For the 'Without augmentation' row, first run the whole pipeline with
configs/experiments/no_augmentation.yaml (stages 2-3), then run this script with the default config.
"""
from _cli import base_parser, load

from reqstack.pipeline import run_ablation

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    args = p.parse_args()
    run_ablation(load(args), args.seeds)
