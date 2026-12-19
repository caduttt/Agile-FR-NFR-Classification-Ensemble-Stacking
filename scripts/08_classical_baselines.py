#!/usr/bin/env python
"""Stage 8 - TF-IDF + LR / SVM / NB / RF / DT / kNN / voting / stacking baselines vs. transformer models."""
from _cli import base_parser, load

from reqstack.pipeline import run_classical_baselines

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--no-augmented", action="store_true", help="train on the original (non-augmented) split")
    args = p.parse_args()
    run_classical_baselines(load(args), use_augmented=not args.no_augmented)
