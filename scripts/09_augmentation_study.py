#!/usr/bin/env python
"""Stage 9 - impact of data augmentation (Fig. 4): one base learner trained under progressively richer
augmentation pipelines; reports macro-F1 and minority-NFR recall on the untouched test set."""
from _cli import base_parser, load

from reqstack.pipeline import augmentation_study

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--model", default=None, help="base learner to use (default: config augmentation_study.model)")
    args = p.parse_args()
    cfg = load(args)
    augmentation_study(cfg, args.model or cfg.get("augmentation_study", {}).get("model", "deberta"))
