#!/usr/bin/env python
"""Stage 3 - fine-tune BERT / DeBERTa / T5 / ELECTRA and store out-of-fold, validation and test probabilities.

Examples
    python scripts/03_train_base_models.py                       # all four models
    python scripts/03_train_base_models.py --models deberta t5   # a subset (e.g. one per GPU job)
"""
from _cli import base_parser, load

from reqstack.pipeline import train_base_models

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--models", nargs="*", default=None, help="subset of base models to train")
    p.add_argument("--force", action="store_true", help="retrain even if outputs exist")
    args = p.parse_args()
    train_base_models(load(args), args.models, args.force)
