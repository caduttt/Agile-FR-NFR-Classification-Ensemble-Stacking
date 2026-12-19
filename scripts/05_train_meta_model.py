#!/usr/bin/env python
"""Stage 5 - train the hybrid meta-model (dense -> confidence-aware self-attention -> dropout -> FC -> softmax)
and fit its temperature on the validation set (Sec. 3.6, 3.6.7)."""
from _cli import base_parser, load

from reqstack.pipeline import train_meta

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    model, trainer, history, T = train_meta(load(args))
    print(f"meta-model: {model.num_parameters():,} params | best epoch {trainer.best_epoch} | T = {T:.3f}")
