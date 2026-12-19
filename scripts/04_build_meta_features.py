#!/usr/bin/env python
"""Stage 4 - concatenate base-model probability vectors into stacking features S_i in R^{1x4C} (Eqs. 10-11)."""
from _cli import base_parser, load

from reqstack.pipeline import build_meta_features

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    build_meta_features(load(args))
