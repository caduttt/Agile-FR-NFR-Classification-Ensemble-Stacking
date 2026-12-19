#!/usr/bin/env python
"""Stage 1 - dataset inspection, cleaning, case normalisation, label encoding, stratified 70/15/15 split (Fig. 1)."""
from _cli import base_parser, load

from reqstack.pipeline import prepare_data

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    prepare_data(load(args))
