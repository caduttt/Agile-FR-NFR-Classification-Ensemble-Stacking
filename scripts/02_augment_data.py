#!/usr/bin/env python
"""Stage 2 - class-aware augmentation of minority NFR classes in the training split (Fig. 2, Table 9)."""
from _cli import base_parser, load

from reqstack.pipeline import augment

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    augment(load(args))
