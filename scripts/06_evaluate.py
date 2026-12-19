#!/usr/bin/env python
"""Stage 6 - Table 10, Table 11, Fig. 5, Fig. 6, fusion comparison, significance tests, attention analysis."""
from _cli import base_parser, load

from reqstack.pipeline import evaluate

if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    evaluate(load(args))
