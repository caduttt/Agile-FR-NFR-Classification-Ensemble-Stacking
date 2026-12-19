#!/usr/bin/env python
"""Classify new user stories with a trained run.

Examples
    python scripts/10_predict.py --run outputs/run_default --text "As a user, I want the page to load in 2 seconds."
    python scripts/10_predict.py --run outputs/run_default --input backlog.csv --output backlog_labeled.csv
"""
import argparse
import json

import _cli  # noqa: F401  (sets sys.path)
import pandas as pd

from reqstack.inference.predictor import ReqStackPredictor

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run directory produced by the training pipeline")
    p.add_argument("--text", nargs="*", help="one or more requirement texts")
    p.add_argument("--input", help="CSV with a 'text' column")
    p.add_argument("--output", help="where to write the labelled CSV")
    p.add_argument("--threshold", type=float, default=0.60, help="confidence below which predictions are flagged for review")
    args = p.parse_args()

    predictor = ReqStackPredictor.from_run_dir(args.run, review_threshold=args.threshold)
    if args.text:
        for pred in predictor.predict(args.text):
            print(json.dumps(pred.to_dict(), indent=2))
    if args.input:
        df = pd.read_csv(args.input)
        preds = predictor.predict(df["text"].astype(str).tolist())
        df["pred_label"] = [x.label for x in preds]
        df["pred_category"] = [x.category for x in preds]
        df["confidence"] = [x.confidence for x in preds]
        df["needs_review"] = [x.needs_review for x in preds]
        out = args.output or args.input.replace(".csv", "_classified.csv")
        df.to_csv(out, index=False)
        print(f"wrote {out}  ({int(df.needs_review.sum())} of {len(df)} flagged for review)")
