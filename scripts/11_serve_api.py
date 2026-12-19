#!/usr/bin/env python
"""Serve a trained run as a REST API (FastAPI + uvicorn)."""
import argparse
import os

import _cli  # noqa: F401

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="outputs/run_default")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--threshold", type=float, default=0.60)
    args = p.parse_args()
    os.environ["REQSTACK_RUN_DIR"] = args.run
    os.environ["REQSTACK_REVIEW_THRESHOLD"] = str(args.threshold)
    import uvicorn

    uvicorn.run("reqstack.api.app:app", host=args.host, port=args.port)
