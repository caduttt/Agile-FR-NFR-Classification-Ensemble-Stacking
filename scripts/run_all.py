#!/usr/bin/env python
"""Run every stage in order with one config.

    python scripts/run_all.py --config configs/smoke.yaml          # ~minutes on CPU, synthetic data
    python scripts/run_all.py --config configs/default.yaml        # full reproduction (GPU)
"""
import time

from _cli import base_parser, load

from reqstack import pipeline as P
from reqstack.utils.logging import get_logger

STAGES = ["prepare", "augment", "base", "features", "meta", "evaluate", "ablation", "classical", "augstudy"]

if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--stages", nargs="*", default=STAGES[:-1], choices=STAGES,
                   help="stages to run (default: all except the costly augmentation study)")
    args = p.parse_args()
    cfg = load(args)
    log = get_logger("reqstack.run_all")
    t0 = time.time()
    actions = {
        "prepare": lambda: P.prepare_data(cfg),
        "augment": lambda: P.augment(cfg),
        "base": lambda: P.train_base_models(cfg),
        "features": lambda: P.build_meta_features(cfg),
        "meta": lambda: P.train_meta(cfg),
        "evaluate": lambda: P.evaluate(cfg),
        "ablation": lambda: P.run_ablation(cfg),
        "classical": lambda: P.run_classical_baselines(cfg),
        "augstudy": lambda: P.augmentation_study(cfg, cfg.get("augmentation_study", {}).get("model", "deberta")),
    }
    for s in STAGES:
        if s in args.stages:
            log.info(">>> stage: %s", s)
            actions[s]()
    log.info("done in %.1f min - results in %s/%s", (time.time() - t0) / 60, cfg.paths.output_dir, cfg.experiment_name)
