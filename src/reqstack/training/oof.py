"""Leakage-free generation of level-1 training data (Sec. 3.5, 3.7; Table 8 stages 2-4).

Stacked generalisation (Wolpert, 1992) requires the meta-model to be trained on base-model
predictions for instances the base models did *not* see during fine-tuning; otherwise the
meta-model learns from over-confident in-sample probabilities. Two strategies are provided:

``oof`` (default, recommended)
    K-fold cross-fitting over the *original* training stories. For fold k, a fresh copy of
    the base learner is fine-tuned on the remaining folds (plus the augmented samples whose
    ``source_id`` lies in those folds - augmented variants never cross folds) and predicts
    the held-out originals. Concatenating the K held-out predictions gives out-of-fold
    probabilities for every original training story. A final model fine-tuned on the full
    (augmented) training set produces validation and test probabilities.

``holdout``
    One model per base learner on the full training set; the meta-model is later trained
    on validation-set probabilities (cheaper: 1x instead of (K+1)x fine-tuning runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch

from reqstack.data.splitting import make_folds
from reqstack.models.base.learner import BaseLearner
from reqstack.training.base_trainer import BaseModelTrainer, BaseTrainConfig
from reqstack.utils.io import save_json, save_probs
from reqstack.utils.logging import get_logger
from reqstack.utils.seed import set_seed

log = get_logger(__name__)


def run_base_model_stacking(
    model_name: str,
    build_learner: Callable[[], BaseLearner],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_cfg: BaseTrainConfig,
    strategy: str = "oof",
    n_folds: int = 5,
    device: Optional[torch.device] = None,
    out_dir: Optional[str | Path] = None,
    save_model: bool = True,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Fine-tune one base learner and return all probability matrices needed for stacking.

    ``train_df`` must contain ``text``, ``label_id`` and (if augmented) ``source_id`` and
    ``is_augmented`` columns.
    """
    if strategy not in {"oof", "holdout"}:
        raise ValueError("strategy must be 'oof' or 'holdout'")
    device = device or torch.device("cpu")
    out = Path(out_dir) if out_dir else None
    tr = train_df.copy().reset_index(drop=True)
    if "is_augmented" not in tr.columns:
        tr["is_augmented"] = False
    if "source_id" not in tr.columns:
        tr["source_id"] = np.arange(len(tr))
    originals = tr[~tr["is_augmented"].astype(bool)].reset_index(drop=True)
    result: Dict[str, np.ndarray] = {}

    if strategy == "oof":
        C = None
        oof = None
        histories = {}
        for k, (_, va_idx) in enumerate(make_folds(originals["label_id"].values, n_folds, seed)):
            set_seed(seed + k)
            held = originals.iloc[va_idx]
            held_sources = set(held["source_id"].tolist())
            fold_train = tr[~tr["source_id"].isin(held_sources)]
            log.info("[%s] fold %d/%d: train %d (incl. aug) | held-out %d", model_name, k + 1, n_folds, len(fold_train), len(held))
            learner = build_learner()
            trainer = BaseModelTrainer(learner, train_cfg, device)
            hist = trainer.fit(fold_train["text"], fold_train["label_id"], val_df["text"], val_df["label_id"])
            histories[f"fold_{k}"] = hist
            p, _, _ = trainer.predict(held["text"].tolist())
            if oof is None:
                C = p.shape[1]
                oof = np.zeros((len(originals), C), dtype=np.float32)
            oof[va_idx] = p
            del learner, trainer
            if device.type == "cuda":
                torch.cuda.empty_cache()
        result["oof_probs"] = oof
        result["oof_labels"] = originals["label_id"].values.astype(np.int64)
        if out:
            save_probs(out / "oof.npz", oof, result["oof_labels"])
            save_json(histories, out / "fold_histories.json")

    # Full model on the complete (augmented) training split -> val / test probabilities
    set_seed(seed)
    learner = build_learner()
    trainer = BaseModelTrainer(learner, train_cfg, device)
    history = trainer.fit(tr["text"], tr["label_id"], val_df["text"], val_df["label_id"])
    for split, df in (("val", val_df), ("test", test_df)):
        p, z, _ = trainer.predict(df["text"].tolist())
        result[f"{split}_probs"], result[f"{split}_logits"] = p, z
        result[f"{split}_labels"] = df["label_id"].values.astype(np.int64)
        if out:
            save_probs(out / f"{split}.npz", p, result[f"{split}_labels"], logits=z)
    if out:
        save_json(history, out / "history.json")
        if save_model:
            learner.save(out / "model")
    result["history"] = history  # type: ignore[assignment]
    return result
