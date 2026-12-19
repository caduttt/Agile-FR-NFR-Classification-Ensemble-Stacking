"""Stage 8 (Fig. 1): stratified train / validation / test splitting (70 / 15 / 15, Fig. 2),
plus k-fold utilities used to build leakage-free out-of-fold stacking features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def sizes(self) -> dict:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def stratified_split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    label_col: str = "label",
    seed: int = 42,
) -> Splits:
    """Two-step stratified split preserving class proportions in every subset."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train/val/test sizes must sum to 1")
    train_df, rest = train_test_split(
        df, test_size=val_size + test_size, stratify=df[label_col], random_state=seed
    )
    rel_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(rest, test_size=rel_test, stratify=rest[label_col], random_state=seed)
    for part in (train_df, val_df, test_df):
        part.reset_index(drop=True, inplace=True)
    _assert_disjoint(train_df, val_df, test_df)
    return Splits(train_df, val_df, test_df)


def _assert_disjoint(*frames: pd.DataFrame) -> None:
    """Leakage control: no identical requirement text may appear in two subsets."""
    seen: set = set()
    for f in frames:
        texts = set(f["text"].tolist())
        overlap = seen & texts
        if overlap:
            raise AssertionError(f"Leakage: {len(overlap)} texts shared between splits")
        seen |= texts


def make_folds(labels: np.ndarray, n_folds: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Stratified K-fold indices used for out-of-fold (OOF) meta-feature generation."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))


def iter_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42, label_col: str = "label") -> Iterator[Tuple[int, pd.DataFrame, pd.DataFrame]]:
    for k, (tr, va) in enumerate(make_folds(df[label_col].values, n_folds, seed)):
        yield k, df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True)
