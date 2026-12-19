"""Stage 1 of the preprocessing pipeline (Fig. 1): dataset inspection.

The paper uses the agile user-story corpus of Alhaizaey & Al-Mashari (IEEE Access, 2025):
10,006 user stories, 8 classes (FR + 7 ISO/IEC 25010 NFR categories).
The loader accepts any CSV / TSV / XLSX / JSON(L) file and tries to detect the
text and label columns automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from reqstack.data.labels import LABELS, normalize_label
from reqstack.utils.logging import get_logger

log = get_logger(__name__)

TEXT_CANDIDATES = ["text", "user_story", "userstory", "story", "requirement", "requirementtext", "sentence", "description"]
LABEL_CANDIDATES = ["label", "class", "category", "type", "requirement_type", "nfr_type", "_class_"]


@dataclass
class InspectionReport:
    n_rows_raw: int
    n_missing: int
    n_duplicates: int
    n_invalid_labels: int
    n_rows_clean: int
    class_counts: Dict[str, int] = field(default_factory=dict)
    imbalance_ratio: float = 0.0

    def as_dict(self) -> Dict:
        return self.__dict__.copy()

    def __str__(self) -> str:
        lines = [
            f"raw rows          : {self.n_rows_raw}",
            f"missing values    : {self.n_missing}",
            f"duplicate records : {self.n_duplicates}",
            f"invalid labels    : {self.n_invalid_labels}",
            f"clean rows        : {self.n_rows_clean}",
            f"imbalance (max/min): {self.imbalance_ratio:.2f}",
            "class distribution:",
        ]
        total = max(1, sum(self.class_counts.values()))
        for lab, n in sorted(self.class_counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {lab:>3}: {n:6d} ({100 * n / total:5.2f}%)")
        return "\n".join(lines)


def _read_any(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suf in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suf == ".json":
        return pd.read_json(path)
    if suf == ".jsonl":
        return pd.read_json(path, lines=True)
    if suf == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {suf}")


def _find_column(df: pd.DataFrame, candidates: List[str], explicit: Optional[str]) -> str:
    if explicit:
        if explicit not in df.columns:
            raise KeyError(f"Column {explicit!r} not in dataset columns {list(df.columns)}")
        return explicit
    norm = {c.lower().replace(" ", "_"): c for c in df.columns}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    raise KeyError(f"Could not detect column among {candidates}; columns are {list(df.columns)}")


def inspect_dataset(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> InspectionReport:
    """Verify columns, count missing values / duplicates / invalid labels."""
    n_raw = len(df)
    n_missing = int(df[[text_col, label_col]].isna().any(axis=1).sum())
    n_dup = int(df.duplicated(subset=[text_col]).sum())
    invalid = 0
    for v in df[label_col].dropna():
        try:
            normalize_label(v)
        except ValueError:
            invalid += 1
    counts = df[label_col].dropna().map(lambda x: _safe_norm(x)).value_counts().to_dict()
    counts = {k: int(v) for k, v in counts.items() if k is not None}
    ratio = (max(counts.values()) / max(1, min(counts.values()))) if counts else 0.0
    return InspectionReport(n_raw, n_missing, n_dup, invalid, n_raw, counts, ratio)


def _safe_norm(x):
    try:
        return normalize_label(x)
    except ValueError:
        return None


def load_dataset(
    path: str | Path,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    drop_duplicates: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load the raw corpus and return a clean ``DataFrame[text, label]``.

    Rows with missing text/label or unknown labels are removed; exact duplicate
    texts are removed (keeping the first occurrence) when ``drop_duplicates``.
    """
    path = Path(path)
    df = _read_any(path)
    tcol = _find_column(df, TEXT_CANDIDATES, text_col)
    lcol = _find_column(df, LABEL_CANDIDATES, label_col)
    df = df[[tcol, lcol]].rename(columns={tcol: "text", lcol: "label"})

    report = inspect_dataset(df, "text", "label")
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].map(_safe_norm)
    df = df.dropna(subset=["label"])
    df = df[df["text"].str.strip().str.len() > 0]
    if drop_duplicates:
        df = df.drop_duplicates(subset=["text"], keep="first")
    df = df.reset_index(drop=True)
    report.n_rows_clean = len(df)

    if verbose:
        log.info("Loaded %s\n%s", path.name, report)
    missing = set(LABELS) - set(df["label"].unique())
    if missing:
        log.warning("Classes absent from dataset: %s", sorted(missing))
    return df
