"""Quality filtering of generated samples (Fig. 2, step 4).

Each candidate must pass all enabled checks:

1. Semantic preservation   - cosine(original, candidate) >= ``min_similarity``
                             and <= ``max_similarity`` (reject near-copies).
2. Label consistency        - a reference classifier trained on the original training
                             split assigns the source label probability >= ``min_label_prob``.
3. Minimum length           - at least ``min_tokens`` tokens.
4. Grammar & readability    - alphabetic ratio, no degenerate token repetition,
                             Flesch reading ease within bounds.
5. Duplicate removal        - not identical / near-identical to any original or
                             previously accepted sample.
6. Class relevance          - the candidate is closer to its own class centroid than
                             to a different class centroid by at least ``relevance_margin``.

Sentence embeddings come from ``sentence-transformers`` when installed; otherwise a
TF-IDF space fitted on the training split is used, so the filter always works offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from reqstack.utils.logging import get_logger

log = get_logger(__name__)

_WORD = re.compile(r"[a-zA-Z']+")


@dataclass
class FilterConfig:
    min_similarity: float = 0.55
    max_similarity: float = 0.98
    min_label_prob: float = 0.30
    min_tokens: int = 5
    max_tokens: int = 80
    min_alpha_ratio: float = 0.70
    max_token_repeat_ratio: float = 0.35
    min_flesch: float = -30.0
    max_flesch: float = 120.0
    near_dup_threshold: float = 0.97
    relevance_margin: float = 0.0
    use_sentence_transformers: bool = True
    sentence_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    enabled_checks: Tuple[str, ...] = (
        "semantic", "label", "length", "readability", "duplicate", "relevance",
    )


def _count_syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def flesch_reading_ease(text: str) -> float:
    words = _WORD.findall(text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.!?]+", text)) or 1)
    syll = sum(_count_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syll / len(words))


@dataclass
class FilterStats:
    total: int = 0
    accepted: int = 0
    rejected: Dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def as_dict(self) -> dict:
        return {"total": self.total, "accepted": self.accepted, "rejected": dict(self.rejected)}


class QualityFilter:
    def __init__(self, config: Optional[FilterConfig] = None) -> None:
        self.cfg = config or FilterConfig()
        self._tfidf: Optional[TfidfVectorizer] = None
        self._st_model = None
        self._clf: Optional[LogisticRegression] = None
        self._classes: List[str] = []
        self._centroids: Optional[np.ndarray] = None
        self._seen_texts: set = set()
        self._seen_emb: Optional[np.ndarray] = None
        self.stats = FilterStats()

    # ------------------------------------------------------------------ fitting
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "QualityFilter":
        texts = list(texts)
        labels = list(labels)
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = self._tfidf.fit_transform(texts)
        self._clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=4.0)
        self._clf.fit(X, labels)
        self._classes = list(self._clf.classes_)
        if self.cfg.use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.cfg.sentence_model)
                log.info("Quality filter uses sentence-transformers (%s)", self.cfg.sentence_model)
            except Exception as exc:  # pragma: no cover - optional dependency / offline
                log.info("sentence-transformers unavailable (%s); falling back to TF-IDF similarity", type(exc).__name__)
                self._st_model = None
        E = self.embed(texts)
        lab_arr = np.array(labels)
        self._centroids = normalize(np.vstack([E[lab_arr == c].mean(axis=0) for c in self._classes]))
        self._seen_texts = {t.strip().lower() for t in texts}
        self._seen_emb = E
        return self

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._st_model is not None:
            return np.asarray(self._st_model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))
        return normalize(self._tfidf.transform(list(texts))).toarray()

    # --------------------------------------------------------------- filtering
    def _length_ok(self, t: str) -> bool:
        n = len(t.split())
        return self.cfg.min_tokens <= n <= self.cfg.max_tokens

    def _readability_ok(self, t: str) -> bool:
        if not t:
            return False
        alpha = sum(c.isalpha() or c.isspace() for c in t) / len(t)
        if alpha < self.cfg.min_alpha_ratio:
            return False
        toks = [w.lower() for w in _WORD.findall(t)]
        if not toks:
            return False
        most = max(toks.count(w) for w in set(toks))
        if len(toks) >= 6 and most / len(toks) > self.cfg.max_token_repeat_ratio:
            return False
        fre = flesch_reading_ease(t)
        return self.cfg.min_flesch <= fre <= self.cfg.max_flesch

    def filter(self, originals: Sequence[str], candidates: Sequence[str], label: str) -> List[Tuple[str, str]]:
        """Return accepted ``(original, candidate)`` pairs for a single class."""
        if self._tfidf is None:
            raise RuntimeError("QualityFilter.fit() must be called first")
        checks = set(self.cfg.enabled_checks)
        accepted: List[Tuple[str, str]] = []
        if not candidates:
            return accepted
        cand_emb = self.embed(candidates)
        orig_emb = self.embed(originals)
        probs = self._clf.predict_proba(self._tfidf.transform(list(candidates))) if "label" in checks else None
        label_idx = self._classes.index(label) if label in self._classes else None

        for i, (orig, cand) in enumerate(zip(originals, candidates)):
            self.stats.total += 1
            c = (cand or "").strip()
            if "length" in checks and not self._length_ok(c):
                self.stats.reject("length"); continue
            if "readability" in checks and not self._readability_ok(c):
                self.stats.reject("readability"); continue
            key = c.lower()
            if "duplicate" in checks and key in self._seen_texts:
                self.stats.reject("duplicate"); continue
            sim = float(cand_emb[i] @ orig_emb[i])
            if "semantic" in checks and not (self.cfg.min_similarity <= sim <= self.cfg.max_similarity):
                self.stats.reject("semantic"); continue
            if "label" in checks and label_idx is not None and probs[i, label_idx] < self.cfg.min_label_prob:
                self.stats.reject("label"); continue
            if "relevance" in checks and label_idx is not None:
                sims = self._centroids @ cand_emb[i]
                own = sims[label_idx]
                other = np.max(np.delete(sims, label_idx))
                if own - other < self.cfg.relevance_margin:
                    self.stats.reject("relevance"); continue
            if "duplicate" in checks and self._seen_emb is not None:
                if float(np.max(self._seen_emb @ cand_emb[i])) >= self.cfg.near_dup_threshold:
                    self.stats.reject("near_duplicate"); continue
            accepted.append((orig, c))
            self._seen_texts.add(key)
            self._seen_emb = np.vstack([self._seen_emb, cand_emb[i : i + 1]])
            self.stats.accepted += 1
        return accepted
