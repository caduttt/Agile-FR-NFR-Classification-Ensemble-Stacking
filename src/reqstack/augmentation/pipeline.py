"""End-to-end class-aware augmentation pipeline (Fig. 2, Table 9).

Steps
-----
1. Take the *training* split only (validation / test are never touched).
2. For every minority class whose count is below ``target_per_class`` generate
   candidates with each configured augmenter (T5 paraphrasing, back translation,
   template variation), cycling over source stories.
3. Pass candidates through :class:`QualityFilter`.
4. Sample valid candidates up to the per-class target and merge with the original
   training data. Each generated row keeps a ``source_id`` that points to the original
   row it was derived from, so out-of-fold stacking can keep derived samples in the
   same fold as their source (prevents leakage into meta-features).

The FR class is never augmented (it is already the majority class, Table 9).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import pandas as pd

from reqstack.augmentation.base import Augmenter
from reqstack.augmentation.quality_filter import FilterConfig, QualityFilter
from reqstack.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class AugmentationReport:
    before: Dict[str, int]
    generated_valid: Dict[str, int]
    after: Dict[str, int]
    by_method: Dict[str, int] = field(default_factory=dict)
    filter_stats: Dict = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        labs = sorted(self.before, key=lambda k: -self.before[k])
        return pd.DataFrame(
            {
                "Label": labs,
                "Original Training Instances": [self.before[l] for l in labs],
                "Generated Valid Samples": [self.generated_valid.get(l, 0) for l in labs],
                "Final Training Instances": [self.after[l] for l in labs],
            }
        )


class AugmentationPipeline:
    def __init__(
        self,
        augmenters: Sequence[Augmenter],
        target_per_class: int = 800,
        skip_labels: Sequence[str] = ("FR",),
        candidates_per_source: int = 2,
        max_rounds: int = 6,
        filter_config: Optional[FilterConfig] = None,
        seed: int = 42,
    ) -> None:
        if not augmenters:
            raise ValueError("At least one augmenter is required")
        self.augmenters = list(augmenters)
        self.target = target_per_class
        self.skip = set(skip_labels)
        self.k = candidates_per_source
        self.max_rounds = max_rounds
        self.filter = QualityFilter(filter_config)
        self.rng = random.Random(seed)

    def run(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, AugmentationReport]:
        df = train_df.copy().reset_index(drop=True)
        if "source_id" not in df.columns:
            df["source_id"] = df.index.astype(int)
        df["is_augmented"] = False
        df["aug_method"] = "original"

        self.filter.fit(df["text"].tolist(), df["label"].tolist())
        before = Counter(df["label"])
        new_rows: List[dict] = []
        by_method: Counter = Counter()
        generated: Counter = Counter()

        for label, count in sorted(before.items(), key=lambda kv: kv[1]):
            if label in self.skip or count >= self.target:
                continue
            need = self.target - count
            pool = df[df["label"] == label][["text", "source_id"]].to_dict("records")
            log.info("Augmenting %s: %d -> %d (need %d)", label, count, self.target, need)
            accepted_for_label: List[dict] = []
            rounds = 0
            while len(accepted_for_label) < need and rounds < self.max_rounds:
                rounds += 1
                self.rng.shuffle(pool)
                for aug in self.augmenters:
                    if len(accepted_for_label) >= need:
                        break
                    remaining = need - len(accepted_for_label)
                    n_src = min(len(pool), max(1, remaining // max(1, self.k) + 1))
                    sources = pool[:n_src] if rounds == 1 else self.rng.sample(pool, n_src)
                    cands = aug.generate([s["text"] for s in sources], n=self.k)
                    origins, flat, src_ids = [], [], []
                    for s, cs in zip(sources, cands):
                        for c in cs:
                            origins.append(s["text"]); flat.append(c); src_ids.append(s["source_id"])
                    ok = self.filter.filter(origins, flat, label)
                    ok_set = {}
                    for (o, c) in ok:
                        ok_set.setdefault(c, o)
                    used = set()
                    for o, c, sid in zip(origins, flat, src_ids):
                        cc = (c or "").strip()
                        if cc in ok_set and cc not in used and len(accepted_for_label) < need:
                            used.add(cc)
                            accepted_for_label.append(
                                {"text": cc, "label": label, "source_id": sid, "is_augmented": True, "aug_method": aug.name}
                            )
                            by_method[aug.name] += 1
            if len(accepted_for_label) < need:
                log.warning("%s: only %d/%d valid samples after %d rounds", label, len(accepted_for_label), need, rounds)
            generated[label] = len(accepted_for_label)
            new_rows.extend(accepted_for_label)

        aug_df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else df
        if "label_id" in train_df.columns:
            from reqstack.data.labels import LABEL2ID

            aug_df["label_id"] = aug_df["label"].map(LABEL2ID).astype(int)
        after = Counter(aug_df["label"])
        report = AugmentationReport(
            before=dict(before),
            generated_valid={l: generated.get(l, 0) for l in before},
            after=dict(after),
            by_method=dict(by_method),
            filter_stats=self.filter.stats.as_dict(),
        )
        return aug_df.sample(frac=1.0, random_state=0).reset_index(drop=True), report


def build_augmenters(cfg: dict, seed: int = 42) -> List[Augmenter]:
    """Instantiate augmenters from the ``augmentation`` section of a config."""
    from reqstack.augmentation.back_translation import BackTranslator
    from reqstack.augmentation.t5_paraphrase import T5Paraphraser
    from reqstack.augmentation.template_variation import TemplateVariator

    methods = cfg.get("methods", ["template_variation"])
    out: List[Augmenter] = []
    for m in methods:
        if m == "t5_paraphrase":
            out.append(T5Paraphraser(**cfg.get("t5_paraphrase", {})))
        elif m == "back_translation":
            out.append(BackTranslator(**cfg.get("back_translation", {})))
        elif m == "template_variation":
            out.append(TemplateVariator(seed=seed))
        else:
            raise ValueError(f"Unknown augmentation method {m}")
    return out
