"""End-to-end inference (Table 8, stage 6): text -> base probabilities -> stacking ->
meta-model -> calibrated class + confidence, with low-confidence flagging for analyst
review (Sec. 3.6.6) and optional explanations.

Expected run-directory layout (produced by the training scripts)::

    <run_dir>/
        base/<model>/model/            fine-tuned base learner (+ tokenizer)
        meta/meta_model.pt             hybrid meta-model weights (temperature included)
        meta/meta_config.json
        preprocessing.json             TextPreprocessor settings
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from reqstack.data.labels import LABEL_NAMES, LABELS, to_binary
from reqstack.data.preprocessing import TextPreprocessor
from reqstack.models.base.registry import load_base_learner
from reqstack.models.meta.hybrid_meta_model import HybridMetaModel
from reqstack.utils.seed import get_device


@dataclass
class Prediction:
    text: str
    label: str
    label_name: str
    category: str                    # FR / NFR
    confidence: float
    needs_review: bool
    probabilities: Dict[str, float]
    base_predictions: Dict[str, str] = field(default_factory=dict)
    attention_received: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class ReqStackPredictor:
    def __init__(self, base_learners: Dict[str, object], meta_model: HybridMetaModel, preprocessor: TextPreprocessor,
                 review_threshold: float = 0.60, device: Optional[torch.device] = None, batch_size: int = 32) -> None:
        self.order = meta_model.config.model_names or list(base_learners)
        self.base = base_learners
        self.meta = meta_model.eval()
        self.pre = preprocessor
        self.threshold = review_threshold
        self.device = device or get_device()
        self.batch_size = batch_size
        for m in self.base.values():
            m.to(self.device).eval()
        self.meta.to(self.device)

    @classmethod
    def from_run_dir(cls, run_dir: str | Path, review_threshold: float = 0.60, device: Optional[str] = None) -> "ReqStackPredictor":
        run = Path(run_dir)
        meta = HybridMetaModel.load(run / "meta")
        order = meta.config.model_names
        base = {name: load_base_learner(run / "base" / name / "model") for name in order}
        pre_cfg = json.loads((run / "preprocessing.json").read_text()) if (run / "preprocessing.json").exists() else {}
        dev = torch.device(device) if device else None
        return cls(base, meta, TextPreprocessor(**pre_cfg), review_threshold, dev)

    @torch.no_grad()
    def _base_probs(self, texts: List[str]) -> Dict[str, np.ndarray]:
        out = {}
        for name in self.order:
            learner = self.base[name]
            ds = learner.make_dataset(texts, None)
            chunks = []
            for i in range(0, len(ds), self.batch_size):
                items = [ds[j] for j in range(i, min(i + self.batch_size, len(ds)))]
                batch = {k: torch.stack([it[k] for it in items]).to(self.device) for k in items[0]}
                _, logits = learner(batch)
                chunks.append(torch.softmax(logits.float(), -1).cpu())
            out[name] = torch.cat(chunks).numpy()
        return out

    @torch.no_grad()
    def predict(self, texts: Sequence[str]) -> List[Prediction]:
        raw = list(texts)
        clean = [self.pre.clean(t) for t in raw]
        base = self._base_probs(clean)
        S = np.concatenate([base[n] for n in self.order], axis=1)
        det = self.meta(torch.as_tensor(S, dtype=torch.float32, device=self.device), return_details=True)
        probs = det["probs"].cpu().numpy()
        att = det["attention"].cpu().numpy() if "attention" in det else None
        preds: List[Prediction] = []
        for i, t in enumerate(raw):
            c = int(probs[i].argmax())
            conf = float(probs[i, c])
            preds.append(Prediction(
                text=t, label=LABELS[c], label_name=LABEL_NAMES[LABELS[c]], category=to_binary(LABELS[c]),
                confidence=round(conf, 4), needs_review=conf < self.threshold,
                probabilities={LABELS[j]: round(float(probs[i, j]), 4) for j in range(len(LABELS))},
                base_predictions={n: LABELS[int(base[n][i].argmax())] for n in self.order},
                attention_received=({n: round(float(v), 4) for n, v in zip(self.order, att[i].mean(0))} if att is not None else {}),
            ))
        return preds

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]
