"""Factory for the four level-0 learners.

The order in :data:`MODEL_ORDER` fixes the concatenation order of Eq. (10):
    S_i = [P_BERT || P_DeBERTa || P_T5 || P_ELECTRA]  in R^{1 x 4C}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from reqstack.models.base.encoder_classifier import EncoderLearner
from reqstack.models.base.learner import BaseLearner
from reqstack.models.base.t5_classifier import T5Learner

MODEL_ORDER = ["bert", "deberta", "t5", "electra"]

BASE_MODEL_SPECS = {
    "bert": {"kind": "encoder", "checkpoint": "bert-base-uncased", "family": "bert"},
    "deberta": {"kind": "encoder", "checkpoint": "microsoft/deberta-v3-base", "family": "deberta"},
    "electra": {"kind": "encoder", "checkpoint": "google/electra-base-discriminator", "family": "electra"},
    "t5": {"kind": "t5", "checkpoint": "t5-base", "family": "t5"},
}

TINY = "tiny-random"


def build_base_learner(
    name: str,
    num_labels: int,
    checkpoint: Optional[str] = None,
    max_length: int = 128,
    corpus: Optional[Sequence[str]] = None,
    t5_mode: str = "text2text",
    classifier_dropout: Optional[float] = None,
    tiny_hidden: int = 64,
    tiny_layers: int = 2,
) -> BaseLearner:
    """Build a fresh (pre-trained, un-fine-tuned) learner.

    ``checkpoint="tiny-random"`` builds an offline tiny model; ``corpus`` is then required
    to fit the word-level tokenizer.
    """
    if name not in BASE_MODEL_SPECS:
        raise KeyError(f"Unknown base model {name!r}; choose from {list(BASE_MODEL_SPECS)}")
    spec = BASE_MODEL_SPECS[name]
    ckpt = checkpoint or spec["checkpoint"]

    if ckpt == TINY:
        from reqstack.models.base.tiny import build_wordlevel_tokenizer, tiny_encoder, tiny_t5

        if corpus is None:
            raise ValueError("tiny-random models need a corpus to build the tokenizer")
        if spec["kind"] == "t5":
            tok = build_wordlevel_tokenizer(corpus, for_t5=True)
            model = tiny_t5(len(tok), mode=t5_mode, d_model=tiny_hidden, layers=tiny_layers)
            return T5Learner(name, model, tok, num_labels, max_length, mode=t5_mode)
        tok = build_wordlevel_tokenizer(corpus)
        model = tiny_encoder(spec["family"], len(tok), num_labels, max_length, hidden=tiny_hidden, layers=tiny_layers)
        return EncoderLearner(name, model, tok, num_labels, max_length)

    if spec["kind"] == "t5":
        return T5Learner.from_pretrained(name, ckpt, num_labels, max_length, mode=t5_mode)
    return EncoderLearner.from_pretrained(name, ckpt, num_labels, max_length, classifier_dropout=classifier_dropout)


def load_base_learner(path: str | Path) -> BaseLearner:
    path = Path(path)
    meta = json.loads((path / "reqstack_learner.json").read_text())
    cls = T5Learner if meta["kind"] == "t5" else EncoderLearner
    return cls.load(path, meta["name"], meta["num_labels"], meta["max_length"])
