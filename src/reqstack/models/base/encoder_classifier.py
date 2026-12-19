"""Encoder-only base learners: BERT, DeBERTa(-v3), ELECTRA (Table 2).

Pretrained encoder -> pooled [CLS] representation -> classification head -> softmax.
The head is the standard Hugging Face sequence-classification head of each family
(dropout + dense for BERT; dense + activation + dense for DeBERTa/ELECTRA).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch

from reqstack.data.labels import ID2LABEL, LABEL2ID
from reqstack.data.torch_dataset import RequirementDataset
from reqstack.models.base.learner import BaseLearner


class EncoderLearner(BaseLearner):
    kind = "encoder"

    def __init__(self, name: str, model, tokenizer, num_labels: int, max_length: int = 128) -> None:
        super().__init__(name, tokenizer, num_labels, max_length)
        self.model = model

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        checkpoint: str,
        num_labels: int,
        max_length: int = 128,
        classifier_dropout: Optional[float] = None,
    ) -> "EncoderLearner":
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(checkpoint)
        config = AutoConfig.from_pretrained(
            checkpoint,
            num_labels=num_labels,
            id2label={i: ID2LABEL[i] for i in range(num_labels)} if num_labels == len(ID2LABEL) else None,
            label2id=LABEL2ID if num_labels == len(LABEL2ID) else None,
        )
        if classifier_dropout is not None:
            for attr in ("classifier_dropout", "pooler_dropout", "cls_dropout"):
                if hasattr(config, attr):
                    setattr(config, attr, classifier_dropout)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, config=config)
        return cls(name, model, tok, num_labels, max_length)

    def forward(self, batch: dict) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        inputs = {k: batch[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in batch}
        out = self.model(**inputs)
        logits = out.logits
        loss = self.ce_loss(logits, batch["labels"]) if "labels" in batch else None
        return loss, logits

    def make_dataset(self, texts: Sequence[str], labels: Optional[Sequence[int]] = None):
        return RequirementDataset(texts, labels, self.tokenizer, self.max_length)

    def _save_backbone(self, out: Path) -> None:
        self.model.save_pretrained(out)

    @classmethod
    def load(cls, path: str | Path, name: str, num_labels: int, max_length: int) -> "EncoderLearner":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        return cls(name, model, tok, num_labels, max_length)
