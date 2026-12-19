"""Stages 4-6 (Fig. 1): model-specific tokenisation, padding/truncation, attention masking.

Two dataset classes are provided:

* :class:`RequirementDataset` - for encoder classifiers (BERT, DeBERTa, ELECTRA).
* :class:`T5RequirementDataset` - text-to-text formulation for T5, where the target
  is the class code rendered as text (e.g. ``"security"``) and a task prefix is added.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from reqstack.data.labels import ID2LABEL, LABEL_NAMES


class RequirementDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        labels: Optional[Sequence[int]],
        tokenizer,
        max_length: int = 128,
    ) -> None:
        self.texts = list(texts)
        self.labels = None if labels is None else list(int(x) for x in labels)
        self.encodings = tokenizer(
            self.texts,
            truncation=True,          # truncate longer sequences
            padding="max_length",     # pad shorter sequences -> uniform input size
            max_length=max_length,
            return_attention_mask=True,  # 1 = real token, 0 = padding
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# Verbalizers used for T5's text-to-text classification.
T5_PREFIX = "classify requirement: "
T5_VERBALIZER: List[str] = [LABEL_NAMES[ID2LABEL[i]].lower() for i in range(len(ID2LABEL))]


class T5RequirementDataset(Dataset):
    """Input: ``"classify requirement: <story>"``; target: verbalised class name."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Optional[Sequence[int]],
        tokenizer,
        max_length: int = 128,
        target_max_length: int = 8,
        prefix: str = T5_PREFIX,
    ) -> None:
        self.texts = [prefix + t for t in texts]
        self.labels = None if labels is None else [int(x) for x in labels]
        self.enc = tokenizer(
            self.texts, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt"
        )
        if self.labels is not None:
            tgt = tokenizer(
                [T5_VERBALIZER[y] for y in self.labels],
                truncation=True,
                padding="max_length",
                max_length=target_max_length,
                return_tensors="pt",
            )
            ids = tgt["input_ids"].clone()
            ids[ids == tokenizer.pad_token_id] = -100  # ignore padding in the LM loss
            self.target_ids = ids
        self.class_ids = torch.tensor(self.labels) if self.labels is not None else None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        item = {"input_ids": self.enc["input_ids"][idx], "attention_mask": self.enc["attention_mask"][idx]}
        if self.labels is not None:
            item["lm_labels"] = self.target_ids[idx]
            item["labels"] = self.class_ids[idx]
        return item
