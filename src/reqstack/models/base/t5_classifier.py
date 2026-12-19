"""T5 base learner (Table 2: encoder-decoder, text-to-text).

Training
    The task is reformulated as generation: input ``"classify requirement: <story>"``,
    target = verbalised class name (e.g. ``"security"``). Loss = token-level
    cross-entropy of the decoder (teacher forcing).

Producing a 1 x C probability vector (Eq. 9)
    Free-form generation gives a hard label only. To feed the stacking layer with a full
    distribution, each candidate verbaliser y_c is *scored* under the model:

        s_c(x) = sum_t log p(y_c,t | y_c,<t, x)

    and P_T5(c | x) = softmax_c(s_c(x)). The encoder is run once and its states are reused
    for all C candidates, so the cost is one encoder pass + C short decoder passes.

An alternative ``encoder_head`` mode (T5 encoder + mean pooling + linear head) is provided
for ablations / low-resource runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from reqstack.data.torch_dataset import T5_PREFIX, T5_VERBALIZER, RequirementDataset, T5RequirementDataset
from reqstack.models.base.learner import BaseLearner


class T5Learner(BaseLearner):
    kind = "t5"

    def __init__(
        self,
        name: str,
        model,
        tokenizer,
        num_labels: int,
        max_length: int = 128,
        mode: str = "text2text",
        verbalizer: Optional[List[str]] = None,
        length_normalize: bool = False,
    ) -> None:
        super().__init__(name, tokenizer, num_labels, max_length)
        if mode not in {"text2text", "encoder_head"}:
            raise ValueError("mode must be 'text2text' or 'encoder_head'")
        self.mode = mode
        self.model = model
        self.verbalizer = verbalizer or T5_VERBALIZER[:num_labels]
        self.length_normalize = length_normalize
        if mode == "encoder_head":
            d = model.config.d_model
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, d), nn.Tanh(), nn.Dropout(0.1), nn.Linear(d, num_labels))
        self._build_verbalizer_ids()

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_pretrained(cls, name: str, checkpoint: str, num_labels: int, max_length: int = 128, mode: str = "text2text", **kw) -> "T5Learner":
        from transformers import AutoTokenizer, T5EncoderModel, T5ForConditionalGeneration

        tok = AutoTokenizer.from_pretrained(checkpoint)
        model = (T5ForConditionalGeneration if mode == "text2text" else T5EncoderModel).from_pretrained(checkpoint)
        return cls(name, model, tok, num_labels, max_length, mode=mode, **kw)

    def _build_verbalizer_ids(self) -> None:
        enc = self.tokenizer(self.verbalizer, padding=True, return_tensors="pt", add_special_tokens=True)
        ids = enc["input_ids"].clone()
        mask = enc["attention_mask"].clone()
        self.register_buffer("verb_ids", ids, persistent=False)
        self.register_buffer("verb_mask", mask, persistent=False)

    # ------------------------------------------------------------------- forward
    def _score_classes(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return (B, C) sequence log-likelihoods of every verbaliser."""
        enc_out = self.model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
        B = input_ids.size(0)
        scores = []
        for c in range(self.verb_ids.size(0)):
            tgt = self.verb_ids[c].unsqueeze(0).expand(B, -1)
            tmask = self.verb_mask[c].unsqueeze(0).expand(B, -1)
            labels = tgt.masked_fill(tmask == 0, -100)
            out = self.model(encoder_outputs=enc_out, attention_mask=attention_mask, labels=labels)
            logp = torch.log_softmax(out.logits, dim=-1)
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * tmask
            s = tok_lp.sum(-1)
            if self.length_normalize:
                s = s / tmask.sum(-1).clamp(min=1)
            scores.append(s)
        return torch.stack(scores, dim=-1)

    def forward(self, batch: dict) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        ids, mask = batch["input_ids"], batch["attention_mask"]
        if self.mode == "encoder_head":
            h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            logits = self.head(pooled)
            loss = self.ce_loss(logits, batch["labels"]) if "labels" in batch else None
            return loss, logits

        loss = None
        if self.training and "lm_labels" in batch:
            loss = self.model(input_ids=ids, attention_mask=mask, labels=batch["lm_labels"]).loss
            # Logits are not needed for the optimisation step; skip the C extra decoder passes.
            return loss, torch.zeros(ids.size(0), self.num_labels, device=ids.device)
        logits = self._score_classes(ids, mask)
        if "labels" in batch:
            loss = self.ce_loss(logits, batch["labels"])
        return loss, logits

    def make_dataset(self, texts: Sequence[str], labels: Optional[Sequence[int]] = None):
        if self.mode == "encoder_head":
            return RequirementDataset([T5_PREFIX + t for t in texts], labels, self.tokenizer, self.max_length)
        tgt_len = int(self.verb_ids.size(1))
        return T5RequirementDataset(texts, labels, self.tokenizer, self.max_length, target_max_length=tgt_len)

    # --------------------------------------------------------------- persistence
    def _meta(self) -> dict:
        m = super()._meta()
        m.update({"mode": self.mode, "verbalizer": self.verbalizer, "length_normalize": self.length_normalize})
        return m

    def _save_backbone(self, out: Path) -> None:
        self.model.save_pretrained(out)
        if self.mode == "encoder_head":
            torch.save(self.head.state_dict(), out / "t5_head.pt")

    @classmethod
    def load(cls, path: str | Path, name: str, num_labels: int, max_length: int) -> "T5Learner":
        from transformers import AutoTokenizer, T5EncoderModel, T5ForConditionalGeneration

        path = Path(path)
        meta = json.loads((path / "reqstack_learner.json").read_text())
        mode = meta.get("mode", "text2text")
        tok = AutoTokenizer.from_pretrained(path)
        model = (T5ForConditionalGeneration if mode == "text2text" else T5EncoderModel).from_pretrained(path)
        obj = cls(name, model, tok, num_labels, max_length, mode=mode, verbalizer=meta.get("verbalizer"),
                  length_normalize=meta.get("length_normalize", False))
        if mode == "encoder_head":
            obj.head.load_state_dict(torch.load(path / "t5_head.pt", map_location="cpu"))
        return obj
