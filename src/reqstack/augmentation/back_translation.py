"""Back translation EN -> pivot language -> EN (Fig. 2, step 3.2).

Uses MarianMT (Helsinki-NLP/opus-mt-*) translation models. Several pivot languages can
be configured; each pivot yields one natural linguistic variant of the requirement.
Sampling in the backward pass adds further diversity when ``n`` exceeds the number of pivots.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from reqstack.augmentation.base import Augmenter, batched
from reqstack.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_PIVOTS = ("de", "fr", "es")


class BackTranslator(Augmenter):
    name = "back_translation"

    def __init__(
        self,
        pivots: Sequence[str] = DEFAULT_PIVOTS,
        model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}",
        max_length: int = 128,
        batch_size: int = 16,
        sample_backward: bool = True,
        top_p: float = 0.9,
        device: Optional[str] = None,
    ) -> None:
        self.pivots = list(pivots)
        self.model_template = model_template
        self.max_length = max_length
        self.batch_size = batch_size
        self.sample_backward = sample_backward
        self.top_p = top_p
        self._device = device
        self._cache: Dict[Tuple[str, str], tuple] = {}

    def _pair(self, src: str, tgt: str):
        key = (src, tgt)
        if key not in self._cache:
            import torch
            from transformers import MarianMTModel, MarianTokenizer

            from reqstack.utils.seed import get_device

            name = self.model_template.format(src=src, tgt=tgt)
            log.info("Loading translation model %s", name)
            tok = MarianTokenizer.from_pretrained(name)
            model = MarianMTModel.from_pretrained(name)
            dev = torch.device(self._device) if self._device else get_device()
            model.to(dev).eval()
            self._cache[key] = (tok, model, dev)
        return self._cache[key]

    def _translate(self, texts: List[str], src: str, tgt: str, sample: bool = False) -> List[str]:
        import torch

        tok, model, dev = self._pair(src, tgt)
        out: List[str] = []
        for chunk in batched(texts, self.batch_size):
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length).to(dev)
            kwargs = dict(max_length=self.max_length)
            if sample:
                kwargs.update(do_sample=True, top_p=self.top_p)
            else:
                kwargs.update(num_beams=4)
            with torch.no_grad():
                gen = model.generate(**enc, **kwargs)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        return out

    def generate(self, texts: Sequence[str], n: int = 2) -> List[List[str]]:
        texts = list(texts)
        results: List[List[str]] = [[] for _ in texts]
        rounds = 0
        while any(len(r) < n for r in results) and rounds < n:
            for pivot in self.pivots:
                if all(len(r) >= n for r in results):
                    break
                mid = self._translate(texts, "en", pivot)
                back = self._translate(mid, pivot, "en", sample=self.sample_backward and rounds > 0)
                for i, b in enumerate(back):
                    if len(results[i]) < n:
                        results[i].append(b.strip())
            rounds += 1
        return results
