"""Transformer-based paraphrasing with a T5 paraphrase model (Fig. 2, step 3.1).

Generates semantically equivalent re-phrasings of a user story using diverse beam
search / nucleus sampling. Any seq2seq paraphrase checkpoint on the Hugging Face Hub
can be used; the default is a T5-base model fine-tuned for paraphrasing.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from reqstack.augmentation.base import Augmenter, batched
from reqstack.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_PARAPHRASE_MODEL = "humarin/chatgpt_paraphraser_on_T5_base"


class T5Paraphraser(Augmenter):
    name = "t5_paraphrase"

    def __init__(
        self,
        model_name: str = DEFAULT_PARAPHRASE_MODEL,
        prefix: str = "paraphrase: ",
        max_length: int = 128,
        num_beams: int = 8,
        num_beam_groups: int = 4,
        diversity_penalty: float = 3.0,
        repetition_penalty: float = 10.0,
        no_repeat_ngram_size: int = 2,
        use_sampling: bool = False,
        top_p: float = 0.95,
        temperature: float = 0.9,
        batch_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.prefix = prefix
        self.max_length = max_length
        self.num_beams = num_beams
        self.num_beam_groups = num_beam_groups
        self.diversity_penalty = diversity_penalty
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.use_sampling = use_sampling
        self.top_p = top_p
        self.temperature = temperature
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._tok = None

    # Lazy loading keeps import time low and lets the pipeline run without this model.
    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from reqstack.utils.seed import get_device

        log.info("Loading paraphrase model %s", self.model_name)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._device = torch.device(self._device) if self._device else get_device()
        self._model.to(self._device).eval()

    def generate(self, texts: Sequence[str], n: int = 3) -> List[List[str]]:
        import torch

        self._load()
        results: List[List[str]] = []
        for chunk in batched(list(texts), self.batch_size):
            enc = self._tok(
                [self.prefix + t for t in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self._device)
            gen_kwargs = dict(
                max_length=self.max_length,
                num_return_sequences=n,
                repetition_penalty=self.repetition_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
            )
            if self.use_sampling:
                gen_kwargs.update(do_sample=True, top_p=self.top_p, temperature=self.temperature)
            else:
                beams = max(self.num_beams, n)
                groups = min(self.num_beam_groups, beams)
                while beams % groups:
                    groups -= 1
                gen_kwargs.update(num_beams=beams, num_beam_groups=groups, diversity_penalty=self.diversity_penalty)
            with torch.no_grad():
                out = self._model.generate(**enc, **gen_kwargs)
            decoded = self._tok.batch_decode(out, skip_special_tokens=True)
            for i in range(len(chunk)):
                results.append([d.strip() for d in decoded[i * n : (i + 1) * n]])
        return results
