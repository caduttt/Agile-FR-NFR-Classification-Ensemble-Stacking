"""Stages 2-3 of the preprocessing pipeline (Fig. 1): text cleaning and case normalisation.

Tokenisation, padding/truncation and attention masking (stages 4-6) are model specific
and live in :mod:`reqstack.data.torch_dataset`. Label encoding (stage 7) and stratified
splitting (stage 8) live in :mod:`reqstack.data.labels` and :mod:`reqstack.data.splitting`.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List

import pandas as pd

from reqstack.data.labels import LABEL2ID

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")
_REPEAT_PUNCT = re.compile(r"([!?.,;:])\1+")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}


@dataclass
class TextPreprocessor:
    """Deterministic, model-agnostic cleaning of agile user stories.

    Parameters mirror the boxes of Fig. 1. Defaults reproduce the paper:
    whitespace trimming, multi-space normalisation, text-format standardisation,
    and lower-casing.
    """

    lowercase: bool = True
    strip_urls: bool = True
    strip_emails: bool = True
    strip_html: bool = True
    normalize_unicode: bool = True
    collapse_repeated_punct: bool = True
    strip_bullets: bool = True
    min_chars: int = 5

    def clean(self, text: str) -> str:
        if text is None:
            return ""
        t = str(text)
        if self.strip_html:
            t = html.unescape(t)
            t = _HTML_TAG.sub(" ", t)
        if self.normalize_unicode:
            t = unicodedata.normalize("NFKC", t)
            for k, v in _QUOTES.items():
                t = t.replace(k, v)
        if self.strip_urls:
            t = _URL.sub(" ", t)
        if self.strip_emails:
            t = _EMAIL.sub(" ", t)
        if self.strip_bullets:
            t = _BULLET.sub("", t)
        if self.collapse_repeated_punct:
            t = _REPEAT_PUNCT.sub(r"\1", t)
        t = _MULTI_SPACE.sub(" ", t).strip()
        if self.lowercase:
            t = t.lower()
        return t

    def is_valid(self, text: str) -> bool:
        return isinstance(text, str) and len(text.strip()) >= self.min_chars and any(c.isalpha() for c in text)

    def __call__(self, texts: Iterable[str]) -> List[str]:
        return [self.clean(t) for t in texts]


def preprocess_dataframe(df: pd.DataFrame, preprocessor: TextPreprocessor | None = None) -> pd.DataFrame:
    """Clean text, drop empty/invalid rows and duplicates created by cleaning, encode labels."""
    pre = preprocessor or TextPreprocessor()
    out = df.copy()
    out["text"] = out["text"].map(pre.clean)
    out = out[out["text"].map(pre.is_valid)]
    out = out.drop_duplicates(subset=["text"], keep="first")
    out["label_id"] = out["label"].map(LABEL2ID).astype(int)
    return out.reset_index(drop=True)


# --- User-story structure helpers (used by the template augmenter and EDA) -------------------

_STORY = re.compile(
    r"^\s*as\s+(?:an?|the)?\s*(?P<role>.+?),?\s+i\s+(?:want|need|would like|wish|expect)\s+(?:to\s+)?"
    r"(?P<goal>.+?)(?:,?\s+so\s+that\s+(?P<benefit>.+))?\s*\.?\s*$",
    flags=re.IGNORECASE,
)


def parse_user_story(text: str) -> dict | None:
    """Split a Connextra-style story ("As a <role>, I want <goal> so that <benefit>")."""
    m = _STORY.match(text or "")
    if not m:
        return None
    return {k: (v.strip(" ,.") if v else None) for k, v in m.groupdict().items()}


def is_user_story(text: str) -> bool:
    return parse_user_story(text) is not None
