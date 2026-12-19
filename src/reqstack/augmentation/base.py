"""Common interface for augmenters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Sequence


class Augmenter(ABC):
    """An augmenter maps each input text to ``n`` candidate variants."""

    name: str = "augmenter"

    @abstractmethod
    def generate(self, texts: Sequence[str], n: int = 1) -> List[List[str]]:
        """Return, for each input text, a list of up to ``n`` candidates."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class CallableAugmenter(Augmenter):
    """Wrap any ``f(text, n) -> list[str]`` (useful for tests and for plugging in LLM APIs)."""

    def __init__(self, fn: Callable[[str, int], List[str]], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def generate(self, texts: Sequence[str], n: int = 1) -> List[List[str]]:
        return [list(self.fn(t, n))[:n] for t in texts]


def batched(seq: Sequence, size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]
