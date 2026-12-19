"""Label space of the task (Eq. 2): Y = {FR, CM, MN, SE, PE, PO, RL, US}, C = 8.

NFR sub-classes follow the ISO/IEC 25010 product-quality model.
"""

from __future__ import annotations

from typing import Dict, List

# Order matters: it fixes the column order of every probability vector in the framework.
LABELS: List[str] = ["FR", "CM", "MN", "SE", "PE", "PO", "RL", "US"]

LABEL_NAMES: Dict[str, str] = {
    "FR": "Functional Requirement",
    "CM": "Compatibility",
    "MN": "Maintainability",
    "SE": "Security",
    "PE": "Performance Efficiency",
    "PO": "Portability",
    "RL": "Reliability",
    "US": "Usability",
}

NUM_CLASSES: int = len(LABELS)
LABEL2ID: Dict[str, int] = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: lab for lab, i in LABEL2ID.items()}

NFR_LABELS: List[str] = [lab for lab in LABELS if lab != "FR"]

# Common spellings found in public agile-requirement corpora -> canonical code.
ALIASES: Dict[str, str] = {
    "f": "FR", "fr": "FR", "functional": "FR", "functional requirement": "FR",
    "cm": "CM", "compatibility": "CM", "co": "CM",
    "mn": "MN", "maintainability": "MN", "ma": "MN",
    "se": "SE", "security": "SE", "sec": "SE",
    "pe": "PE", "performance": "PE", "performance efficiency": "PE", "perf": "PE",
    "po": "PO", "portability": "PO", "port": "PO",
    "rl": "RL", "reliability": "RL", "re": "RL", "rel": "RL",
    "us": "US", "usability": "US", "usa": "US", "u": "US",
}

# Reference class distribution reported in Table 1 of the paper.
PAPER_DISTRIBUTION: Dict[str, int] = {
    "FR": 6457, "US": 780, "SE": 701, "CM": 481, "RL": 432, "PE": 395, "PO": 381, "MN": 379,
}

# Labels used for the coarse binary FR vs. NFR view.
BINARY_LABELS: List[str] = ["FR", "NFR"]


def normalize_label(raw: str) -> str:
    """Map a raw label string to one of the canonical codes in :data:`LABELS`.

    Raises ``ValueError`` for unknown labels so that bad rows are surfaced early
    during dataset inspection rather than silently dropped.
    """
    if raw is None:
        raise ValueError("Label is None")
    key = str(raw).strip()
    if key.upper() in LABEL2ID:
        return key.upper()
    low = key.lower()
    if low in ALIASES:
        return ALIASES[low]
    raise ValueError(f"Unknown requirement label: {raw!r}")


def to_binary(label: str) -> str:
    """Collapse an 8-way label to FR / NFR."""
    return "FR" if label == "FR" else "NFR"
