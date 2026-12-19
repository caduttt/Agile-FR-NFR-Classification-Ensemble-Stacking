import pandas as pd
import pytest

from reqstack.data.labels import LABELS, NUM_CLASSES, normalize_label, to_binary
from reqstack.data.loader import load_dataset


def test_label_space_matches_paper():
    assert LABELS == ["FR", "CM", "MN", "SE", "PE", "PO", "RL", "US"]
    assert NUM_CLASSES == 8


@pytest.mark.parametrize("raw,expected", [("F", "FR"), ("security", "SE"), ("Performance Efficiency", "PE"), ("us", "US"), (" po ", "PO")])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_normalize_label_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_label("legal")


def test_to_binary():
    assert to_binary("FR") == "FR" and to_binary("SE") == "NFR"


def test_loader_autodetects_columns_and_cleans(tmp_path):
    df = pd.DataFrame({"User Story": ["As a user, I want x.", "As a user, I want x.", None, "As admin I want logs", "bad"],
                       "Class": ["F", "F", "SE", "security", "legal"]})
    p = tmp_path / "d.csv"
    df.to_csv(p, index=False)
    out = load_dataset(p, verbose=False)
    assert list(out.columns) == ["text", "label"]
    assert len(out) == 2            # duplicate, missing and unknown-label rows removed
    assert set(out.label) == {"FR", "SE"}
