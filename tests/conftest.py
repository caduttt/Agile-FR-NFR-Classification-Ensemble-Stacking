import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def synthetic_df():
    from reqstack.data.synthetic import generate_synthetic_dataset
    return generate_synthetic_dataset(800, seed=0)


@pytest.fixture(scope="session")
def clean_df(synthetic_df):
    from reqstack.data.preprocessing import preprocess_dataframe
    return preprocess_dataframe(synthetic_df)
