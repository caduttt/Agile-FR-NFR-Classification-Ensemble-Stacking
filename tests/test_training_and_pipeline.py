"""Integration tests: OOF cross-fitting leakage control + a miniature end-to-end pipeline."""
import numpy as np
import pandas as pd
import pytest

from reqstack.data.labels import LABEL2ID


def test_oof_keeps_augmented_samples_with_their_source(monkeypatch):
    """Augmented rows derived from a held-out story must never be in that fold's training set."""
    import reqstack.training.oof as oof

    seen = []

    class FakeTrainer:
        def __init__(self, learner, cfg, device=None):
            pass

        def fit(self, tr_text, tr_y, va_text, va_y):
            seen.append(set(tr_text))
            return []

        def predict(self, texts, labels=None):
            n = len(texts)
            return np.full((n, 8), 1 / 8), np.zeros((n, 8)), 0.0

    monkeypatch.setattr(oof, "BaseModelTrainer", FakeTrainer)
    orig = pd.DataFrame({"text": [f"story {i}" for i in range(40)], "label_id": [i % 2 for i in range(40)]})
    orig["source_id"] = range(40)
    orig["is_augmented"] = False
    aug = pd.DataFrame({"text": [f"variant of {i}" for i in range(40)], "label_id": [i % 2 for i in range(40)],
                        "source_id": range(40), "is_augmented": True})
    train = pd.concat([orig, aug], ignore_index=True)
    val = orig.head(4)
    res = oof.run_base_model_stacking("x", lambda: object(), train, val, val, None, strategy="oof", n_folds=4)
    assert res["oof_probs"].shape == (40, 8)
    from reqstack.data.splitting import make_folds
    for k, (_, va) in enumerate(make_folds(orig.label_id.values, 4, 42)):
        held = {f"story {i}" for i in va} | {f"variant of {i}" for i in va}
        assert not (held & seen[k])


@pytest.mark.slow
def test_mini_end_to_end(tmp_path):
    from reqstack import pipeline as P
    from reqstack.utils.config import load_config

    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "smoke.yaml", overrides=[
        f"paths.processed_dir={tmp_path}/proc", f"paths.augmented_dir={tmp_path}/aug", f"paths.output_dir={tmp_path}/out",
        "data.synthetic_size=500", "augmentation.target_per_class=50", "base_models.n_folds=2",
        "base_models.train.epochs=2", "meta.train.epochs=10", "base_models.order=[bert,t5]",
    ])
    P.prepare_data(cfg)
    P.augment(cfg)
    P.train_base_models(cfg)
    feats = P.build_meta_features(cfg)
    assert feats["S_train"].shape[1] == 16
    P.train_meta(cfg)
    res = P.evaluate(cfg)
    assert "Proposed Ensemble" in res
    assert (tmp_path / "out" / "run_smoke" / "results" / "table10_models.csv").exists()

    from reqstack.inference import ReqStackPredictor
    pred = ReqStackPredictor.from_run_dir(tmp_path / "out" / "run_smoke", device="cpu").predict_one("As a user, I want my data encrypted.")
    assert pred.label in LABEL2ID and 0 <= pred.confidence <= 1
