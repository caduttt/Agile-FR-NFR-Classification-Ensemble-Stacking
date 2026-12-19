import numpy as np
import pytest

from reqstack.calibration import TemperatureScaler, expected_calibration_error, fit_temperature
from reqstack.evaluation import bootstrap_ci, compute_metrics, mcnemar_test, per_class_report
from reqstack.fusion import (LogisticStacker, build_stacking_matrix, confidence_weighted_average, majority_vote,
                             max_confidence_selection, probability_average, split_stacking_matrix, weighted_average)


@pytest.fixture
def P():
    rng = np.random.default_rng(0)
    return rng.dirichlet(np.ones(8), size=(50, 4))


def test_stacking_matrix_order_and_shape(P):
    probs = {n: P[:, i] for i, n in enumerate(["bert", "deberta", "t5", "electra"])}
    S = build_stacking_matrix(probs, ["bert", "deberta", "t5", "electra"])
    assert S.shape == (50, 32)
    assert np.allclose(split_stacking_matrix(S, 4)[:, 2], P[:, 2])


def test_stacking_rejects_non_probabilities(P):
    with pytest.raises(ValueError):
        build_stacking_matrix({"a": P[:, 0] * 2}, ["a"])


@pytest.mark.parametrize("fn", [majority_vote, probability_average, max_confidence_selection, confidence_weighted_average])
def test_fusion_outputs_are_distributions(fn, P):
    out = fn(P)
    assert out.shape == (50, 8) and np.allclose(out.sum(1), 1)


def test_weighted_average_equals_mean_for_equal_weights(P):
    assert np.allclose(weighted_average(P, [1, 1, 1, 1]), probability_average(P))


def test_majority_vote_picks_majority():
    P = np.zeros((1, 3, 3))
    P[0, 0, 1] = P[0, 1, 1] = 1.0
    P[0, 2, 2] = 1.0
    assert majority_vote(P).argmax() == 1


def test_logistic_stacker(P):
    y = P[:, 0].argmax(1)
    st = LogisticStacker(C=100).fit(P, y)
    assert (st.predict_proba(P).argmax(1) == y).mean() > 0.9


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 8, 2000)
    logits = rng.normal(size=(2000, 8))
    logits[np.arange(2000), y] += 1.5
    logits *= 4  # make it badly over-confident
    T = fit_temperature(logits, y)
    assert T > 1.5
    ts = TemperatureScaler().fit(logits, y)
    raw = np.exp(logits - logits.max(1, keepdims=True)); raw /= raw.sum(1, keepdims=True)
    cal = ts.transform_logits(logits)
    assert expected_calibration_error(cal, y) < expected_calibration_error(raw, y)
    assert (cal.argmax(1) == raw.argmax(1)).all()


def test_ece_zero_for_perfect_calibrated_one_hot():
    y = np.array([0, 1, 2, 3])
    assert expected_calibration_error(np.eye(8)[y], y) == 0


def test_compute_metrics_perfect_and_keys():
    y = np.repeat(np.arange(8), 5)
    m = compute_metrics(y, np.eye(8)[y] * 0.99 + 0.01 / 8)
    for k in ["accuracy", "macro_f1", "weighted_f1", "roc_auc", "log_loss", "ece", "minority_nfr_recall", "binary_f1_nfr"]:
        assert k in m
    assert m["accuracy"] == 1 and m["macro_f1"] == 1 and m["roc_auc"] == 1


def test_per_class_report_columns():
    y = np.repeat(np.arange(8), 3)
    df = per_class_report(y, np.eye(8)[y])
    assert list(df.columns) == ["Class", "Support", "Precision", "Recall", "F1-score"] and len(df) == 8


def test_significance_helpers():
    y = np.repeat(np.arange(8), 20)
    a = y.copy()
    b = y.copy(); b[:40] = (b[:40] + 1) % 8
    assert mcnemar_test(y, a, b)["p_value"] < 0.001
    ci = bootstrap_ci(y, a, n_boot=100)
    assert ci["low"] <= ci["point"] <= ci["high"]
