import numpy as np
import pytest
import torch

from reqstack.models.meta import ConfidenceAwareSelfAttention, HybridMetaModel, MetaModelConfig, confidence_features
from reqstack.training.meta_trainer import MetaTrainConfig, MetaTrainer


def _S(B=6, M=4, C=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(B, M, C, generator=g) * 3, -1)


def test_shapes_follow_paper_equations():
    m = HybridMetaModel(MetaModelConfig()).eval()
    S = _S()
    out = m(S.view(6, 32), return_details=True)               # Eq. (11): 1 x 32 input
    assert out["logits"].shape == (6, 8)
    assert out["attention"].shape == (6, 4, 4)               # Eq. (19)
    assert torch.allclose(out["attention"].sum(-1), torch.ones(6, 4), atol=1e-5)
    assert out["fusion"].shape == (6, 4 * m.config.d_f)      # Eq. (21)
    assert torch.allclose(out["confidence"], out["probs"].max(-1).values)  # Eq. (28)


def test_wrong_input_width_raises():
    with pytest.raises(ValueError):
        HybridMetaModel(MetaModelConfig())(torch.rand(2, 30))


@pytest.mark.parametrize("att,conf", [(True, True), (True, False), (False, True), (False, False)])
def test_ablation_switches(att, conf):
    m = HybridMetaModel(MetaModelConfig(use_attention=att, use_confidence=conf)).eval()
    out = m(_S(), return_details=True)
    assert ("attention" in out) == att and ("gates" in out) == conf


def test_three_model_variant():
    m = HybridMetaModel(MetaModelConfig(num_models=3))
    assert m(_S(M=3).view(6, 24)).shape == (6, 8)


def test_temperature_preserves_argmax():
    m = HybridMetaModel(MetaModelConfig()).eval()
    S = _S()
    p1 = m.predict_proba(S)
    m.set_temperature(2.5)
    p2 = m.predict_proba(S)
    assert torch.equal(p1.argmax(-1), p2.argmax(-1))
    assert (p2.max(-1).values <= p1.max(-1).values + 1e-6).all()


def test_confidence_bias_shifts_attention_toward_confident_model():
    torch.manual_seed(0)
    att = ConfidenceAwareSelfAttention(16, 16, num_heads=2, dropout=0.0).eval()
    H = torch.zeros(1, 4, 16)                                  # identical content -> uniform attention
    _, A0 = att(H, None)
    _, A1 = att(H, torch.tensor([[0.9, 0.1, 0.1, 0.1]]))
    assert torch.allclose(A0, torch.full_like(A0, 0.25), atol=1e-6)
    assert (A1[..., 0] > 0.5).all()


def test_confidence_features_ranges():
    k = confidence_features(_S())
    assert k.shape == (6, 4, 3) and (k >= -1e-6).all() and (k <= 1 + 1e-6).all()


def test_meta_model_learns_simple_rule(tmp_path):
    """The meta-model must learn to trust model 2 when the other models are noise."""
    rng = np.random.default_rng(0)
    N, M, C = 600, 4, 8
    y = rng.integers(0, C, N)
    P = rng.dirichlet(np.ones(C), size=(N, M))
    P[np.arange(N), 2] = 0.3 * P[np.arange(N), 2] + 0.7 * np.eye(C)[y]
    S = P.reshape(N, -1).astype(np.float32)
    model = HybridMetaModel(MetaModelConfig())
    tr = MetaTrainer(model, MetaTrainConfig(epochs=60, patience=60, verbose_every=0, prob_jitter=0.0))
    tr.fit(S[:450], y[:450], S[450:], y[450:])
    acc = (tr.predict(S[450:])[0].argmax(1) == y[450:]).mean()
    assert acc > 0.9
    model.save(tmp_path)
    again = HybridMetaModel.load(tmp_path)
    assert np.allclose(again.predict_proba(torch.as_tensor(S[:5])).numpy(), model.eval().predict_proba(torch.as_tensor(S[:5])).numpy(), atol=1e-6)
