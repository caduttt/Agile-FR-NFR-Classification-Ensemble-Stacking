import pytest
import torch

from reqstack.models.base import MODEL_ORDER, build_base_learner, load_base_learner


@pytest.fixture(scope="module")
def corpus(synthetic_df):
    return synthetic_df.text.tolist()


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_learner_forward_backward_and_shapes(name, corpus):
    L = build_base_learner(name, 8, checkpoint="tiny-random", max_length=32, corpus=corpus, tiny_hidden=32)
    ds = L.make_dataset(corpus[:3], [0, 3, 7])
    batch = {k: torch.stack([ds[i][k] for i in range(3)]) for k in ds[0]}
    L.train()
    loss, _ = L(batch)
    loss.backward()
    assert torch.isfinite(loss)
    L.eval()
    with torch.no_grad():
        _, logits = L(batch)
    assert logits.shape == (3, 8)
    p = torch.softmax(logits, -1)
    assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-5)


def test_t5_encoder_head_mode(corpus):
    L = build_base_learner("t5", 8, checkpoint="tiny-random", max_length=32, corpus=corpus, t5_mode="encoder_head", tiny_hidden=32)
    ds = L.make_dataset(corpus[:2], [1, 2])
    batch = {k: torch.stack([ds[i][k] for i in range(2)]) for k in ds[0]}
    loss, logits = L(batch)
    assert logits.shape == (2, 8) and torch.isfinite(loss)


@pytest.mark.parametrize("name", ["bert", "t5"])
def test_save_load_roundtrip(name, corpus, tmp_path):
    L = build_base_learner(name, 8, checkpoint="tiny-random", max_length=32, corpus=corpus, tiny_hidden=32).eval()
    ds = L.make_dataset(corpus[:2], None)
    batch = {k: torch.stack([ds[i][k] for i in range(2)]) for k in ds[0]}
    with torch.no_grad():
        _, a = L(batch)
    L.save(tmp_path / name)
    L2 = load_base_learner(tmp_path / name).eval()
    with torch.no_grad():
        _, b = L2(batch)
    assert torch.allclose(a, b, atol=1e-5)


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        build_base_learner("gpt", 8)
