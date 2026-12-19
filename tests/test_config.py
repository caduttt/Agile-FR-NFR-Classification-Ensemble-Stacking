from pathlib import Path

from reqstack.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_mirrors_paper():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.base_models.order == ["bert", "deberta", "t5", "electra"]
    assert (cfg.data.train_size, cfg.data.val_size, cfg.data.test_size) == (0.70, 0.15, 0.15)
    assert cfg.augmentation.target_per_class == 800


def test_inheritance_and_overrides():
    cfg = load_config(ROOT / "configs" / "smoke.yaml", overrides=["meta.dropout=0.5", "seed=7"])
    assert cfg.data.synthetic is True
    assert cfg.meta.dropout == 0.5 and cfg.seed == 7
    assert cfg.meta.d_attn == 64                     # inherited from default.yaml
    assert cfg.base_models.models.deberta.train.lr == 2.0e-3


def test_experiment_configs_load():
    for p in (ROOT / "configs" / "experiments").glob("*.yaml"):
        assert load_config(p).experiment_name
