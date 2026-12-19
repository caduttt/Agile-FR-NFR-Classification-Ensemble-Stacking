"""Stage functions of the complete experimental pipeline (Fig. 3, Table 8).

Each stage reads the artefacts of the previous one from disk, so stages can be run
independently from ``scripts/`` or from the notebooks:

    prepare_data -> augment -> train_base_models -> build_meta_features -> train_meta
    -> evaluate -> run_ablation / run_classical_baselines / augmentation_study

Run directory: ``<paths.output_dir>/<experiment_name>/``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from reqstack.data.labels import LABEL2ID, LABELS, NUM_CLASSES
from reqstack.utils.config import Config, save_config
from reqstack.utils.io import ensure_dir, load_json, load_probs, save_json, save_probs
from reqstack.utils.logging import get_logger
from reqstack.utils.seed import get_device, set_seed

log = get_logger("reqstack.pipeline")

PRETTY = {"bert": "BERT", "deberta": "DeBERTa", "t5": "T5", "electra": "ELECTRA"}


# ============================================================================ paths
def run_dir(cfg: Config) -> Path:
    return ensure_dir(Path(cfg.paths.output_dir) / cfg.experiment_name)


def _p(cfg: Config, *parts: str) -> Path:
    return run_dir(cfg).joinpath(*parts)


def _read_split(cfg: Config, name: str) -> pd.DataFrame:
    if name == "train_aug":
        path = Path(cfg.paths.augmented_dir) / "train_aug.csv"
    else:
        path = Path(cfg.paths.processed_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the previous pipeline stage first")
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str)
    if "label_id" not in df.columns:
        df["label_id"] = df["label"].map(LABEL2ID)
    return df


# ===================================================================== 1. data prep
def prepare_data(cfg: Config) -> Dict[str, pd.DataFrame]:
    """Fig. 1: inspection -> cleaning -> normalisation -> label encoding -> stratified split."""
    from reqstack.data.loader import load_dataset
    from reqstack.data.preprocessing import TextPreprocessor, preprocess_dataframe
    from reqstack.data.splitting import stratified_split
    from reqstack.data.synthetic import generate_synthetic_dataset
    from reqstack.visualization.plots import plot_class_distribution

    set_seed(cfg.seed)
    d = cfg.data
    if d.get("synthetic", False):
        log.warning("Using the SYNTHETIC dataset (pipeline validation only, not the paper's corpus)")
        raw = generate_synthetic_dataset(d.get("synthetic_size", 2000), seed=cfg.seed)
    else:
        raw = load_dataset(cfg.paths.raw_data, d.get("text_col"), d.get("label_col"))

    pre = TextPreprocessor(**cfg.preprocessing)
    df = preprocess_dataframe(raw, pre)
    splits = stratified_split(df, d.train_size, d.val_size, d.test_size, seed=cfg.seed)

    out = ensure_dir(cfg.paths.processed_dir)
    for name, part in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        part.to_csv(out / f"{name}.csv", index=False)
    df.to_csv(out / "full_clean.csv", index=False)
    stats = {
        "n_total": len(df),
        "class_counts": df["label"].value_counts().to_dict(),
        "split_sizes": splits.sizes(),
        "split_class_counts": {n: p["label"].value_counts().to_dict() for n, p in (("train", splits.train), ("val", splits.val), ("test", splits.test))},
    }
    save_json(stats, out / "dataset_stats.json")
    (out / "preprocessing.json").write_text(json.dumps(asdict(pre), indent=2))
    plot_class_distribution(stats["class_counts"], "Requirement categories in the dataset", path=_p(cfg, "figures", "class_distribution.png"))
    log.info("Prepared data: %s", splits.sizes())
    return {"train": splits.train, "val": splits.val, "test": splits.test}


# ===================================================================== 2. augment
def augment(cfg: Config) -> pd.DataFrame:
    """Fig. 2 / Table 9: class-aware augmentation of the training split only."""
    from reqstack.augmentation.pipeline import AugmentationPipeline, build_augmenters
    from reqstack.augmentation.quality_filter import FilterConfig
    from reqstack.visualization.plots import plot_augmentation_effect

    set_seed(cfg.seed)
    train = _read_split(cfg, "train")
    out_dir = ensure_dir(cfg.paths.augmented_dir)
    a = cfg.augmentation
    if not a.get("enabled", True):
        log.info("Augmentation disabled - copying training split")
        train = train.assign(source_id=np.arange(len(train)), is_augmented=False, aug_method="original")
        train.to_csv(out_dir / "train_aug.csv", index=False)
        return train
    filt = a.get("filter", {})
    fcfg = FilterConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in filt.items()})
    pipe = AugmentationPipeline(
        build_augmenters(a, seed=cfg.seed),
        target_per_class=a.target_per_class,
        skip_labels=a.get("skip_labels", ["FR"]),
        candidates_per_source=a.get("candidates_per_source", 2),
        max_rounds=a.get("max_rounds", 6),
        filter_config=fcfg,
        seed=cfg.seed,
    )
    aug_df, report = pipe.run(train)
    aug_df.to_csv(out_dir / "train_aug.csv", index=False)
    table9 = report.to_frame()
    table9.to_csv(out_dir / "table9_augmentation.csv", index=False)
    save_json({"by_method": report.by_method, "filter_stats": report.filter_stats}, out_dir / "augmentation_report.json")
    plot_augmentation_effect(report.before, report.after, path=_p(cfg, "figures", "augmentation_distribution.png"))
    log.info("Augmentation summary (Table 9):\n%s", table9.to_string(index=False))
    return aug_df


# ============================================================== 3. base models
def _learner_factory(cfg: Config, name: str, corpus: Sequence[str]):
    from reqstack.models.base.registry import build_base_learner

    b = cfg.base_models
    spec = dict(b.models.get(name, {}))
    def build():
        return build_base_learner(
            name, NUM_CLASSES, checkpoint=spec.get("checkpoint"), max_length=spec.get("max_length", b.max_length),
            corpus=corpus, t5_mode=spec.get("t5_mode", "text2text"), classifier_dropout=spec.get("classifier_dropout"),
            tiny_hidden=spec.get("tiny_hidden", 64), tiny_layers=spec.get("tiny_layers", 2),
        )
    return build


def train_base_models(cfg: Config, models: Optional[Sequence[str]] = None, force: bool = False) -> Dict[str, Dict]:
    """Table 8 stages 2-3: fine-tune each base learner and store OOF / val / test probabilities."""
    from reqstack.training.base_trainer import BaseTrainConfig
    from reqstack.training.oof import run_base_model_stacking

    b = cfg.base_models
    device = get_device(cfg.get("device", "auto"))
    train = _read_split(cfg, "train_aug" if (Path(cfg.paths.augmented_dir) / "train_aug.csv").exists() else "train")
    val, test = _read_split(cfg, "val"), _read_split(cfg, "test")
    rd = run_dir(cfg)
    save_config(cfg, rd / "config.yaml")
    pre_src = Path(cfg.paths.processed_dir) / "preprocessing.json"
    if pre_src.exists():
        shutil.copy(pre_src, rd / "preprocessing.json")

    results = {}
    for name in models or b.order:
        out = rd / "base" / name
        if (out / "test.npz").exists() and not force:
            log.info("[%s] already trained - skipping (use force=True to retrain)", name)
            continue
        spec = dict(b.models.get(name, {}))
        tcfg = BaseTrainConfig.from_dict({**b.train, **spec.get("train", {}), "seed": cfg.seed})
        log.info("=== Base model %s | device=%s | strategy=%s ===", name, device, b.stacking_strategy)
        res = run_base_model_stacking(
            name, _learner_factory(cfg, name, train["text"].tolist()), train, val, test, tcfg,
            strategy=b.stacking_strategy, n_folds=b.n_folds, device=device, out_dir=out,
            save_model=b.get("save_models", True), seed=cfg.seed,
        )
        results[name] = res
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def load_base_probs(cfg: Config, order: Optional[Sequence[str]] = None, run: Optional[Path] = None) -> Dict[str, Dict[str, np.ndarray]]:
    run = run or run_dir(cfg)
    out = {}
    for name in order or cfg.base_models.order:
        d = run / "base" / name
        out[name] = {s: load_probs(d / f"{s}.npz") for s in ("val", "test")}
        if (d / "oof.npz").exists():
            out[name]["oof"] = load_probs(d / "oof.npz")
    return out


# ======================================================= 4. meta features (Eq. 10)
def build_meta_features(cfg: Config, order: Optional[Sequence[str]] = None, run: Optional[Path] = None, save: bool = True) -> Dict[str, np.ndarray]:
    """Return S_train / S_val / S_test (+ labels) according to the stacking strategy."""
    from reqstack.fusion.stacking import build_stacking_matrix
    from sklearn.model_selection import train_test_split

    order = list(order or cfg.base_models.order)
    probs = load_base_probs(cfg, order, run)
    first = probs[order[0]]
    S_val = build_stacking_matrix({n: probs[n]["val"]["probs"] for n in order}, order)
    S_test = build_stacking_matrix({n: probs[n]["test"]["probs"] for n in order}, order)
    y_val, y_test = first["val"]["labels"], first["test"]["labels"]
    strategy = cfg.base_models.stacking_strategy

    if strategy == "oof" and all("oof" in probs[n] for n in order):
        S_tr = build_stacking_matrix({n: probs[n]["oof"]["probs"] for n in order}, order)
        y_tr = first["oof"]["labels"]
        feats = {"S_train": S_tr, "y_train": y_tr, "S_val": S_val, "y_val": y_val, "S_test": S_test, "y_test": y_test}
    else:
        # holdout: meta-model learns from validation predictions; 20% of val kept for early stopping + calibration
        idx = np.arange(len(y_val))
        tr_idx, va_idx = train_test_split(idx, test_size=cfg.meta.get("holdout_val_fraction", 0.2), stratify=y_val, random_state=cfg.seed)
        feats = {"S_train": S_val[tr_idx], "y_train": y_val[tr_idx], "S_val": S_val[va_idx], "y_val": y_val[va_idx],
                 "S_test": S_test, "y_test": y_test}
    if save:
        np.savez_compressed(_p(cfg, "meta_features.npz"), **feats, order=np.array(order))
    log.info("Meta features (%s): train %s | val %s | test %s", strategy, feats["S_train"].shape, feats["S_val"].shape, feats["S_test"].shape)
    return feats


# ================================================================ 5. meta model
def train_meta(cfg: Config, feats: Optional[Dict[str, np.ndarray]] = None, order: Optional[Sequence[str]] = None,
               meta_overrides: Optional[dict] = None, save_dir: Optional[Path] = None, seed: Optional[int] = None):
    """Train the hybrid meta-model and fit its temperature on the validation set."""
    from reqstack.calibration.temperature_scaling import fit_temperature
    from reqstack.models.meta.hybrid_meta_model import build_meta_model
    from reqstack.training.meta_trainer import MetaTrainConfig, MetaTrainer

    seed = cfg.seed if seed is None else seed
    set_seed(seed)
    order = list(order or cfg.base_models.order)
    feats = feats or build_meta_features(cfg, order)
    mcfg = {**dict(cfg.meta), **(meta_overrides or {})}
    model = build_meta_model(mcfg, num_models=len(order), num_classes=NUM_CLASSES, model_names=order)
    trainer = MetaTrainer(model, MetaTrainConfig.from_dict({**dict(cfg.meta.train), "seed": seed}), get_device(cfg.get("device", "auto")))
    history = trainer.fit(feats["S_train"], feats["y_train"], feats["S_val"], feats["y_val"])

    T = 1.0
    if cfg.calibration.get("enabled", True):
        _, val_logits = trainer.predict(feats["S_val"])
        T = fit_temperature(val_logits, feats["y_val"])
        model.set_temperature(T)
        log.info("[meta] fitted temperature T = %.3f", T)
    if save_dir is not False:
        out = Path(save_dir) if save_dir else _p(cfg, "meta")
        model.save(out)
        save_json({"history": history, "temperature": T, "best_epoch": getattr(trainer, "best_epoch", None),
                   "num_parameters": model.num_parameters()}, out / "meta_training.json")
    return model, trainer, history, T


# ================================================================== 6. evaluate
def evaluate(cfg: Config) -> Dict[str, Dict[str, float]]:
    """Tables 10-11, Figs. 5-6, fusion-strategy comparison, significance tests, attention analysis."""
    from reqstack.calibration.ece import reliability_bins
    from reqstack.evaluation.metrics import compute_metrics, confusion, metrics_table, per_class_report, top_confusions
    from reqstack.evaluation.statistics import bootstrap_ci, mcnemar_test, paired_bootstrap_delta
    from reqstack.explain.attention_analysis import attention_by_class, disagreement_analysis, mean_attention, received_attention
    from reqstack.fusion.baselines import FUSION_BASELINES, LogisticStacker, weighted_average
    from reqstack.fusion.stacking import split_stacking_matrix
    from reqstack.models.meta.hybrid_meta_model import HybridMetaModel
    from reqstack.visualization import plots

    order = list(cfg.base_models.order)
    names = [PRETTY.get(n, n) for n in order]
    res_dir, fig_dir = ensure_dir(_p(cfg, "results")), ensure_dir(_p(cfg, "figures"))
    f = np.load(_p(cfg, "meta_features.npz"))
    S_test, y_test, S_val, y_val = f["S_test"], f["y_test"], f["S_val"], f["y_val"]
    P_test, P_val = split_stacking_matrix(S_test, len(order)), split_stacking_matrix(S_val, len(order))

    meta = HybridMetaModel.load(_p(cfg, "meta"))
    with torch.no_grad():
        det = {k: v.numpy() for k, v in meta(torch.as_tensor(S_test, dtype=torch.float32), return_details=True).items()}
    P_meta = det["probs"]
    save_probs(res_dir / "ensemble_test.npz", P_meta, y_test)

    # ---- Table 10: base models + proposed ensemble
    results = {nm: compute_metrics(y_test, P_test[:, m]) for m, nm in enumerate(names)}
    results["Proposed Ensemble"] = compute_metrics(y_test, P_meta)
    table10 = metrics_table(results)
    table10.to_csv(res_dir / "table10_models.csv")
    pd.DataFrame(results).T.to_csv(res_dir / "all_metrics_models.csv")
    log.info("Table 10\n%s", table10.to_string())

    # ---- fusion strategies (Table 3 comparison)
    fusion = {}
    for nm, fn in FUSION_BASELINES.items():
        fusion[nm] = compute_metrics(y_test, fn(P_test))
    w = [compute_metrics(y_val, P_val[:, m])["macro_f1"] for m in range(len(order))]
    fusion["weighted_average_valF1"] = compute_metrics(y_test, weighted_average(P_test, w))
    lr = LogisticStacker().fit(split_stacking_matrix(f["S_train"], len(order)), f["y_train"])
    fusion["logistic_regression_stacking"] = compute_metrics(y_test, lr.predict_proba(P_test))
    fusion["hybrid_meta_model (proposed)"] = results["Proposed Ensemble"]
    fusion_tbl = metrics_table(fusion)
    fusion_tbl.to_csv(res_dir / "fusion_strategies.csv")
    log.info("Fusion strategies\n%s", fusion_tbl.to_string())

    # ---- Table 11, confusion matrix (Fig. 6)
    t11 = per_class_report(y_test, P_meta)
    t11.to_csv(res_dir / "table11_per_class.csv", index=False)
    cm = confusion(y_test, P_meta)
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(res_dir / "confusion_matrix.csv")
    top_confusions(cm).to_csv(res_dir / "top_confusions.csv", index=False)
    plots.plot_confusion_matrix(cm, title="Confusion matrix - proposed ensemble", path=fig_dir / "fig6_confusion_matrix.png")
    plots.plot_confusion_matrix(cm, normalize=True, title="Row-normalised confusion matrix", path=fig_dir / "confusion_matrix_normalized.png")
    plots.plot_metric_heatmap(table10, path=fig_dir / "fig5_metric_heatmap.png")
    plots.plot_reliability_diagram({**{nm: reliability_bins(P_test[:, m], y_test) for m, nm in enumerate(names)},
                                    "Proposed Ensemble": reliability_bins(P_meta, y_test)}, path=fig_dir / "reliability_diagram.png")
    plots.plot_roc_curves(y_test, P_meta, path=fig_dir / "roc_curves_ensemble.png")

    # ---- significance vs. best single model
    best_m = int(np.argmax([results[n]["macro_f1"] for n in names]))
    pred_meta, pred_best = P_meta.argmax(1), P_test[:, best_m].argmax(1)
    sig = {
        "best_base_model": names[best_m],
        "ensemble_macro_f1_ci": bootstrap_ci(y_test, pred_meta),
        "best_base_macro_f1_ci": bootstrap_ci(y_test, pred_best),
        "paired_delta_macro_f1": paired_bootstrap_delta(y_test, pred_meta, pred_best),
        "mcnemar": mcnemar_test(y_test, pred_meta, pred_best),
    }
    save_json(sig, res_dir / "significance.json")

    # ---- interpretability (Table 5 / Table 6)
    if "attention" in det:
        A = det["attention"]
        plots.plot_attention_matrix(mean_attention(A), names, path=fig_dir / "attention_matrix.png")
        received_attention(A, names).to_csv(res_dir / "attention_received.csv")
        attention_by_class(A, y_test, names).round(4).to_csv(res_dir / "attention_by_class.csv")
    if "gates" in det:
        pd.DataFrame(det["gates"], columns=names).describe().round(4).to_csv(res_dir / "confidence_gates_summary.csv")
    disagreement_analysis(P_test, y_test, P_meta).round(4).to_csv(res_dir / "disagreement_analysis.csv", index=False)

    # ---- review flagging (Sec. 3.6.6)
    thr = cfg.inference.get("review_threshold", 0.6)
    conf = P_meta.max(1)
    flagged = conf < thr
    review = {"threshold": thr, "flagged_rate": float(flagged.mean()),
              "accuracy_auto_accepted": float((pred_meta[~flagged] == y_test[~flagged]).mean()) if (~flagged).any() else None,
              "accuracy_flagged": float((pred_meta[flagged] == y_test[flagged]).mean()) if flagged.any() else None}
    save_json(review, res_dir / "review_flagging.json")

    _write_report(cfg, table10, fusion_tbl, t11, sig, review)
    save_json(results, res_dir / "metrics.json")
    return results


def _write_report(cfg, table10, fusion_tbl, t11, sig, review) -> None:
    def md(df):
        return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()
    try:
        import tabulate  # noqa: F401
        fmt = md
    except ImportError:
        fmt = lambda d: "```\n" + d.to_string() + "\n```"  # noqa: E731
    text = [f"# Results - {cfg.experiment_name}", "",
            "## Table 10 - base models vs. proposed ensemble (test set)", fmt(table10), "",
            "## Fusion strategies (test set)", fmt(fusion_tbl), "",
            "## Table 11 - per-class performance of the proposed ensemble", fmt(t11.set_index("Class")), "",
            "## Significance vs. best base model", "```json", json.dumps(sig, indent=2), "```", "",
            "## Low-confidence review flagging", "```json", json.dumps(review, indent=2), "```"]
    (_p(cfg, "results") / "REPORT.md").write_text("\n".join(text))


# ================================================================== 7. ablation
def run_ablation(cfg: Config, seeds: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Table 12. Each setting retrains the meta-model (same seeds), re-fits T on validation."""
    from reqstack.evaluation.metrics import compute_metrics
    from reqstack.fusion.baselines import probability_average
    from reqstack.fusion.stacking import split_stacking_matrix
    from reqstack.visualization.plots import plot_ablation

    order = list(cfg.base_models.order)
    seeds = list(seeds or cfg.get("ablation", {}).get("seeds", [cfg.seed]))
    full = build_meta_features(cfg, order, save=False)

    def subset(feats, keep):
        idx = [order.index(k) for k in keep]
        out = {}
        for key, v in feats.items():
            if key.startswith("S_"):
                out[key] = split_stacking_matrix(v, len(order))[:, idx].reshape(v.shape[0], -1)
            else:
                out[key] = v
        return out

    settings = [("Full proposed ensemble", order, {}, full)]
    for n in order:
        keep = [m for m in order if m != n]
        settings.append((f"Without {PRETTY[n]}", keep, {}, subset(full, keep)))
    settings.append(("Without self-attention layer", order, {"use_attention": False}, full))
    settings.append(("Without confidence-aware fusion", order, {"use_confidence": False}, full))

    rows = {}
    for label, keep, overrides, feats in settings:
        runs = []
        for s in seeds:
            model, trainer, _, _ = train_meta(cfg, feats, keep, overrides, save_dir=False, seed=s)
            P = model.predict_proba(torch.as_tensor(feats["S_test"], dtype=torch.float32)).numpy()
            runs.append(compute_metrics(feats["y_test"], P))
        rows[label] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        if len(seeds) > 1:
            rows[label]["macro_f1_std"] = float(np.std([r["macro_f1"] for r in runs]))
        log.info("[ablation] %-35s macroF1 %.4f", label, rows[label]["macro_f1"])

    # simple average fusion (no meta-model)
    from reqstack.calibration.temperature_scaling import TemperatureScaler
    P_avg_val = probability_average(split_stacking_matrix(full["S_val"], len(order)))
    ts = TemperatureScaler().fit_from_probs(P_avg_val, full["y_val"])
    P_avg = ts.transform_probs(probability_average(split_stacking_matrix(full["S_test"], len(order))))
    rows["Simple average fusion"] = compute_metrics(full["y_test"], P_avg)

    # without augmentation: needs a second run trained with augmentation.enabled=false
    noaug = cfg.get("ablation", {}).get("no_augmentation_run")
    if noaug and (Path(noaug) / "base").exists():
        f2 = build_meta_features(cfg, order, run=Path(noaug), save=False)
        model, *_ = train_meta(cfg, f2, order, save_dir=False)
        P = model.predict_proba(torch.as_tensor(f2["S_test"], dtype=torch.float32)).numpy()
        rows["Without augmentation"] = compute_metrics(f2["y_test"], P)
    else:
        log.info("[ablation] 'Without augmentation' skipped: set ablation.no_augmentation_run to a run trained with augmentation disabled")

    df = pd.DataFrame(rows).T
    tbl = pd.DataFrame({
        "Accuracy": df["accuracy"], "Macro-F1": df["macro_f1"], "Log Loss": df["log_loss"], "ECE": df["ece"],
        "Macro-F1 Difference": df["macro_f1"] - df.loc["Full proposed ensemble", "macro_f1"],
    }).round(3)
    if "macro_f1_std" in df:
        tbl["Macro-F1 std"] = df["macro_f1_std"].round(4)
    out = ensure_dir(_p(cfg, "results"))
    tbl.to_csv(out / "table12_ablation.csv")
    plot_ablation(tbl, path=_p(cfg, "figures", "ablation_macro_f1.png"))
    log.info("Table 12\n%s", tbl.to_string())
    return tbl


# ========================================================= 8. classical baselines
def run_classical_baselines(cfg: Config, use_augmented: bool = True) -> pd.DataFrame:
    from reqstack.baselines.classical_ml import run_classical_baselines as _run
    from reqstack.evaluation.metrics import metrics_table

    train = _read_split(cfg, "train_aug") if use_augmented and (Path(cfg.paths.augmented_dir) / "train_aug.csv").exists() else _read_split(cfg, "train")
    test = _read_split(cfg, "test")
    res = _run(train, test, cfg.get("classical", {}).get("models"), NUM_CLASSES, cfg.seed)
    tbl = metrics_table({k: v["metrics"] for k, v in res.items()})
    ens_path = _p(cfg, "results", "metrics.json")
    if ens_path.exists():
        ens = load_json(ens_path)
        extra = metrics_table({k: ens[k] for k in ens})
        tbl = pd.concat([tbl, extra])
    tbl.to_csv(ensure_dir(_p(cfg, "results")) / "classical_baselines.csv")
    log.info("Classical baselines vs. transformers\n%s", tbl.to_string())
    return tbl


# ===================================================== 9. augmentation study (Fig. 4)
def augmentation_study(cfg: Config, model_name: str = "deberta",
                       settings: Optional[Dict[str, List[str]]] = None) -> pd.DataFrame:
    """Train one base learner under progressively richer augmentation pipelines and report
    macro-F1 and minority-NFR recall on the untouched test set (Fig. 4)."""
    from reqstack.augmentation.pipeline import AugmentationPipeline, build_augmenters
    from reqstack.augmentation.quality_filter import FilterConfig
    from reqstack.evaluation.metrics import compute_metrics
    from reqstack.training.base_trainer import BaseModelTrainer, BaseTrainConfig

    settings = settings or cfg.get("augmentation_study", {}).get("settings") or {
        "No augmentation": [],
        "Template variation": ["template_variation"],
        "Template + back translation": ["template_variation", "back_translation"],
        "Full pipeline": ["t5_paraphrase", "back_translation", "template_variation"],
    }
    train, val, test = _read_split(cfg, "train"), _read_split(cfg, "val"), _read_split(cfg, "test")
    spec = dict(cfg.base_models.models.get(model_name, {}))
    tcfg = BaseTrainConfig.from_dict({**cfg.base_models.train, **spec.get("train", {}), "seed": cfg.seed})
    device = get_device(cfg.get("device", "auto"))
    rows = {}
    a = dict(cfg.augmentation)
    for label, methods in settings.items():
        set_seed(cfg.seed)
        if methods:
            fcfg = FilterConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in a.get("filter", {}).items()})
            pipe = AugmentationPipeline(build_augmenters({**a, "methods": methods}, cfg.seed), a["target_per_class"],
                                        a.get("skip_labels", ["FR"]), a.get("candidates_per_source", 2), a.get("max_rounds", 6), fcfg, cfg.seed)
            tr, _ = pipe.run(train)
        else:
            tr = train
        learner = _learner_factory(cfg, model_name, tr["text"].tolist())()
        trainer = BaseModelTrainer(learner, tcfg, device)
        trainer.fit(tr["text"], tr["label_id"], val["text"], val["label_id"])
        P, _, _ = trainer.predict(test["text"].tolist())
        m = compute_metrics(test["label_id"].values, P)
        rows[label] = {"n_train": len(tr), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "minority_nfr_recall": m["minority_nfr_recall"]}
        log.info("[aug-study] %-30s macroF1 %.4f | NFR recall %.4f", label, m["macro_f1"], m["minority_nfr_recall"])
    df = pd.DataFrame(rows).T
    df.to_csv(ensure_dir(_p(cfg, "results")) / "fig4_augmentation_study.csv")
    from reqstack.visualization.plots import SERIES, _save, _style
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(df))
    ax.plot(x, df["macro_f1"], marker="o", linewidth=2, color=SERIES[0], label="Macro-F1")
    ax.plot(x, df["minority_nfr_recall"], marker="o", linewidth=2, color=SERIES[1], label="Minority NFR recall")
    ax.set_xticks(x, df.index, fontsize=8)
    ax.set_title(f"Impact of data augmentation ({PRETTY.get(model_name, model_name)})", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _save(fig, _p(cfg, "figures", "fig4_augmentation_impact.png"))
    return df
