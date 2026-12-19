"""Figures for the results section (Figs. 4-6 and supporting plots).

Static matplotlib figures with a single, colour-vision-deficiency-validated categorical
palette (fixed slot order), a one-hue sequential blue ramp for magnitude (confusion
matrices, metric heatmaps), thin marks, recessive grid and direct labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from reqstack.data.labels import LABELS  # noqa: E402

# Categorical slots (fixed order; never cycled)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("reqstack_blue", BLUE_RAMP)

# Fixed colour per entity so that filtering never repaints survivors.
MODEL_COLORS = {"BERT": SERIES[0], "DeBERTa": SERIES[1], "T5": SERIES[2], "ELECTRA": SERIES[3],
                "Proposed Ensemble": SERIES[6]}


def _style(ax, grid_axis: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _save(fig, path: Optional[str | Path]):
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return fig


def _ink_for(value: float, vmax: float) -> str:
    return "#ffffff" if value > 0.55 * vmax else INK


# ------------------------------------------------------------------ data figures
def plot_class_distribution(counts: Dict[str, int], title: str = "Class distribution", path=None):
    labs = sorted(counts, key=lambda k: -counts[k])
    vals = [counts[l] for l in labs]
    total = sum(vals)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(labs, vals, color=SERIES[0], width=0.6, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{100 * v / total:.1f}%", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_ylabel("Instances")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, max(vals) * 1.18)
    _style(ax)
    return _save(fig, path)


def plot_augmentation_effect(before: Dict[str, int], after: Dict[str, int], path=None, title="Training set before and after augmentation"):
    labs = sorted(before, key=lambda k: -before[k])
    x = np.arange(len(labs))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(x - w / 2, [before[l] for l in labs], w, label="Original", color=SERIES[0], edgecolor="white", linewidth=2)
    ax.bar(x + w / 2, [after.get(l, 0) for l in labs], w, label="After augmentation", color=SERIES[1], edgecolor="white", linewidth=2)
    ax.set_xticks(x, labs)
    ax.set_ylabel("Training instances")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    _style(ax)
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str] = LABELS, normalize: bool = False, title="Confusion matrix", path=None):
    M = cm.astype(float)
    if normalize:
        M = M / M.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(M, cmap=SEQ, vmin=0)
    vmax = M.max() if M.size else 1
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = f"{M[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=_ink_for(M[i, j], vmax))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax, grid_axis="")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    return _save(fig, path)


def plot_metric_heatmap(table, title="Key performance metrics", path=None, lower_is_better: Sequence[str] = ("log_loss", "ece")):
    """Fig. 5. ``table``: DataFrame (models x metrics). Columns where lower is better are
    shaded on an inverted scale so darker always means better."""
    import pandas as pd

    df = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    vals = df.values.astype(float)
    shade = np.zeros_like(vals)
    for j, col in enumerate(df.columns):
        v = vals[:, j]
        rng = (v.max() - v.min()) or 1.0
        s = (v - v.min()) / rng
        shade[:, j] = 1 - s if col in lower_is_better else s
    fig, ax = plt.subplots(figsize=(1.3 * len(df.columns) + 2, 0.55 * len(df) + 1.6))
    ax.imshow(shade, cmap=SEQ, vmin=-0.15, vmax=1.0, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.3f}", ha="center", va="center", fontsize=9, color=_ink_for(shade[i, j], 1.0))
    ax.set_xticks(range(len(df.columns)), [c.replace("_", " ") for c in df.columns], rotation=0)
    ax.set_yticks(range(len(df)), df.index)
    ax.set_title(title + "  (darker = better)", loc="left", fontsize=11)
    _style(ax, grid_axis="")
    return _save(fig, path)


def plot_reliability_diagram(curves: Dict[str, Dict[str, np.ndarray]], title="Reliability diagram", path=None):
    """``curves``: name -> output of :func:`reqstack.calibration.reliability_bins`."""
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    for k, (name, b) in enumerate(curves.items()):
        m = b["counts"] > 0
        col = MODEL_COLORS.get(name, SERIES[k % len(SERIES)])
        ax.plot(b["confidence"][m], b["accuracy"][m], marker="o", markersize=5, linewidth=2, color=col, label=name)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    _style(ax, grid_axis="both")
    return _save(fig, path)


def plot_attention_matrix(A: np.ndarray, model_names: Sequence[str], title="Mean attention between base models", path=None):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(A, cmap=SEQ, vmin=0, vmax=max(1e-6, A.max()))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=9, color=_ink_for(A[i, j], A.max()))
    ax.set_xticks(range(len(model_names)), model_names)
    ax.set_yticks(range(len(model_names)), model_names)
    ax.set_xlabel("Attended model (key)")
    ax.set_ylabel("Attending model (query)")
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax, grid_axis="")
    return _save(fig, path)


def plot_training_curves(history: List[Dict[str, float]], title="Training curves", path=None):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(ep, [h["train_loss"] for h in history], color=SERIES[0], linewidth=2, label="train loss")
    axes[0].plot(ep, [h["val_loss"] for h in history], color=SERIES[1], linewidth=2, label="validation loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_title("Loss", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    axes[1].plot(ep, [h["val_macro_f1"] for h in history], color=SERIES[2], linewidth=2, label="validation macro-F1")
    axes[1].plot(ep, [h["val_accuracy"] for h in history], color=SERIES[6], linewidth=2, label="validation accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_title("Validation metrics", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK2)
    for a in axes:
        _style(a)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    return _save(fig, path)


def plot_ablation(df, metric: str = "Macro-F1", title="Ablation study", path=None):
    """Horizontal bars of ``metric`` per setting, full model highlighted."""
    d = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(d) + 1.2))
    colors = [SERIES[6] if "Full" in str(s) else SERIES[0] for s in d.index]
    bars = ax.barh(d.index, d[metric], color=colors, height=0.6, edgecolor="white", linewidth=2)
    lo = d[metric].min()
    hi = d[metric].max()
    pad = (hi - lo) * 0.4 + 0.005
    ax.set_xlim(max(0, lo - pad), min(1.0, hi + pad))
    for b, v in zip(bars, d[metric]):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(metric)
    ax.set_title(title, loc="left", fontsize=11)
    _style(ax, grid_axis="x")
    return _save(fig, path)


def plot_roc_curves(y_true: np.ndarray, probs: np.ndarray, labels: Sequence[str] = LABELS, title="One-vs-rest ROC curves", path=None):
    from sklearn.metrics import auc, roc_curve

    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
    for c, name in enumerate(labels):
        t = (y_true == c).astype(int)
        if t.sum() == 0 or t.sum() == len(t):
            continue
        fpr, tpr, _ = roc_curve(t, probs[:, c])
        ax.plot(fpr, tpr, linewidth=1.6, color=SERIES[c % len(SERIES)], label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower right")
    _style(ax, grid_axis="both")
    return _save(fig, path)
