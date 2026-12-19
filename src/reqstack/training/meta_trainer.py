"""Training of the hybrid meta-model (Sec. 3.7; Table 7, right column; Table 8 stage 5).

Input  : stacked probability vectors S in R^{N x 4C}
Loss   : categorical cross-entropy (optionally class-weighted / label-smoothed)
Optim  : AdamW, cosine LR decay, early stopping on validation macro-F1
Extras : optional "probability jitter" augmentation of S (Dirichlet mixing with the
         uniform distribution) to discourage memorising exact confidence patterns.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from reqstack.evaluation.metrics import compute_metrics
from reqstack.models.meta.hybrid_meta_model import HybridMetaModel
from reqstack.training.callbacks import EarlyStopping
from reqstack.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class MetaTrainConfig:
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 25
    monitor: str = "macro_f1"
    class_weighting: bool = True
    label_smoothing: float = 0.05
    prob_jitter: float = 0.05
    max_grad_norm: float = 5.0
    seed: int = 42
    verbose_every: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "MetaTrainConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(d).items() if k in allowed})


class MetaTrainer:
    def __init__(self, model: HybridMetaModel, config: MetaTrainConfig, device: Optional[torch.device] = None) -> None:
        self.model = model
        self.cfg = config
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.history: List[Dict[str, float]] = []

    def _jitter(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg.prob_jitter <= 0:
            return x
        M, C = self.model.config.num_models, self.model.config.num_classes
        S = x.view(-1, M, C)
        lam = torch.rand(S.size(0), M, 1, device=S.device) * self.cfg.prob_jitter
        noise = torch.distributions.Dirichlet(torch.ones(C, device=S.device)).sample((S.size(0), M))
        return ((1 - lam) * S + lam * noise).view_as(x)

    def fit(self, S_train: np.ndarray, y_train: np.ndarray, S_val: np.ndarray, y_val: np.ndarray) -> List[Dict[str, float]]:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        C = self.model.config.num_classes
        Xtr = torch.as_tensor(S_train, dtype=torch.float32)
        ytr = torch.as_tensor(y_train, dtype=torch.long)
        g = torch.Generator().manual_seed(cfg.seed)
        dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=cfg.batch_size, shuffle=True, generator=g)

        weight = None
        if cfg.class_weighting:
            counts = np.bincount(np.asarray(y_train), minlength=C).astype(float)
            weight = torch.tensor(counts.sum() / (C * np.maximum(counts, 1)), dtype=torch.float32, device=self.device)
        crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
        stopper = EarlyStopping(cfg.patience, "min" if cfg.monitor == "loss" else "max")
        self.model.set_temperature(1.0)

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            t0, tot, n = time.time(), 0.0, 0
            for xb, yb in dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(self._jitter(xb))
                loss = crit(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                opt.step()
                tot += float(loss) * len(yb)
                n += len(yb)
            sched.step()
            probs, logits = self.predict(S_val)
            val_loss = float(nn.functional.cross_entropy(torch.as_tensor(logits), torch.as_tensor(y_val, dtype=torch.long)))
            m = compute_metrics(y_val, probs)
            rec = {"epoch": epoch, "train_loss": tot / max(1, n), "val_loss": val_loss, "val_accuracy": m["accuracy"],
                   "val_macro_f1": m["macro_f1"], "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
            self.history.append(rec)
            if cfg.verbose_every and (epoch == 1 or epoch % cfg.verbose_every == 0):
                log.info("[meta] epoch %3d | train %.4f | val_loss %.4f | val_acc %.4f | val_macroF1 %.4f",
                         epoch, rec["train_loss"], val_loss, m["accuracy"], m["macro_f1"])
            if stopper.step(val_loss if cfg.monitor == "loss" else m["macro_f1"], self.model, epoch):
                log.info("[meta] early stopping at epoch %d (best %d, %s=%.4f)", epoch, stopper.best_epoch, cfg.monitor, stopper.best)
                break
        stopper.restore(self.model)
        self.best_epoch = stopper.best_epoch
        return self.history

    @torch.no_grad()
    def predict(self, S: np.ndarray, batch_size: int = 1024):
        self.model.eval()
        X = torch.as_tensor(S, dtype=torch.float32)
        logits = torch.cat([self.model(X[i : i + batch_size].to(self.device)).cpu() for i in range(0, len(X), batch_size)])
        return torch.softmax(logits, -1).numpy(), logits.numpy()

    @torch.no_grad()
    def predict_details(self, S: np.ndarray) -> Dict[str, np.ndarray]:
        self.model.eval()
        out = self.model(torch.as_tensor(S, dtype=torch.float32, device=self.device), return_details=True)
        return {k: v.cpu().numpy() for k, v in out.items()}

    def config_dict(self) -> dict:
        return asdict(self.cfg)
