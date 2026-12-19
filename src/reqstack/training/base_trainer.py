"""Supervised fine-tuning of one level-0 learner (Sec. 3.4, Eqs. 3-5; Table 7, left column).

* Optimiser: AdamW with decoupled weight decay (no decay on biases / LayerNorm).
* Linear warm-up then linear decay learning-rate schedule.
* Gradient clipping, gradient accumulation, mixed precision on CUDA.
* Validation each epoch; best checkpoint by validation macro-F1 (or loss); early stopping.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from reqstack.evaluation.metrics import compute_metrics
from reqstack.models.base.learner import BaseLearner
from reqstack.training.callbacks import EarlyStopping
from reqstack.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class BaseTrainConfig:
    epochs: int = 5
    batch_size: int = 16
    eval_batch_size: int = 64
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    grad_accum: int = 1
    fp16: bool = True
    patience: int = 2
    monitor: str = "macro_f1"   # or "loss"
    class_weighting: bool = False
    label_smoothing: float = 0.0
    num_workers: int = 0
    log_every: int = 50
    seed: int = 42

    @classmethod
    def from_dict(cls, d: dict) -> "BaseTrainConfig":
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(d).items() if k in allowed})


def _param_groups(model: torch.nn.Module, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "layernorm.weight")
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (nodecay if any(nd in n for nd in no_decay) or p.ndim == 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}]


def _linear_warmup(optimizer, warmup: int, total: int):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


class BaseModelTrainer:
    def __init__(self, learner: BaseLearner, config: BaseTrainConfig, device: Optional[torch.device] = None) -> None:
        self.learner = learner
        self.cfg = config
        self.device = device or torch.device("cpu")
        self.learner.to(self.device)
        self.history: List[Dict[str, float]] = []
        self.use_amp = bool(config.fp16 and self.device.type == "cuda")

    # ------------------------------------------------------------------ loaders
    def _loader(self, texts, labels, shuffle: bool, batch_size: int) -> DataLoader:
        ds = self.learner.make_dataset(list(texts), None if labels is None else list(labels))
        g = torch.Generator().manual_seed(self.cfg.seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=self.cfg.num_workers, generator=g)

    def _to(self, batch: dict) -> dict:
        return {k: v.to(self.device) for k, v in batch.items()}

    # --------------------------------------------------------------------- fit
    def fit(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[int],
        val_texts: Sequence[str],
        val_labels: Sequence[int],
    ) -> List[Dict[str, float]]:
        cfg = self.cfg
        if cfg.class_weighting:
            counts = np.bincount(np.asarray(train_labels), minlength=self.learner.num_labels).astype(float)
            w = counts.sum() / (len(counts) * np.maximum(counts, 1))
            self.learner.set_loss_options(w.tolist(), cfg.label_smoothing)
        else:
            self.learner.set_loss_options(None, cfg.label_smoothing)

        train_dl = self._loader(train_texts, train_labels, True, cfg.batch_size)
        steps_per_epoch = math.ceil(len(train_dl) / cfg.grad_accum)
        total = steps_per_epoch * cfg.epochs
        opt = torch.optim.AdamW(_param_groups(self.learner, cfg.weight_decay), lr=cfg.lr)
        sched = _linear_warmup(opt, int(cfg.warmup_ratio * total), total)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        stopper = EarlyStopping(cfg.patience, "max" if cfg.monitor != "loss" else "min")

        step = 0
        for epoch in range(1, cfg.epochs + 1):
            self.learner.train()
            t0, running, nb = time.time(), 0.0, 0
            opt.zero_grad(set_to_none=True)
            for i, batch in enumerate(train_dl):
                batch = self._to(batch)
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    loss, _ = self.learner(batch)
                    loss = loss / cfg.grad_accum
                scaler.scale(loss).backward()
                if (i + 1) % cfg.grad_accum == 0 or (i + 1) == len(train_dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.learner.parameters(), cfg.max_grad_norm)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                running += float(loss.detach()) * cfg.grad_accum
                nb += 1
                if cfg.log_every and step and step % cfg.log_every == 0 and (i + 1) % cfg.grad_accum == 0:
                    log.info("[%s] epoch %d step %d loss %.4f", self.learner.name, epoch, step, running / nb)

            val_probs, _, val_loss = self.predict(val_texts, val_labels)
            m = compute_metrics(val_labels, val_probs)
            rec = {"epoch": epoch, "train_loss": running / max(1, nb), "val_loss": val_loss,
                   "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "seconds": time.time() - t0}
            self.history.append(rec)
            log.info("[%s] epoch %d | train_loss %.4f | val_loss %.4f | val_acc %.4f | val_macroF1 %.4f",
                     self.learner.name, epoch, rec["train_loss"], val_loss, m["accuracy"], m["macro_f1"])
            monitor_value = val_loss if cfg.monitor == "loss" else m["macro_f1"]
            if stopper.step(monitor_value, self.learner, epoch):
                log.info("[%s] early stopping at epoch %d (best epoch %d)", self.learner.name, epoch, stopper.best_epoch)
                break
        stopper.restore(self.learner)
        return self.history

    # ----------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, texts: Sequence[str], labels: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (probabilities (N,C), logits (N,C), mean loss or nan)."""
        self.learner.eval()
        dl = self._loader(texts, labels, False, self.cfg.eval_batch_size)
        all_logits, losses = [], []
        for batch in dl:
            batch = self._to(batch)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                loss, logits = self.learner(batch)
            all_logits.append(logits.float().cpu())
            if loss is not None:
                losses.append(float(loss))
        logits = torch.cat(all_logits).numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
        return probs, logits, float(np.mean(losses)) if losses else float("nan")

    def config_dict(self) -> dict:
        return asdict(self.cfg)
