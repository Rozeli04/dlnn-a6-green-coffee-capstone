"""Modular training loop: LR scheduling, mixed precision (torch.cuda.amp), early stopping, best checkpoint."""
import math, time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .utils import classification_metrics, Timer


@dataclass
class TrainConfig:
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    scheduler: str = "none"          # "none" | "cosine"
    warmup_epochs: int = 0
    patience: int = 4                # early stopping on validation macro-F1
    amp: bool = True
    optimizer: str = "adam"          # "adam" | "adamw"


class EarlyStopping:
    def __init__(self, patience):
        self.patience, self.best, self.bad = patience, -math.inf, 0
    def step(self, value):
        if value > self.best: self.best, self.bad = value, 0; return True       # improved
        self.bad += 1; return False
    @property
    def stop(self):
        return self.bad >= self.patience


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); ys, ps, probs = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
        pr = out.float().softmax(1).cpu()
        ys.append(y); ps.append(pr.argmax(1)); probs.append(pr)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(probs).numpy()


def train_model(model, train_loader, val_loader, cfg: TrainConfig, device, ckpt_path: Path, log=print):
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay) if cfg.optimizer == "adamw"
           else torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay))
    steps_per_epoch = len(train_loader); total = cfg.epochs * steps_per_epoch; warm = cfg.warmup_epochs * steps_per_epoch
    def lr_lambda(step):
        if cfg.scheduler == "none": return 1.0
        if step < warm: return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)          # torch.cuda.amp mixed precision (new API name)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    stopper, history = EarlyStopping(cfg.patience), []
    for epoch in range(1, cfg.epochs + 1):
        model.train(); tot, n, t0 = 0.0, 0, time.perf_counter()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):            # FP16 forward pass on the GPU
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        if device.type == "cuda": torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        yv, pv, prv = predict(model, val_loader, device)
        vloss = float(nn.functional.nll_loss(torch.log(torch.tensor(prv).clamp_min(1e-8)), torch.tensor(yv)))
        m = classification_metrics(yv, pv)
        improved = stopper.step(m["macro_f1"])
        if improved:
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_macro_f1": m["macro_f1"], "config": asdict(cfg)}, ckpt_path)
        history.append({"epoch": epoch, "train_loss": tot / n, "val_loss": vloss, "val_acc": m["accuracy"],
                        "val_f1": m["macro_f1"], "lr": opt.param_groups[0]["lr"], "epoch_time_s": dt,
                        "train_samples_per_s": n / dt, "saved": improved})
        log(f"epoch {epoch:2d} | train loss {tot/n:.4f} | val loss {vloss:.4f} | val acc {m['accuracy']:.2f} | "
            f"val F1 {m['macro_f1']:.2f} | {dt:.1f}s{'  *best*' if improved else ''}")
        if stopper.stop:
            log(f"early stopping at epoch {epoch} (no val-F1 improvement for {cfg.patience} epochs)"); break
    return history


def loader_throughput(loader, n_batches=30):
    """Samples per second delivered by a DataLoader (decoding + augmentation only, no model)."""
    it = iter(loader); next(it)                              # warm-up: workers start
    with Timer() as t:
        n = 0
        for _ in range(n_batches):
            try: x, _ = next(it)
            except StopIteration: break
            n += len(x)
    return n / t.seconds
