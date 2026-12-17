from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .train import augment, predict, prepare_batch

BN = torch.nn.modules.batchnorm._BatchNorm


@torch.no_grad()
def adapt_bn(model, crops: torch.Tensor, cfg: dict, device: str, batch_size: int = 128, seed: int = 0):
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, BN)]
    for m in layers:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    order = np.random.default_rng(seed).permutation(len(crops))
    size = min(batch_size, len(order))
    for k in range(len(order) // size):
        x = crops[torch.from_numpy(order[k * size:(k + 1) * size])].to(device).float() / 255
        with torch.autocast(device, enabled=device == "cuda"):
            model(prepare_batch(x, model, cfg["img_size"]))
    return model.eval()


def predict_tta(model, crops: torch.Tensor, cfg: dict, device: str) -> np.ndarray:
    views = [torch.rot90(x, k, (2, 3)) for x in (crops, crops.flip(3)) for k in range(4)]
    return np.mean([predict(model, v, cfg, device) for v in views], axis=0)


def pick_local(pool: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    assert n <= len(pool), f"в наборе только {len(pool)} клеток"
    rng = np.random.default_rng(seed)
    pos, neg = (rng.permutation(pool.index[pool["label"] == c]) for c in (1, 0))
    k = int(np.clip(round(n * len(pos) / len(pool)), 1, n - 1))
    return np.concatenate([pos[:k], neg[:n - k]])


def finetune(model, crops: torch.Tensor, labels, cfg: dict, device: str, lr: float, steps: int = 200,
             batch_size: int = 32, freeze_bn: bool = True, seed: int = 0, on_step=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.tensor(np.asarray(labels), dtype=torch.float32)
    size, warm = min(batch_size, len(y)), steps // 10
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, BN):
                m.eval()
    order = np.empty(0, dtype=int)
    for _ in range(steps):
        if len(order) < size:
            order = np.concatenate([order, rng.permutation(len(y))])
        idx, order = torch.from_numpy(order[:size]), order[size:]
        x = prepare_batch(augment(crops[idx].to(device).float() / 255, cfg), model, cfg["img_size"])
        with torch.autocast(device, enabled=device == "cuda"):
            z = model(x).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(z.float(), y[idx].to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if on_step:
            on_step()
    return model.eval()
