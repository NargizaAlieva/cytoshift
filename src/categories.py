from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from .evaluate import boot_weights
from .train import augment, fingerprint, predict, prepare_batch

CATS = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]
GRADES = ["норма", "лёгкие", "тяжёлые"]
GRADE_OF = np.array([0, 1, 1, 2, 2, 2])
HERLEV_GRADE = {"normal_superficial": 0, "normal_intermediate": 0, "normal_columnar": 0, "light_dysplastic": 1,
                "moderate_dysplastic": 2, "severe_dysplastic": 2, "carcinoma_in_situ": 2}


def build(cfg: dict, pretrained: bool = True) -> torch.nn.Module:
    return timm.create_model(cfg["model"], pretrained=pretrained, num_classes=len(CATS), drop_rate=cfg["drop_rate"])


def train_categories(run: str, splits: pd.DataFrame, crops: torch.Tensor, cfg: dict, ckpt_dir, out_dir, device: str) -> pd.DataFrame:
    ckpt, out = Path(ckpt_dir) / f"{run}.pt", Path(out_dir) / f"{run}_pred.csv"
    fp = fingerprint({**cfg, "cats": CATS}, ["cric"], splits)
    if ckpt.exists() and out.exists():
        old = torch.load(ckpt, map_location="cpu", weights_only=True)
        if old["fingerprint"] == fp:
            print(f"{run}: уже обучена (эпоха {old['epoch']})")
            return pd.read_csv(out, dtype={"source_image": str})
    cric = splits[splits["dataset"] == "cric"]
    y = torch.full((len(splits),), -1)
    y[torch.from_numpy(cric.index.to_numpy(copy=True))] = torch.tensor([CATS.index(c) for c in cric["label_orig"]])
    tr, va = (cric.index[cric["split"] == s].to_numpy(copy=True) for s in ("train", "val"))

    torch.manual_seed(cfg["seed"])
    model = build(cfg, cfg["pretrained"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    steps = len(tr) // bs
    warm, total = cfg["warmup_epochs"] * steps, cfg["epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order, losses = tr[torch.randperm(len(tr)).numpy()], []
        for k in range(steps):
            idx = torch.from_numpy(order[k * bs:(k + 1) * bs])
            x = prepare_batch(augment(crops[idx].to(device).float() / 255, cfg), model, cfg["img_size"])
            with torch.autocast(device, enabled=device == "cuda"):
                z = model(x)
            loss = F.cross_entropy(z.float(), y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.detach())
        z = predict(model, crops[va], cfg, device)
        val = log_loss(y[va].numpy(), z)
        mark = ""
        if best is None or val < best["val_loss"]:
            best = dict(epoch=epoch, val_loss=val, state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            mark = " *"
        print(f"  {epoch:2d}: train loss {torch.stack(losses).mean():.3f} | val loss {val:.3f}, верно {(z.argmax(1) == y[va].numpy()).mean():.3f}{mark}")
    model.load_state_dict(best["state_dict"])
    ev = splits[((splits["dataset"] == "cric") & (splits["split"] != "train")) | (splits["dataset"] == "herlev")]
    z = predict(model, crops[ev.index.to_numpy(copy=True)], cfg, device)
    pred = ev[["uid", "dataset", "source_image", "label_orig", "label", "split"]].astype({"source_image": str}).reset_index(drop=True)
    pred[CATS] = z
    pred.to_csv(out, index=False)
    torch.save(dict(**best, cfg=cfg, cats=CATS, fingerprint=fp), ckpt)
    return pred


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def log_loss(y: np.ndarray, z: np.ndarray) -> float:
    z = np.asarray(z, dtype=float)
    top = z.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z - top).sum(1)) + top[:, 0] - z[np.arange(len(y)), y]))


def fit_temperature(y: np.ndarray, z: np.ndarray) -> float:
    z = np.asarray(z, dtype=float)
    return float(np.exp(minimize_scalar(lambda t: log_loss(y, z * np.exp(-t)), bounds=(-3, 4), method="bounded").x))


def to_grades(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, GRADE_OF == k].sum(1) for k in range(len(GRADES))], axis=1)


def score(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 10) -> dict[str, np.ndarray]:
    pred, conf = p.argmax(1), p.max(1)
    hit, w = (pred == y).astype(float), w.astype(np.float64)
    in_bin = np.eye(bins)[np.minimum((conf * bins).astype(int), bins - 1)]
    second = np.argsort(-p, axis=1)[:, :2]
    total = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.stack([(w @ (hit * (y == c))) / (w @ (y == c).astype(float)) for c in np.unique(y)], axis=1)
    return dict(верно=(w @ hit) / total, среднее_по_классам=np.nanmean(recall, axis=1),
                верный_в_двух_первых=(w @ (second == y[:, None]).any(1)) / total,
                обещано=(w @ conf) / total, ECE=np.abs((w * (conf - hit)) @ in_bin).sum(1) / total)


def with_interval(y, p, groups, n_boot: int = 2000) -> pd.Series:
    point, boot = score(y, p, np.ones((1, len(y)))), score(y, p, boot_weights(groups, n_boot))
    out = {}
    for k in point:
        v = boot[k] - (boot[k].mean() - point[k][0] if k == "ECE" else 0)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[k] = f"{point[k][0]:.3f} [{max(lo, 0):.3f}; {hi:.3f}]"
    return pd.Series(out)


def promised(y, p, groups, names, edges=(0, 0.5, 0.7, 0.9, 1.0), n_boot: int = 2000) -> pd.DataFrame:
    pred, conf, w = p.argmax(1), p.max(1), boot_weights(groups, n_boot)
    hit, rows = (pred == y).astype(float), []
    for c in range(len(names)):
        parts = [("все", pred == c)] + [(f"{a:.0%}–{b:.0%}", (pred == c) & (conf >= a) & ((conf < b) | (b == 1))) for a, b in zip(edges, edges[1:])]
        for part, m in parts:
            if not m.any():
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = (w[:, m] @ hit[m]) / w[:, m].sum(1)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(ответ=names[c], процент=part, клеток=int(m.sum()), снимков=len(set(np.asarray(groups)[m])),
                             обещано=conf[m].mean(), верно=hit[m].mean(), от=lo, до=hi))
    return pd.DataFrame(rows)
