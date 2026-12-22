from __future__ import annotations

import numpy as np
import torch

from .train import prepare_batch


@torch.no_grad()
def features(model, crops: torch.Tensor, cfg: dict, device: str, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats, logits = [], []
    for i in range(0, len(crops), batch_size):
        x = prepare_batch(crops[i:i + batch_size].to(device).float() / 255, model, cfg["img_size"])
        with torch.autocast(device, enabled=device == "cuda"):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            z = model.get_classifier()(f)
        feats.append(f.float().cpu().numpy())
        logits.append(z.float().squeeze(1).cpu().numpy())
    return np.concatenate(feats), np.concatenate(logits)


def _unit(f: np.ndarray) -> np.ndarray:
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)


def knn_score(train: np.ndarray, f: np.ndarray, k: int = 10, batch: int = 2048) -> np.ndarray:
    train, f, out = _unit(train), _unit(f), []
    for i in range(0, len(f), batch):
        sim = f[i:i + batch] @ train.T
        out.append(1 - np.partition(sim, -k, axis=1)[:, -k])
    return np.concatenate(out)


def mahalanobis_fit(train: np.ndarray, y) -> dict:
    y = np.asarray(y).astype(int)
    means = np.stack([train[y == c].mean(0) for c in (0, 1)])
    centered = train - means[y]
    cov = centered.T @ centered / len(train)
    cov += np.eye(len(cov)) * 1e-3 * np.trace(cov) / len(cov)
    return dict(means=means, prec=np.linalg.inv(cov))


def mahalanobis_score(fit: dict, f: np.ndarray) -> np.ndarray:
    d = [np.einsum("ij,jk,ik->i", f - m, fit["prec"], f - m) for m in fit["means"]]
    return np.minimum(*d)


def auroc(score, positive, w: np.ndarray) -> np.ndarray:
    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    order = np.argsort(score, kind="stable")
    s, pos, w = score[order], positive[order], w[:, order].astype(np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    p = np.add.reduceat(w * pos, starts, axis=1)
    n = np.add.reduceat(w * ~pos, starts, axis=1)
    below = np.cumsum(n, axis=1) - n
    return (p * (below + 0.5 * n)).sum(1) / (p.sum(1) * n.sum(1))
