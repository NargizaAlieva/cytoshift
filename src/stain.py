from __future__ import annotations

import numpy as np
import torch

IO = 240.0


def _pixels(crops: torch.Tensor) -> np.ndarray:
    return crops.permute(0, 2, 3, 1).reshape(-1, 3).numpy().astype(np.float64)


def macenko_fit(crops: torch.Tensor, n: int = 2000, seed: int = 0, alpha: float = 1.0, beta: float = 0.15,
                max_pixels: int = 300_000) -> dict:
    """Два вектора окраски по Macenko et al. (2009) для всего набора и 99-й процентиль их концентраций."""
    rng = np.random.default_rng(seed)
    p = _pixels(crops[rng.permutation(len(crops))[:n]])
    p = p[p.sum(1) > 15]
    p = p[rng.permutation(len(p))[:max_pixels]]
    od = -np.log((p + 1) / IO)
    od = od[(od > beta).all(1)]
    _, vec = np.linalg.eigh(np.cov(od.T))
    plane = vec[:, [1, 2]]
    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    stains = [plane @ np.array([np.cos(a), np.sin(a)]) for a in (lo, hi)]
    stains = [v if v.sum() > 0 else -v for v in stains]
    stains.sort(key=lambda v: -v[0])
    he = np.stack([v / np.linalg.norm(v) for v in stains], axis=1)
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    return dict(he=he, max_c=np.percentile(conc, 99, axis=1))


def macenko_apply(crops: torch.Tensor, src: dict, dst: dict, batch: int = 512) -> torch.Tensor:
    """Перевод окраски клеток из набора src в окраску набора dst. Чёрная рамка остаётся как была."""
    inv, scale, out = np.linalg.pinv(src["he"]), dst["max_c"] / src["max_c"], []
    for i in range(0, len(crops), batch):
        x = crops[i:i + batch]
        p = _pixels(x)
        c = (-np.log((p + 1) / IO)) @ inv.T * scale
        q = np.clip(IO * np.exp(-(c @ dst["he"].T)), 0, 255)
        q[p.sum(1) <= 15] = p[p.sum(1) <= 15]
        out.append(torch.from_numpy(q.round().astype(np.uint8)).reshape(x.shape[0], x.shape[2], x.shape[3], 3).permute(0, 3, 1, 2))
    return torch.cat(out)
