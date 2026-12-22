from __future__ import annotations

import numpy as np

from .evaluate import sigmoid


def threshold_for_sens(y, logit, target: float = 0.9) -> float:
    y, z = np.asarray(y).astype(int), np.asarray(logit, dtype=float)
    pos = np.sort(z[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def at_threshold(y, logit, w: np.ndarray, t: float) -> dict[str, np.ndarray]:
    y, pred = np.asarray(y).astype(int), np.asarray(logit, dtype=float) >= t
    w = w.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(sens=w[:, (y == 1) & pred].sum(1) / w[:, y == 1].sum(1),
                    spec=w[:, (y == 0) & ~pred].sum(1) / w[:, y == 0].sum(1))


def spec_at_sens(y, logit, w: np.ndarray, target: float = 0.9) -> np.ndarray:
    y, z = np.asarray(y).astype(int), np.asarray(logit, dtype=float)
    order = np.argsort(-z, kind="stable")
    y, w = y[order], w[:, order].astype(np.float64)
    tp = np.cumsum(w * (y == 1), axis=1)
    fp = np.cumsum(w * (y == 0), axis=1)
    pos, neg = tp[:, -1:], fp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = tp / pos >= target - 1e-12
        first = ok.argmax(1)
        return 1 - fp[np.arange(len(w)), first] / neg[:, 0]


def brier(y, logit, w: np.ndarray) -> np.ndarray:
    y, p = np.asarray(y).astype(float), sigmoid(logit)
    w = w.astype(np.float64)
    return (w * (p - y) ** 2).sum(1) / w.sum(1)


def calibration_line(y, logit, w: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    y, z = np.asarray(y).astype(float), np.asarray(logit, dtype=float)
    w = w.astype(np.float64)

    def loglik(a, b):
        s = a[:, None] + b[:, None] * z
        return (w * (y * s - np.logaddexp(0, s))).sum(1)

    a, b = np.zeros(len(w)), np.ones(len(w))
    ll = loglik(a, b)
    for _ in range(iters):
        p = sigmoid(a[:, None] + b[:, None] * z)
        r, v = w * (y - p), w * p * (1 - p) + 1e-12
        ga, gb = r.sum(1), (r * z).sum(1)
        haa, hab, hbb = v.sum(1), (v * z).sum(1), (v * z * z).sum(1)
        det = haa * hbb - hab ** 2
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        step = np.ones(len(w))
        for _ in range(30):
            na, nb = a + step * da, b + step * db
            new = loglik(na, nb)
            bad = ~(new >= ll - 1e-9)
            if not bad.any(): break
            step[bad] /= 2
        ok = new >= ll - 1e-9
        a, b, ll = np.where(ok, na, a), np.where(ok, nb, b), np.where(ok, new, ll)
    return a, b


def net_benefit(y, logit, w: np.ndarray, pt: float) -> dict[str, np.ndarray]:
    y, pred = np.asarray(y).astype(int), sigmoid(logit) >= pt
    w = w.astype(np.float64)
    n, odds = w.sum(1), pt / (1 - pt)
    tp, fp = w[:, (y == 1) & pred].sum(1) / n, w[:, (y == 0) & pred].sum(1) / n
    prev = w[:, y == 1].sum(1) / n
    return dict(model=tp - fp * odds, all=prev - (1 - prev) * odds)
