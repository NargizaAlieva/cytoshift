from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.evaluate import sigmoid

MIN_CASES, MIN_CELLS, MIN_CLASS, MAX_ERROR, MIN_AUC = 10, 200, 30, 0.10, 0.70
MIN_FIELDS = 20


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def describe(crops: list[np.ndarray]) -> list[float] | None:
    if len(crops) < 3:
        return None
    rows = []
    for crop in crops[:150]:
        lab = rgb2lab(crop)
        c, flat = len(lab) // 2, lab.reshape(-1, 3)
        blur = [lab[..., 0]] + [ndi.gaussian_filter(lab[..., 0], k) for k in (1, 3, 8)]
        detail = [np.log(0.01 + (u - v).std()) for u, v in zip(blur, blur[1:])]
        rows.append(np.r_[lab[c - 6:c + 6, c - 6:c + 6].mean(axis=(0, 1)), np.median(flat, axis=0), flat.std(axis=0), detail])
    x = np.array(rows)
    return np.r_[np.median(x, axis=0), np.log(0.01 + x.std(axis=0))].round(4).tolist()


def distance(look, ref: dict) -> float:
    z = (np.asarray(look) - ref["center"]) / ref["spread"]
    return float(np.sqrt(z @ np.asarray(ref["precision"]) @ z))


def fit_look(looks) -> dict:
    def fit(x):
        center, spread = x.mean(axis=0), x.std(axis=0) + 1e-6
        return dict(center=center.tolist(), spread=spread.tolist(), precision=LedoitWolf().fit((x - center) / spread).precision_.tolist())

    x = np.asarray(looks, float)
    fold = np.random.default_rng(0).permutation(len(x)) % 10
    held = [distance(v, ref) for k in range(10) for ref in [fit(x[fold != k])] for v in x[fold == k]]
    return fit(x) | dict(n=len(x), limit=float(np.quantile(held, 0.95)))


def fit_line(p, y) -> tuple[float, float]:
    m = LogisticRegression(max_iter=1000).fit(logit(p)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def percent(p: float, cal: dict) -> int:
    return int(np.clip(np.round(100 * sigmoid(cal["a"] * logit(p) + cal["b"])), 1, 99))


def gap(y: np.ndarray, q: np.ndarray, bins: int = 5) -> float:
    parts = np.array_split(np.argsort(q, kind="stable"), bins)
    return float(sum(len(i) * abs(y[i].mean() - q[i].mean()) for i in parts) / len(y))


def progress(cells: list[dict]) -> dict:
    y = [c["y"] for c in cells]
    have = dict(cases=len({c["case_id"] for c in cells}), cells=len(y), changed=sum(y), normal=len(y) - sum(y))
    ready = have["cases"] >= MIN_CASES and len(y) >= MIN_CELLS and min(have["changed"], have["normal"]) >= MIN_CLASS
    return have | dict(need=dict(cases=MIN_CASES, cells=MIN_CELLS, changed=MIN_CLASS, normal=MIN_CLASS), ready=ready)


def calibrate(cells: list[dict]) -> tuple[dict | None, str]:
    """Каждый случай проверяется калибровкой, которая его не видела."""
    p, y, case = (np.array([c[k] for c in cells]) for k in ("p", "y", "case_id"))
    q, base = np.zeros(len(y)), np.zeros(len(y))
    for k in np.unique(case):
        out = case == k
        if len(np.unique(y[~out])) < 2:
            return None, "Почти все изменённые клетки в одном случае. Нужны разные случаи"
        a, b = fit_line(p[~out], y[~out])
        q[out], base[out] = sigmoid(a * logit(p[out]) + b), y[~out].mean()
    loss = lambda v: -np.mean(np.log(np.where(y == 1, np.clip(v, 1e-6, 1), np.clip(1 - v, 1e-6, 1))))
    (a, b), error = fit_line(p, y), gap(y, q)
    if a <= 0 or roc_auc_score(y, p) < MIN_AUC or loss(q) >= loss(base):
        return None, "На ваших снимках оценка модели плохо отличает изменённые клетки от нормальных. Проценты не включены"
    if error > MAX_ERROR:
        return None, f"Проценты расходятся с отметками в среднем на {100 * error:.0f} п. п., допустимо {100 * MAX_ERROR:.0f}. Проценты не включены"
    return dict(a=a, b=b, error=round(error, 3), cells=len(y), cases=len(np.unique(case))), ""
