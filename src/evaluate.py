from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

METRICS = ("auc", "sens", "spec")


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def binary_metrics(y, logit, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y).astype(int), sigmoid(logit)
    pred = p >= threshold
    pos, neg = y == 1, y == 0
    return dict(
        n=len(y),
        loss=float(log_loss(y, p, labels=[0, 1])),
        auc=float(roc_auc_score(y, p)) if pos.any() and neg.any() else np.nan,
        sens=float(pred[pos].mean()) if pos.any() else np.nan,
        spec=float((~pred[neg]).mean()) if neg.any() else np.nan,
    )


def boot_weights(groups, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    codes, names = pd.factorize(np.asarray(groups), sort=True)
    k = len(names)
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=n_boot)
    return draws[:, codes].astype(np.float32)


def boot_metrics(y, logit, w: np.ndarray, threshold: float = 0.5) -> dict[str, np.ndarray]:
    y, z = np.asarray(y).astype(int), np.asarray(logit, dtype=float)
    order = np.argsort(z, kind="stable")
    y, z, w = y[order], z[order], w[:, order].astype(np.float64)
    wp, wn = w * (y == 1), w * (y == 0)
    n_pos, n_neg = wp.sum(1), wn.sum(1)
    starts = np.flatnonzero(np.r_[True, np.diff(z) > 0])
    up, un = np.add.reduceat(wp, starts, axis=1), np.add.reduceat(wn, starts, axis=1)
    pred = sigmoid(z) >= threshold
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(
            auc=(up * (np.cumsum(un, axis=1) - un / 2)).sum(1) / (n_pos * n_neg),
            sens=wp[:, pred].sum(1) / n_pos,
            spec=wn[:, ~pred].sum(1) / n_neg,
        )


def interval(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def _boot(g: pd.DataFrame, n_boot: int) -> dict[str, np.ndarray]:
    seed = zlib.crc32(str(g["dataset"].iloc[0]).encode())
    return boot_metrics(g["label"], g["logit"], boot_weights(g["source_image"], n_boot, seed))


def evaluate_set(g: pd.DataFrame, n_boot: int = 2000) -> dict:
    point, boot = binary_metrics(g["label"], g["logit"]), _boot(g, n_boot)
    row = dict(n=len(g), images=g["source_image"].nunique(), pos=int(g["label"].sum()))
    for m in METRICS:
        lo, hi = interval(boot[m]) if np.isfinite(point[m]) else (np.nan, np.nan)
        row |= {m: point[m], f"{m}_lo": lo, f"{m}_hi": hi}
    return row


def _difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int) -> dict:
    pa, pb = (binary_metrics(g["label"], g["logit"]) for g in (a, b))
    ba, bb = _boot(a, n_boot), _boot(b, n_boot)
    row = {}
    for m in METRICS:
        lo, hi = interval(ba[m] - bb[m])
        row |= {m: pa[m] - pb[m], f"{m}_lo": lo, f"{m}_hi": hi}
    return row


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000) -> dict:
    a, b = a.sort_values("uid"), b.sort_values("uid")
    assert a["uid"].tolist() == b["uid"].tolist(), "модели проверены на разных клетках"
    return _difference(a, b, n_boot)


def mean_difference(pairs: list[tuple[pd.DataFrame, pd.DataFrame]], n_boot: int = 2000) -> dict:
    point = [(binary_metrics(a["label"], a["logit"]), binary_metrics(b["label"], b["logit"])) for a, b in pairs]
    boot = [(_boot(a, n_boot), _boot(b, n_boot)) for a, b in pairs]
    row = {}
    for m in METRICS:
        lo, hi = interval(np.mean([a[m] - b[m] for a, b in boot], axis=0))
        row |= {m: float(np.mean([a[m] - b[m] for a, b in point])), f"{m}_lo": lo, f"{m}_hi": hi}
    return row


def unpaired_difference(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000) -> dict:
    assert a["dataset"].iloc[0] != b["dataset"].iloc[0], "нужны разные наборы"
    return _difference(a, b, n_boot)


def with_ci(table: pd.DataFrame, signed: bool = False) -> pd.DataFrame:
    f = "{:+.3f}" if signed else "{:.3f}"
    out = table.drop(columns=[c for m in METRICS for c in (m, f"{m}_lo", f"{m}_hi") if c in table])
    for m in METRICS:
        if m in table:
            out[m] = ["—" if pd.isna(v) else f"{f} [{f}; {f}]".format(v, lo, hi)
                      for v, lo, hi in zip(table[m], table[f"{m}_lo"], table[f"{m}_hi"])]
    return out
