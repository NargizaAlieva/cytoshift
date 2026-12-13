from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import log_loss, roc_auc_score

METRICS = ("auc", "sens", "spec")
CALIB = ("ece", "brier", "nll", "shift")
REFERRAL = ("err0", "err", "raurc", "miss0", "miss", "alarm0", "alarm")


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


# калибровка: вероятность изменений после преобразования логита

def log_loss_logit(y, z) -> np.ndarray:
    return np.logaddexp(0, z) - np.asarray(y) * z


def fit_temperature(y, logit) -> float:
    y, z = np.asarray(y, dtype=float), np.asarray(logit, dtype=float)
    fit = minimize_scalar(lambda t: log_loss_logit(y, z * np.exp(-t)).mean(), bounds=(-3, 4), method="bounded")
    return float(np.exp(fit.x))


def fit_platt(y, logit) -> tuple[float, float]:
    y, z = np.asarray(y, dtype=float), np.asarray(logit, dtype=float)
    mu, sd = z.mean(), z.std() + 1e-9
    u = (z - mu) / sd
    fit = minimize(lambda p: log_loss_logit(y, p[0] * u + p[1]).mean() + 1e-4 * p[0] ** 2, [1.0, 0.0], method="BFGS")
    return float(fit.x[0] / sd), float(fit.x[1] - fit.x[0] * mu / sd)


def local_platt(y, logit, groups, folds: int = 5, seed: int = 0) -> np.ndarray:
    y, z = np.asarray(y), np.asarray(logit, dtype=float)
    codes, names = pd.factorize(np.asarray(groups), sort=True)
    fold = (np.random.default_rng(seed).permutation(len(names)) % folds)[codes]
    out = np.empty(len(z))
    for k in range(folds):
        a, b = fit_platt(y[fold != k], z[fold != k])
        out[fold == k] = a * z[fold == k] + b
    return out


def calib_metrics(y, logit, w: np.ndarray, prevalence: float | None = None, bins: int = 15) -> dict[str, np.ndarray]:
    y, z = np.asarray(y, dtype=float), np.asarray(logit, dtype=float)
    p, w = sigmoid(z), w.astype(np.float64)
    if prevalence is not None:
        pos, neg = w @ y, w @ (1 - y)
        w = w * np.where(y == 1, prevalence / pos[:, None], (1 - prevalence) / neg[:, None])
    total = w.sum(1)
    in_bin = np.eye(bins)[np.minimum((p * bins).astype(int), bins - 1)]
    return dict(
        ece=np.abs((w * (p - y)) @ in_bin).sum(1) / total,
        brier=(w @ (p - y) ** 2) / total,
        nll=(w @ log_loss_logit(y, z)) / total,
        shift=(w @ (p - y)) / total,
    )


def _calib(g: pd.DataFrame, col: str, n_boot: int, prevalence: float | None):
    seed = zlib.crc32(str(g["dataset"].iloc[0]).encode())
    point = calib_metrics(g["label"], g[col], np.ones((1, len(g))), prevalence)
    boot = calib_metrics(g["label"], g[col], boot_weights(g["source_image"], n_boot, seed), prevalence)
    return point, boot


def centered_interval(values: np.ndarray, point: float) -> tuple[float, float]:
    return interval(values - np.mean(values) + point)


def calib_mean(items: list[tuple[pd.DataFrame, str]], n_boot: int = 2000, prevalence: float | None = None) -> dict:
    parts = [_calib(g, col, n_boot, prevalence) for g, col in items]
    row = {}
    for m in CALIB:
        point = float(np.mean([a[m][0] for a, _ in parts]))
        lo, hi = centered_interval(np.mean([b[m] for _, b in parts], axis=0), point)
        row |= {m: point, f"{m}_lo": max(lo, 0.0) if m == "ece" else lo, f"{m}_hi": hi}
    return row


def calib_difference(a: list[tuple[pd.DataFrame, str]], b: list[tuple[pd.DataFrame, str]], n_boot: int = 2000,
                     prevalence: float | None = None) -> dict:
    pa, pb = ([_calib(g, col, n_boot, prevalence) for g, col in x] for x in (a, b))
    row = {}
    for m in CALIB:
        point = float(np.mean([v[m][0] for v, _ in pa]) - np.mean([v[m][0] for v, _ in pb]))
        lo, hi = centered_interval(np.mean([v[m] for _, v in pa], axis=0) - np.mean([v[m] for _, v in pb], axis=0), point)
        row |= {m: point, f"{m}_lo": lo, f"{m}_hi": hi}
    return row


def predictive_values(sens, spec, prevalence: float):
    tp, fp = sens * prevalence, (1 - spec) * (1 - prevalence)
    tn, fn = spec * (1 - prevalence), (1 - sens) * prevalence
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fp), tn / (tn + fn)


# направление цитологу: первыми уходят клетки с вероятностью, ближайшей к 0.5

def ensemble_logit(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    pos = np.logaddexp.reduce(-np.logaddexp(0, -z), axis=0)
    neg = np.logaddexp.reduce(-np.logaddexp(0, z), axis=0)
    return pos - neg


def confidence(logit, split: bool = False) -> np.ndarray:
    z = np.asarray(logit, dtype=float)
    conf = np.abs(z)
    if not split:
        return conf
    s = pd.Series(conf)
    return s.groupby(z >= 0).rank(method="first", pct=True).to_numpy()


def referral_metrics(y, logit, w: np.ndarray, rate: float = 0.2, split: bool = False) -> dict[str, np.ndarray]:
    y, z = np.asarray(y).astype(int), np.asarray(logit, dtype=float)
    order = np.argsort(-confidence(z, split), kind="stable")
    y, pred, w = y[order], (z[order] >= 0).astype(int), w[:, order].astype(np.float64)
    total, kept = w.sum(1), np.cumsum(w, axis=1)
    last = (kept >= (1 - rate) * total[:, None] - 1e-9).argmax(1)
    rows = np.arange(len(w))
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = np.cumsum(w * (pred != y), axis=1) / kept
        err0 = risk[:, -1]
        fn, fp = np.cumsum(w * ((y == 1) & (pred == 0)), axis=1), np.cumsum(w * ((y == 0) & (pred == 1)), axis=1)
        pos, neg = w @ (y == 1), w @ (y == 0)
        return dict(
            err0=err0,
            err=risk[rows, last],
            raurc=(w * np.nan_to_num(risk)).sum(1) / total / err0,
            miss0=fn[:, -1] / pos,
            miss=fn[rows, last] / pos,
            alarm0=fp[:, -1] / neg,
            alarm=fp[rows, last] / neg,
        )


def referral_mean(a: list[tuple], b: list[tuple] | None = None, n_boot: int = 2000, rate: float = 0.2) -> dict:
    def collect(items):
        out = []
        for g, col, split in items:
            seed = zlib.crc32(str(g["dataset"].iloc[0]).encode())
            out.append([referral_metrics(g["label"], g[col], w, rate, split)
                        for w in (np.ones((1, len(g))), boot_weights(g["source_image"], n_boot, seed))])
        return [{m: np.mean([o[k][m] for o in out], axis=0) for m in REFERRAL} for k in (0, 1)]

    point, boot = collect(a)
    if b is not None:
        other_point, other_boot = collect(b)
        point, boot = ({m: x[m] - o[m] for m in REFERRAL} for x, o in ((point, other_point), (boot, other_boot)))
    row = {}
    for m in REFERRAL:
        lo, hi = interval(boot[m])
        row |= {m: float(point[m][0]), f"{m}_lo": lo, f"{m}_hi": hi}
    return row


def referral_curve(y, logit, rates, split: bool = False) -> np.ndarray:
    w = np.ones((1, len(np.asarray(y))))
    return np.array([referral_metrics(y, logit, w, r, split)["err"][0] for r in rates])


def local_calibration_size(g: pd.DataFrame, col: str, sizes, repeats: int = 100, seed: int = 0) -> pd.DataFrame:
    y, z = g["label"].to_numpy(), g[col].to_numpy(dtype=float)
    codes, names = pd.factorize(g["source_image"], sort=True)
    rng, rows = np.random.default_rng(seed), []
    for r in range(repeats):
        half = (rng.permutation(len(names)) < len(names) // 2)[codes]
        pool, held = rng.permutation(np.flatnonzero(half)), np.flatnonzero(~half)
        w = np.ones((1, len(held)))
        for n in sizes:
            zz = z[held]
            if n > 0:
                pick = pool[:n]
                if len(pick) < n or len(set(y[pick])) < 2:
                    continue
                a, b = fit_platt(y[pick], z[pick])
                zz = a * zz + b
            rows.append(dict(repeat=r, n=n, ece=calib_metrics(y[held], zz, w)["ece"][0],
                             err=float(((zz >= 0) != (y[held] == 1)).mean())))
    return pd.DataFrame(rows)


def with_ci(table: pd.DataFrame, signed: bool = False, metrics: tuple = METRICS) -> pd.DataFrame:
    f = "{:+.3f}" if signed else "{:.3f}"
    out = table.drop(columns=[c for m in metrics for c in (m, f"{m}_lo", f"{m}_hi") if c in table])
    for m in metrics:
        if m in table:
            out[m] = ["—" if pd.isna(v) else f"{f} [{f}; {f}]".format(v, lo, hi)
                      for v, lo, hi in zip(table[m], table[f"{m}_lo"], table[f"{m}_hi"])]
    return out
