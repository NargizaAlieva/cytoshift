from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

STRATEGIES = {"unsure": "самые неуверенные", "diverse": "разнообразные", "mixed": "неуверенные из разных групп"}


def select(strategy: str, logit, feats: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Номера n клеток пула для разметки. Метки при выборе не используются."""
    unsure = np.abs(np.asarray(logit, dtype=float))
    if strategy == "unsure":
        return np.argsort(unsure, kind="stable")[:n]
    f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    km = KMeans(n_clusters=n, n_init=3, random_state=seed).fit(f)
    out = []
    for c in range(n):
        idx = np.flatnonzero(km.labels_ == c)
        if strategy == "diverse":
            out.append(idx[np.argmin(((f[idx] - km.cluster_centers_[c]) ** 2).sum(1))])
        else:
            out.append(idx[np.argmin(unsure[idx])])
    return np.asarray(out)
