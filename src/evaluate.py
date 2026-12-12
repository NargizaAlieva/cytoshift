from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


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
