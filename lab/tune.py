from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from src.evaluate import ensemble_logit, sigmoid
from src.improve import finetune
from src.train import load_checkpoint, predict

LR, STEPS = 3e-4, 200
NEED = dict(cases=15, cells=200, changed=50, normal=50)
MIN_TEST, MIN_GAIN = 10, 0.01


class Cancelled(Exception):
    pass


def progress(cells: list[dict]) -> dict:
    changed = sum(c["y"] for c in cells)
    have = dict(cases=len({c["case_id"] for c in cells}), cells=len(cells), changed=changed, normal=len(cells) - changed)
    return have | dict(need=NEED, ready=all(have[k] >= NEED[k] for k in NEED))


def split_cases(cells: list[dict], old: dict | None) -> dict:
    parts = {k: list((old or {}).get(k, [])) for k in ("train", "test")}
    share = {i: np.mean([c["y"] for c in cells if c["case_id"] == i]) for i in {c["case_id"] for c in cells}}
    fresh = sorted((i for i in share if i not in parts["train"] + parts["test"]), key=lambda i: (share[i], i))
    for k, i in enumerate(fresh):
        parts["test" if k % 5 in (1, 3) else "train"].append(i)
    return parts


def compare(y, before, after, case, n_boot: int = 2000) -> dict:
    y, before, after, case = map(np.asarray, (y, before, after, case))
    groups = [np.flatnonzero(case == c) for c in np.unique(case)]
    rng, diff = np.random.default_rng(0), []
    for _ in range(n_boot):
        i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        if 0 < y[i].sum() < len(i):
            diff.append(roc_auc_score(y[i], after[i]) - roc_auc_score(y[i], before[i]))
    low, high = np.quantile(diff, [0.025, 0.975])
    return dict(before=float(roc_auc_score(y, before)), after=float(roc_auc_score(y, after)), low=float(low), high=float(high))


def temperature(y, z) -> float:
    y, z = np.asarray(y, float), np.asarray(z, float)
    loss = lambda t: float(np.mean(np.logaddexp(0, z / np.exp(t)) - y * z / np.exp(t)))
    return float(np.exp(minimize_scalar(loss, bounds=(-1.5, 3), method="bounded").x))


def run(files: list[Path], crops: np.ndarray, y: np.ndarray, test: np.ndarray, device: str, out: Path, tick) -> dict:
    x, logits, temps = torch.from_numpy(crops).permute(0, 3, 1, 2), [], []
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for k, f in enumerate(files):
        model, ck = load_checkpoint(f, device)
        finetune(model, x[~test], y[~test], ck["cfg"], device, LR, STEPS, seed=k, on_step=tick)
        z = predict(model, x[test], ck["cfg"], device, batch_size=32)
        if not np.isfinite(z).all():
            raise ValueError("Обучение разошлось, модель не сохранена")
        temps.append(temperature(y[test], z))
        logits.append(z / temps[-1])
        torch.save(dict(cfg=ck["cfg"], state_dict={n: v.cpu() for n, v in model.state_dict().items()}), out / f"s{k}.pt")
    return dict(files=[f"s{k}.pt" for k in range(len(files))], temperature=temps, p=sigmoid(ensemble_logit(logits)))


def save(out: Path, models: Path, base: str, info: dict) -> str:
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode())
    for f in info["files"]:
        digest.update((out / f).read_bytes())
    version = f"{base}-lab-{digest.hexdigest()[:8]}"
    (out / "info.json").write_text(json.dumps(info | dict(version=version), ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(models / version, ignore_errors=True)
    out.rename(models / version)
    return version
