from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_SETS = ("sipakmed", "cric")
TEST_ONLY = ("herlev",)
SPLITS = ("train", "val", "test")


def _group_counts(d: pd.DataFrame):
    """Матрица «снимок × исходный класс» (сколько клеток каждого класса на снимке)."""
    g_codes, groups = pd.factorize(d["source_image"].astype(str), sort=True)
    c_codes, classes = pd.factorize(d["label_orig"], sort=True)
    G = np.zeros((len(groups), len(classes)))
    np.add.at(G, (g_codes, c_codes), 1)
    return G, g_codes


def _score(P: np.ndarray, totals: np.ndarray, target: np.ndarray) -> float:
    """Неравномерность: для каждого класса — насколько его доли по частям отличаются от целевых
    (64 / 16 / 20 %), плюс то же для размеров частей. 0 — идеально."""
    share = P / totals                      # части × классы: доля клеток класса в части
    size = P.sum(1) / totals.sum()
    return float(np.abs(share - target[:, None]).mean() + np.abs(size - target).sum())


def balanced_group_split(d: pd.DataFrame, fracs=(0.64, 0.16, 0.20), seed: int = 0,
                         n_starts: int = 5, max_passes: int = 10):
    """Распределяет снимки (группы) по частям так, чтобы доля каждого класса в каждой части
    была как можно ближе к fracs. Случайный старт + жадная доводка: снимок переносится в другую
    часть или меняется местами с другим снимком,
    если это уменьшает неравномерность; из n_starts стартов берётся лучший.
    Не зависит от версии scikit-learn: результат одинаков при одинаковом seed."""
    G, g_codes = _group_counts(d)
    target = np.asarray(fracs, float)
    totals = G.sum(0)
    rng = np.random.default_rng(seed)
    best_a, best_s = None, np.inf
    for _ in range(n_starts):
        a = rng.choice(len(target), size=len(G), p=target)
        P = np.zeros((len(target), G.shape[1]))
        np.add.at(P, a, G)
        s = _score(P, totals, target)
        for _ in range(max_passes):
            improved = False
            for g in rng.permutation(len(G)):
                cur = a[g]
                P[cur] -= G[g]
                cand = []
                for k in range(len(target)):
                    P[k] += G[g]
                    cand.append(_score(P, totals, target))
                    P[k] -= G[g]
                k = int(np.argmin(cand))
                P[k] += G[g]
                if cand[k] < s - 1e-12:
                    a[g], s, improved = k, cand[k], True
                else:
                    P[k] -= G[g]
                    P[cur] += G[g]
            # обмен двух снимков между частями (размеры частей почти не меняются)
            for g in rng.permutation(len(G)):
                for h in rng.choice(len(G), size=min(40, len(G)), replace=False):
                    ka, kb = a[g], a[h]
                    if ka == kb:
                        continue
                    diff = G[h] - G[g]
                    P[ka] += diff
                    P[kb] -= diff
                    s2 = _score(P, totals, target)
                    if s2 < s - 1e-12:
                        a[g], a[h], s, improved = kb, ka, s2, True
                        break
                    P[ka] -= diff
                    P[kb] += diff
            if not improved:
                break
        if s < best_s:
            best_a, best_s = a.copy(), s
    split = pd.Series(np.asarray(SPLITS)[best_a[g_codes]], index=d.index)
    return split, best_s


def make_splits(cells: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.16,
                seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Добавляет столбец split (train / val / test). Группы — исходные снимки: клетки одного
    снимка всегда в одной части. Доли каждого исходного класса по частям выравниваются
    (balanced_group_split). Herlev — только test."""
    fracs = (1 - test_frac - val_frac, val_frac, test_frac)
    out = cells.copy()
    out["split"] = ""
    for ds in TRAIN_SETS:
        d = out[out["dataset"] == ds]
        if d.empty:
            continue
        split, score = balanced_group_split(d, fracs, seed)
        out.loc[d.index, "split"] = split
        if verbose:
            share = pd.crosstab(d["label_orig"], split, normalize="index").reindex(columns=SPLITS)
            dev = (share - np.asarray(fracs)).abs().to_numpy().max()
            print(f"{ds}: неравномерность {score:.3f}, наибольшее отклонение доли класса "
                  f"от {'/'.join(f'{f:.0%}' for f in fracs)} — {dev:.1%}")
    out.loc[out["dataset"].isin(TEST_ONLY), "split"] = "test"
    out = out[out["split"] != ""]
    check_no_leak(out)
    return out


def check_no_leak(splits: pd.DataFrame) -> None:
    n = splits.groupby(["dataset", "source_image"])["split"].nunique()
    bad = n[n > 1]
    assert bad.empty, f"снимки в нескольких частях: {list(bad.index[:5])}"
    assert splits["uid"].is_unique, "uid повторяются"


def summary(splits: pd.DataFrame) -> pd.DataFrame:
    g = splits.groupby(["dataset", "split"])
    t = pd.DataFrame({
        "клеток": g.size(),
        "снимков": g["source_image"].nunique(),
        "доля_изменений": g["label"].mean().round(3),
    })
    order = {s: i for i, s in enumerate(SPLITS)}
    return t.reindex(sorted(t.index, key=lambda k: (k[0], order.get(k[1], 9))))


def class_table(splits: pd.DataFrame) -> pd.DataFrame:
    t = splits.pivot_table(index=["dataset", "label_orig"], columns="split", values="uid",
                           aggfunc="count", fill_value=0)
    return t[[s for s in SPLITS if s in t.columns]]
