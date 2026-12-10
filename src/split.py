from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TRAIN_SETS = ("sipakmed", "cric")
TEST_ONLY = ("herlev",)
SPLITS = ("train", "val", "test")


def _one_fold(df: pd.DataFrame, n_splits: int, seed: int):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sgkf.split(df, df["label_orig"], groups=df["source_image"]))


def make_splits(cells: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.15,
                seed: int = 0) -> pd.DataFrame:
    out = cells.copy()
    out["split"] = ""
    for ds in TRAIN_SETS:
        d = out[out["dataset"] == ds]
        if d.empty:
            continue
        rest_i, test_i = _one_fold(d, max(2, round(1 / test_frac)), seed)
        rest = d.iloc[rest_i]
        tr_i, val_i = _one_fold(rest, max(2, round((1 - test_frac) / val_frac)), seed)
        out.loc[d.index[test_i], "split"] = "test"
        out.loc[rest.index[val_i], "split"] = "val"
        out.loc[rest.index[tr_i], "split"] = "train"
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
