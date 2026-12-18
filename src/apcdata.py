from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from .check_data import cric_label
from .prepare import CRIC_CLASSES, CROP_PX, crop_square, load_rgb, resize

SAME = {329728: 29728}


def study(name: str) -> str:
    rest = re.sub(r"\(\d+\)", " ", Path(name).stem[4:])
    if "image" in rest.lower():
        return "Image"
    if "carcinoma" in rest.lower():
        return "345"
    found = re.search(r"\d{3,6}", rest)
    return str(SAME.get(int(found[0]), int(found[0]))) if found else rest.strip()


def index_apc(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    images = {p.name[:4]: p for p in root.rglob("*.jpg") if ".rf." not in p.name}
    tables = {p.stem: p for p in root.rglob("*.csv")}
    if not images or not tables:
        raise FileNotFoundError(f"APCData: в {root} нет снимков или отметок .csv")
    lost, rows = sorted(set(images) ^ set(tables)), []
    for key in sorted(set(images) & set(tables)):
        t = pd.read_csv(tables[key], sep=None, engine="python", encoding="utf-8-sig")
        col = {k: next(c for c in t.columns if k in c.strip().lower()) for k in ("bethesda", "nucleus_x", "nucleus_y")}
        with Image.open(images[key]) as im:
            w, h = im.size
        for i, (c, x, y) in enumerate(zip(*(t[col[k]] for k in col))):
            cls = cric_label(str(c).strip())
            if cls not in CRIC_CLASSES:
                raise ValueError(f"APCData: неизвестная категория «{c}» в {tables[key].name}")
            rows.append(dict(dataset="apc", uid=f"apc__{key}_{i}", image=key, source_image=study(images[key].name), path=str(images[key]),
                             label_orig=cls, label=CRIC_CLASSES[cls][1], subgroup=CRIC_CLASSES[cls][2], nuc_x=float(x), nuc_y=float(y),
                             inside=0 <= x < w and 0 <= y < h))
    if lost:
        print("без пары снимок-отметки:", lost)
    t = pd.DataFrame(rows)
    if not t.inside.all():
        print("точек вне снимка, убраны:", int((~t.inside).sum()))
    return t[t.inside].drop(columns="inside").reset_index(drop=True)


def cut(table: pd.DataFrame, diameter: float, target: float, progress=None) -> np.ndarray:
    out, s = np.empty((len(table), 3, CROP_PX, CROP_PX), np.uint8), target / diameter
    groups = table.groupby("path", sort=False)
    for path, g in progress(groups, total=groups.ngroups) if progress else groups:
        rgb = resize(load_rgb(path), s)
        for i, x, y in zip(g.index, g.nuc_x, g.nuc_y):
            out[i] = crop_square(rgb, x * s, y * s, CROP_PX)[0].transpose(2, 0, 1)
    return out


def auc_inside(g: pd.DataFrame, col: str = "logit") -> tuple[float, int]:
    parts = [(roc_auc_score(x.label, x[col]), x.label.sum() * (1 - x.label).sum()) for _, x in g.groupby("image") if 0 < x.label.sum() < len(x)]
    a, w = zip(*parts)
    return float(np.average(a, weights=w)), len(parts)
