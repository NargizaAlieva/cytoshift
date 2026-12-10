from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage import color
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLOR_COLUMNS = [f"{part}_{stat}_{ch}" for part in ("all", "center")
                 for stat in ("mean", "std") for ch in "Lab"]


def color_features(cells: pd.DataFrame, crop_root: str | Path, center: int = 48,
                   progress=None) -> pd.DataFrame:
    crop_root = Path(crop_root)
    rows = []
    it = progress(cells.itertuples(), total=len(cells)) if progress else cells.itertuples()
    for row in it:
        with Image.open(crop_root / row.crop_path) as im:
            lab = color.rgb2lab(np.asarray(im.convert("RGB")))
        h, w = lab.shape[:2]
        y0, x0 = (h - center) // 2, (w - center) // 2
        feats = []
        for part in (lab, lab[y0:y0 + center, x0:x0 + center]):
            px = part.reshape(-1, 3)
            feats += list(px.mean(0)) + list(px.std(0))
        rows.append(feats)
    return pd.DataFrame(rows, columns=COLOR_COLUMNS, index=cells.index)


def embed(cells: pd.DataFrame, crop_root: str | Path, model_name: str = "efficientnet_b0",
          batch_size: int = 256, device: str | None = None, progress=None) -> np.ndarray:
    import timm
    import torch
    from torch.utils.data import DataLoader, Dataset

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=True, num_classes=0).eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    paths = [Path(crop_root) / p for p in cells["crop_path"]]

    class Crops(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as im:
                return tf(im.convert("RGB"))

    loader = DataLoader(Crops(), batch_size=batch_size, num_workers=2)
    out = []
    with torch.no_grad():
        for x in (progress(loader) if progress else loader):
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def guess_dataset(X, cells: pd.DataFrame, mask=None, n_splits: int = 5, seed: int = 0,
                  name: str = "") -> tuple[dict, pd.DataFrame]:
    X = np.asarray(X)
    if mask is not None:
        mask = np.asarray(mask)
        X, cells = X[mask], cells[mask]
    y = cells["dataset"].to_numpy()
    groups = (cells["dataset"] + "/" + cells["source_image"].astype(str)).to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    pred = cross_val_predict(clf, X, y, cv=cv, groups=groups)
    labels = sorted(set(y))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels, normalize="true"),
                      index=labels, columns=labels).round(3)
    res = dict(признаки=name, клеток=len(y), наборов=len(labels),
               balanced_accuracy=round(balanced_accuracy_score(y, pred), 3),
               случайное_угадывание=round(1 / len(labels), 3))
    return res, cm
