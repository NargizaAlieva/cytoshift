from __future__ import annotations

import re
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation

from .evaluate import ensemble_logit, sigmoid
from .prepare import CROP_PX, TARGET_NUC_PX, crop_square, estimate_nucleus_diameter, load_rgb, resize

CLASSES = {"NL": ("NILM", 0, ""), "LSIL": ("LSIL", 1, ""), "HSIL": ("HSIL", 1, "HSIL+"), "SCC": ("SCC", 1, "HSIL+")}
EST_WIN = 100
EST_BIAS = 1.024
NO_CELLS = -10.0
LIQUID_LEVELS = (1.5, 1.2, 0.9, 0.6, 0.4)


def index_lbc(root: str | Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(root).rglob("*.jpg")):
        m = re.match(r"(NL|LSIL|HSIL|SCC)_(\d+)", p.name, re.I)
        if m is None:
            continue
        kind = m[1].upper()
        cls, label, sub = CLASSES[kind]
        rows.append(dict(dataset="lbc", uid=f"lbc__{p.stem}", path=str(p), source_image=f"{kind}_{m[2]}",
                         label_orig=cls, label=label, subgroup=sub))
    return pd.DataFrame(rows)


def index_cric_images(splits: pd.DataFrame, data_root: str | Path) -> pd.DataFrame:
    g = splits[(splits.dataset == "cric") & splits.split.isin(["val", "test"])].groupby("source_image")
    t = g.agg(label=("label", "max"), split=("split", "first"), path=("image_path", "first"), scale=("scale", "first"),
              severe=("subgroup", lambda s: s.eq("ASC-H+").any())).reset_index()
    t["path"] = [str(Path(data_root, p)) for p in t["path"].str.replace("\\", "/")]
    t["label_orig"] = np.where(t.label == 1, "изменения", "NILM")
    t["subgroup"] = np.where(t.severe, "ASC-H+", "")
    t["source_image"] = t["source_image"].astype(str)
    return t.assign(dataset="cric", uid="cric__" + t["source_image"]).drop(columns="severe")


def lbc_scale(table: pd.DataFrame, points: pd.DataFrame) -> tuple[float, float]:
    path = {Path(p).name: p for p in table["path"]}
    d = [estimate_nucleus_diameter(load_rgb(path[r.file]), r.x, r.y, EST_WIN) for r in points.itertuples()]
    diameter = float(np.nanmedian(d)) / EST_BIAS
    return TARGET_NUC_PX / diameter, diameter


def find_nuclei(rgb: np.ndarray, min_d: float = 14, max_d: float = 75, levels=(0.9, 0.6, 0.4), liquid: bool = False) -> np.ndarray:
    """liquid: ядро темнее и в красном, и в зелёном, а бирюзовая цитоплазма только в красном."""
    h, w = rgb.shape[:2]
    x = ndi.gaussian_filter(rgb.astype(float), (1, 1, 0))
    od = -np.log(np.clip(x, 1, None) / np.percentile(x, 90, axis=(0, 1)))
    od = np.minimum(od[..., 0], od[..., 1]) if liquid else od[..., 0] + 0.3 * od[..., 1]
    base = ndi.percentile_filter(od[::4, ::4], 25, size=25)
    grid = np.meshgrid(np.arange(h) / 4, np.arange(w) / 4, indexing="ij")
    rise = od - ndi.map_coordinates(base, grid, order=1, mode="nearest")
    dark = rise[rise > 0.08]
    if len(dark) < 50:
        return np.zeros((0, 3))
    top, found = filters.threshold_otsu(dark), np.zeros((0, 3))
    for k in LIQUID_LEVELS if liquid else levels:
        mask = ndi.binary_fill_holes(ndi.binary_opening(rise > max(0.12, k * top), morphology.disk(3)))
        dist = ndi.gaussian_filter(ndi.distance_transform_edt(mask), 2)
        peaks = feature.peak_local_max(dist, min_distance=6, threshold_abs=3, exclude_border=False)
        seeds = np.zeros(mask.shape, int)
        seeds[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        for r in measure.regionprops(segmentation.watershed(-dist, seeds, mask=mask)):
            d = r.equivalent_diameter_area
            if not min_d <= d <= max_d or r.eccentricity >= 0.92 or r.solidity <= 0.85:
                continue
            cy, cx = r.centroid
            if np.all(np.hypot(found[:, 0] - cx, found[:, 1] - cy) > np.maximum(found[:, 2], d) / 2):
                found = np.vstack([found, (cx, cy, d)])
    return found


def _locate(job) -> pd.DataFrame:
    uid, path, scale, max_n, seed = job
    rgb = resize(load_rgb(path), scale)
    found = find_nuclei(rgb)
    n = len(found)
    if n > max_n:
        found = found[np.sort(np.random.default_rng(seed).choice(n, max_n, replace=False))]
    light = np.percentile(rgb[::4, ::4], 90, axis=(0, 1))
    t = pd.DataFrame(found.reshape(-1, 3), columns=["x", "y", "diam"]).round(1)
    t.insert(0, "uid", uid)
    t.attrs["info"] = dict(uid=uid, n_nuclei=n, light_r=light[0], light_g=light[1], light_b=light[2],
                           diam=float(np.median(found[:, 2])) if n else np.nan)
    return t


def locate(table: pd.DataFrame, max_n: int = 100, workers: int = 2, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = [(r.uid, r.path, r.scale, max_n, zlib.crc32(r.uid.encode())) for r in table.itertuples()]
    with ProcessPoolExecutor(workers) as pool:
        it = pool.map(_locate, jobs, chunksize=4)
        parts = list(progress(it, total=len(jobs)) if progress else it)
    info = pd.DataFrame([p.attrs["info"] for p in parts])
    return pd.concat([p for p in parts if len(p)], ignore_index=True), info


def _cut(job) -> np.ndarray:
    path, scale, xy, view = job
    factor = {"мельче": 0.75, "крупнее": 1.33}.get(view, 1.0)
    rgb = load_rgb(path)
    if view == "белый фон":
        rgb = np.clip(rgb * (240 / np.percentile(rgb[::4, ::4], 90, axis=(0, 1))), 0, 255).astype(np.uint8)
    rgb = resize(rgb, scale * factor)
    return np.stack([crop_square(rgb, x * factor, y * factor, CROP_PX)[0] for x, y in xy])


def cut_windows(table: pd.DataFrame, windows: pd.DataFrame, view: str = "основной", workers: int = 4, progress=None) -> np.ndarray:
    rows = table.set_index("uid")
    jobs = [(rows.path[u], rows.scale[u], g[["x", "y"]].to_numpy(), view) for u, g in windows.groupby("uid", sort=False)]
    out, i = np.empty((len(windows), 3, CROP_PX, CROP_PX), np.uint8), 0
    with ThreadPoolExecutor(workers) as pool:
        it = pool.map(_cut, jobs)
        for part in progress(it, total=len(jobs)) if progress else it:
            out[i:i + len(part)] = part.transpose(0, 3, 1, 2)
            i += len(part)
    return out


def grid_windows(table: pd.DataFrame) -> pd.DataFrame:
    from PIL import Image
    parts = []
    for r in table.itertuples():
        with Image.open(r.path) as im:
            w, h = (round(v * r.scale) for v in im.size)
        x, y = np.meshgrid(np.arange(CROP_PX // 2, w, CROP_PX), np.arange(CROP_PX // 2, h, CROP_PX))
        parts.append(pd.DataFrame(dict(uid=r.uid, x=x.ravel(), y=y.ravel())))
    return pd.concat(parts, ignore_index=True)


def image_logit(table: pd.DataFrame, windows: pd.DataFrame, logit: np.ndarray, k: int = 5) -> pd.DataFrame:
    p = pd.Series(sigmoid(np.asarray(logit, dtype=float)), index=windows["uid"].to_numpy())
    top = p.sort_values(ascending=False, kind="stable").groupby(level=0).head(k).groupby(level=0).mean().clip(1e-6, 1 - 1e-6)
    return table.assign(logit=table["uid"].map(np.log(top / (1 - top))).fillna(NO_CELLS))


def ensemble_windows(logits: list[np.ndarray], temperature: list[float]) -> np.ndarray:
    return ensemble_logit([z / t for z, t in zip(logits, temperature)])
