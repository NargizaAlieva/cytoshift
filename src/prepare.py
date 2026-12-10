from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, draw, filters, measure

from .check_data import IMG_EXT, _norm, cric_label

TARGET_NUC_PX = 24
CROP_PX = 96
CRIC_EST_WIN = 48

COUNTRY = {"sipakmed": "Greece", "herlev": "Denmark", "cric": "Brazil"}

SIPAKMED_CLASSES = {
    "superficial-intermediate": ("superficial-intermediate", 0, ""),
    "parabasal": ("parabasal", 0, ""),
    "metaplastic": ("metaplastic", 0, ""),
    "koilocytotic": ("koilocytotic", 1, ""),
    "dyskeratotic": ("dyskeratotic", 1, ""),
}
HERLEV_CLASSES = {
    "superficiel": ("normal_superficial", 0, ""),
    "intermediate": ("normal_intermediate", 0, ""),
    "columnar": ("normal_columnar", 0, ""),
    "light": ("light_dysplastic", 1, ""),
    "moderate": ("moderate_dysplastic", 1, ""),
    "severe": ("severe_dysplastic", 1, "HSIL+"),
    "carcinoma": ("carcinoma_in_situ", 1, "HSIL+"),
}
CRIC_CLASSES = {
    "NILM": ("NILM", 0, ""),
    "ASC-US": ("ASC-US", 1, ""),
    "LSIL": ("LSIL", 1, ""),
    "ASC-H": ("ASC-H", 1, "ASC-H+"),
    "HSIL": ("HSIL", 1, "ASC-H+"),
    "SCC": ("SCC", 1, "ASC-H+"),
}
REFERENCE = {
    "sipakmed": {"superficial-intermediate"},
    "herlev": {"normal_superficial", "normal_intermediate"},
    "cric": {"NILM"},
}


def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def mask_stats(mask: np.ndarray) -> tuple[float, float, float]:
    area = int(mask.sum())
    if area < 4:
        return np.nan, np.nan, np.nan
    rr, cc = np.nonzero(mask)
    return float(cc.mean()), float(rr.mean()), float(2 * np.sqrt(area / np.pi))


def _junk(p: Path) -> bool:
    return "__macosx" in str(p).lower() or p.name.startswith("._")


def _sorted_dirs(root: Path, key: str) -> list[Path]:
    dirs = [d for d in root.rglob("*") if d.is_dir() and key in _norm(d.name) and not _junk(d)]
    return sorted(dirs, key=lambda d: len(d.parts), reverse=True)


# SIPaKMeD

def read_contour(path: Path) -> np.ndarray | None:
    text = path.read_text(errors="ignore")
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]
    if len(nums) < 6:
        return None
    return np.asarray(nums[: len(nums) // 2 * 2]).reshape(-1, 2)


def contour_mask(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    x, y = pts[:, 0], pts[:, 1]
    if (x.max() > w + 1 and x.max() <= h + 1) or (y.max() > h + 1 and y.max() <= w + 1):
        x, y = y, x
    mask = np.zeros((h, w), dtype=bool)
    rr, cc = draw.polygon(y, x, shape=(h, w))
    mask[rr, cc] = True
    return mask


def _poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def match_contour(crop_pts: np.ndarray, candidates: list[np.ndarray], tol_px: float = 1.5,
                  tol_area: float = 0.03):
    c0 = crop_pts.mean(axis=0)
    a0 = _poly_area(crop_pts)
    best, best_err = None, np.inf
    for pts in candidates:
        c1 = pts.mean(axis=0)
        if len(pts) == len(crop_pts):
            err = np.abs((pts - c1) - (crop_pts - c0)).max()
            if err <= tol_px and err < best_err:
                best, best_err = c1 - c0, err
    if best is not None:
        return best

    close = [p for p in candidates if a0 > 0 and abs(_poly_area(p) - a0) / a0 <= tol_area]
    if len(close) == 1:
        return close[0].mean(axis=0) - c0
    return None


def index_sipakmed(root: str | Path, use_clusters: bool = True) -> pd.DataFrame:
    root = Path(root)
    rows, no_contour, from_cell = [], 0, 0
    for key, (cls, label, sub) in SIPAKMED_CLASSES.items():
        dirs = [d for d in root.iterdir() if d.is_dir() and key in _norm(d.name) and not _junk(d)]
        if not dirs:
            raise FileNotFoundError(f"SIPaKMeD: нет папки класса «{key}» в {root}")
        all_files = [p for p in dirs[0].rglob("*") if p.is_file() and not _junk(p)]
        files = [p for p in all_files if "cropped" in _norm(str(p.parent))]

        cl_files = [p for p in all_files if "cropped" not in _norm(str(p.parent))]
        cl_img = {p.stem.lower(): p for p in cl_files if p.suffix.lower() in IMG_EXT}
        cl_nuc: dict[str, list[np.ndarray]] = {}
        if use_clusters:
            for p in cl_files:
                m = re.match(r"^(\d+)", p.stem)
                if p.suffix.lower() == ".dat" and "nuc" in p.stem.lower() and m:
                    pts = read_contour(p)
                    if pts is not None:
                        cl_nuc.setdefault(m.group(1), []).append(pts)
        nuc: dict[str, list[Path]] = {}
        for p in files:
            if p.suffix.lower() == ".dat" and "nuc" in p.stem.lower():
                k = re.sub(r"[_-]?nuc(?:leus)?", "", p.stem.lower()).strip("_-")
                nuc.setdefault(k, []).append(p)
        for p in sorted(f for f in files if f.suffix.lower() in IMG_EXT):
            m = re.match(r"^(\d+)[_-](\d+)$", p.stem)
            cluster = m.group(1) if m else p.stem
            with Image.open(p) as im:
                w, h = im.size
            mask = np.zeros((h, w), dtype=bool)
            contours = []
            for dat in nuc.get(p.stem.lower(), []):
                pts = read_contour(dat)
                if pts is not None:
                    contours.append(pts)
                    mask |= contour_mask(pts, (h, w))
            cx, cy, diam = mask_stats(mask)
            source, img_path, crop_from = "mask", p, "cell"
            if np.isnan(cx):
                no_contour += 1
                cx, cy, source = w / 2, h / 2, "center"
            elif use_clusters and len(contours) == 1 and cluster.lower() in cl_img:
                shift = match_contour(contours[0], cl_nuc.get(cluster, []))
                if shift is not None:
                    big = cl_img[cluster.lower()]
                    with Image.open(big) as im:
                        bw, bh = im.size
                    x, y = cx + shift[0], cy + shift[1]
                    if 0 <= x < bw and 0 <= y < bh:
                        cx, cy, img_path, crop_from = x, y, big, "cluster"
            from_cell += crop_from == "cell"
            rows.append(dict(
                dataset="sipakmed", source_image=f"{cls}/{cluster}", cell_id=p.stem,
                abs_path=str(img_path), label_orig=cls, label=label, subgroup=sub,
                nuc_x=cx, nuc_y=cy, nuc_diam_mask=diam, nuc_source=source, crop_from=crop_from))
    if no_contour:
        print(f"SIPaKMeD: у {no_contour} клеток не найден контур ядра — взят центр снимка")
    if use_clusters:
        print(f"SIPaKMeD: {len(rows) - from_cell} клеток вырезаются из снимков-кластеров, "
              f"{from_cell} — из CROPPED (кластер не сопоставлен)")
    return pd.DataFrame(rows)


# Herlev

def herlev_nucleus_mask(mask_rgb: np.ndarray, nuc_color=None, tol: int = 30) -> np.ndarray:
    rgb = mask_rgb.astype(int)
    if nuc_color is not None:
        return np.all(np.abs(rgb - np.asarray(nuc_color)) <= tol, axis=-1)
    flat = rgb.reshape(-1, 3)
    colors, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(rgb.shape[:2])
    big = [i for i in np.argsort(-counts) if counts[i] >= 0.005 * flat.shape[0]][:6]
    if len(big) < 2:
        return np.zeros(rgb.shape[:2], dtype=bool)
    border = np.concatenate([inverse[0], inverse[-1], inverse[:, 0], inverse[:, -1]])
    bg = max(big, key=lambda i: int((border == i).sum()))
    bg_mask = inverse == bg
    best, best_contact = None, np.inf
    for i in big:
        if i == bg:
            continue
        region = inverse == i
        ring = ndi.binary_dilation(region, iterations=2) & ~region
        contact = (ring & bg_mask).sum() / max(ring.sum(), 1)
        if contact < best_contact:
            best, best_contact = i, contact
    nucleus = inverse == best
    lab, n = ndi.label(nucleus)
    if n > 1:
        sizes = ndi.sum(nucleus, lab, index=range(1, n + 1))
        nucleus = lab == (int(np.argmax(sizes)) + 1)
    return nucleus


def index_herlev(root: str | Path, nuc_color=None) -> pd.DataFrame:
    root = Path(root)
    rows, no_mask = [], 0
    for key, (cls, label, sub) in HERLEV_CLASSES.items():
        dirs = _sorted_dirs(root, key)
        if not dirs:
            raise FileNotFoundError(f"Herlev: нет папки класса «{key}» в {root}")
        imgs = [p for p in dirs[0].iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXT and not _junk(p)]
        masks = {p.stem.lower()[:-2]: p for p in imgs if p.stem.lower().endswith("-d")}
        for p in sorted(p for p in imgs if not p.stem.lower().endswith("-d")):
            mpath = masks.get(p.stem.lower())
            cx = cy = diam = np.nan
            if mpath is not None:
                cx, cy, diam = mask_stats(herlev_nucleus_mask(load_rgb(mpath), nuc_color))
            source = "mask"
            if np.isnan(cx):
                no_mask += 1
                with Image.open(p) as im:
                    w, h = im.size
                cx, cy, source = w / 2, h / 2, "center"
            rows.append(dict(
                dataset="herlev", source_image=p.stem, cell_id=p.stem,
                abs_path=str(p), label_orig=cls, label=label, subgroup=sub,
                nuc_x=cx, nuc_y=cy, nuc_diam_mask=diam, nuc_source=source))
    if no_mask:
        print(f"Herlev: у {no_mask} клеток не найдена маска ядра — взят центр снимка")
    return pd.DataFrame(rows)


# CRIC

def index_cric(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    js = sorted(root.rglob("classifications*.json"))
    if not js:
        raise FileNotFoundError(f"CRIC: нет classifications.json в {root}")
    data = json.loads(js[0].read_text(encoding="utf-8"))
    files = {p.name: p for p in root.rglob("*.png")}
    rows, missing = [], set()
    for img in data:
        p = files.get(img["image_name"])
        if p is None:
            missing.add(img["image_name"])
            continue
        for c in img["classifications"]:
            cls, label, sub = CRIC_CLASSES[cric_label(c["bethesda_system"])]
            rows.append(dict(
                dataset="cric", source_image=str(img["image_id"]),
                cell_id=f"img{img['image_id']}_cell{c['cell_id']}",
                abs_path=str(p), label_orig=cls, label=label, subgroup=sub,
                nuc_x=float(c["nucleus_x"]) - 1, nuc_y=float(c["nucleus_y"]) - 1,
                nuc_diam_mask=np.nan, nuc_source="point"))
    if missing:
        print(f"CRIC: нет файлов для {len(missing)} снимков из разметки")
    return pd.DataFrame(rows)


def build_index(data_root: str | Path, herlev_nuc_color=None) -> pd.DataFrame:
    data_root = Path(data_root)
    df = pd.concat([
        index_sipakmed(data_root / "sipakmed"),
        index_herlev(data_root / "herlev", herlev_nuc_color),
        index_cric(data_root / "cric"),
    ], ignore_index=True)
    df["country"] = df["dataset"].map(COUNTRY)
    df["crop_from"] = df["crop_from"].fillna(df["dataset"].map({"herlev": "cell", "cric": "image"}))
    df["ascus"] = df["label_orig"].eq("ASC-US")
    df["uid"] = (df["dataset"] + "__" + df["label_orig"] + "__" + df["cell_id"]).str.replace(
        r"[^\w.-]+", "_", regex=True)
    assert df["uid"].is_unique, "uid клеток повторяются"
    df["image_path"] = [str(Path(p).relative_to(data_root)) for p in df["abs_path"]]
    return df


# масштаб

def estimate_nucleus_diameter(rgb: np.ndarray, cx: float, cy: float, win: float) -> float:
    h, w = rgb.shape[:2]
    half = max(int(round(win / 2)), 6)
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
    patch = rgb[ya:yb, xa:xb]
    if min(patch.shape[:2]) < 8:
        return np.nan
    gray = filters.gaussian(color.rgb2gray(patch), sigma=1)
    try:
        thr = filters.threshold_multiotsu(gray, classes=3)[0]
    except ValueError:
        return np.nan
    dark = ndi.binary_fill_holes(gray < thr)
    lab, n = ndi.label(dark)
    if n == 0:
        return np.nan
    px = min(max(int(round(cx)) - xa, 0), patch.shape[1] - 1)
    py = min(max(int(round(cy)) - ya, 0), patch.shape[0] - 1)
    k = lab[py, px]
    if k == 0:
        cents = ndi.center_of_mass(dark, lab, range(1, n + 1))
        d = [np.hypot(c[1] - px, c[0] - py) for c in cents]
        i = int(np.argmin(d))
        if d[i] > half / 3:
            return np.nan
        k = i + 1
    region = lab == k
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return np.nan
    if region.sum() < 4:
        return np.nan
    return float(2 * np.sqrt(region.sum() / np.pi))


def compute_scales(df: pd.DataFrame, data_root: str | Path, n_ref: int = 300, seed: int = 0,
                   target: float = TARGET_NUC_PX, cric_win: float = CRIC_EST_WIN) -> dict:
    data_root = Path(data_root)
    out, ratios = {}, []
    for ds in ["sipakmed", "herlev"]:
        ref = df[(df.dataset == ds) & df.label_orig.isin(REFERENCE[ds]) & df.nuc_diam_mask.notna()]
        sample = ref.sample(min(n_ref, len(ref)), random_state=seed)
        r = []
        for row in sample.itertuples():
            est = estimate_nucleus_diameter(load_rgb(data_root / row.image_path), row.nuc_x, row.nuc_y,
                                            4 * row.nuc_diam_mask)
            if not np.isnan(est):
                r.append(est / row.nuc_diam_mask)
        ratios += r
        out[ds] = dict(method="mask", n_ref=int(len(ref)),
                       ref_median_diam=float(ref.nuc_diam_mask.median()),
                       est_over_mask=float(np.median(r)) if r else None, n_est_ok=len(r))
    bias = float(np.median(ratios)) if ratios else 1.0

    ref = df[(df.dataset == "cric") & df.label_orig.isin(REFERENCE["cric"])]
    sample = ref.sample(min(n_ref, len(ref)), random_state=seed)
    est = []
    for path, g in sample.groupby("image_path"):
        rgb = load_rgb(data_root / path)
        est += [estimate_nucleus_diameter(rgb, r.nuc_x, r.nuc_y, cric_win) for r in g.itertuples()]
    est = np.asarray([e for e in est if not np.isnan(e)])
    raw = float(np.median(est)) if len(est) else np.nan
    out["cric"] = dict(method="estimate / bias", n_ref=int(len(ref)), n_est_ok=int(len(est)),
                       raw_est_median=raw, bias=bias, ref_median_diam=raw / bias)
    for ds in out:
        out[ds]["scale"] = float(target / out[ds]["ref_median_diam"])
    out["_params"] = dict(target_nuc_px=target, crop_px=CROP_PX, cric_est_win=cric_win,
                          n_ref=n_ref, seed=seed)
    return out


# вырезка

def resize(rgb: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1) < 1e-3:
        return rgb
    h, w = rgb.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS))


def border_color(rgb: np.ndarray) -> np.ndarray:
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return np.median(edge, axis=0).astype(rgb.dtype)


def crop_square(rgb: np.ndarray, cx: float, cy: float, size: int, pad_mode: str = "background"):
    h, w = rgb.shape[:2]
    x0, y0 = int(round(cx)) - size // 2, int(round(cy)) - size // 2
    x1, y1 = x0 + size, y0 + size
    patch = rgb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    pad_frac = 1 - patch.shape[0] * patch.shape[1] / (size * size)
    pads = ((max(0, -y0), max(0, y1 - h)), (max(0, -x0), max(0, x1 - w)), (0, 0))
    if any(p for pair in pads for p in pair):
        if pad_mode == "background":
            bg = border_color(rgb)
            patch = np.stack([np.pad(patch[..., c], pads[:2], constant_values=bg[c])
                              for c in range(patch.shape[2])], axis=-1)
        else:
            patch = np.pad(patch, pads, mode=pad_mode)
    return patch, float(pad_frac)


def crop_all(df: pd.DataFrame, scales: dict, data_root: str | Path, out_dir: str | Path,
             size: int = CROP_PX, pad_mode: str = "background", progress=None) -> pd.DataFrame:
    data_root, out_dir = Path(data_root), Path(out_dir)
    df = df.copy()
    crop_path, pad_frac = {}, {}
    groups = df.groupby("image_path", sort=False)
    it = progress(groups, total=groups.ngroups) if progress else groups
    for path, g in it:
        s = scales[g["dataset"].iloc[0]]["scale"]
        rgb = resize(load_rgb(data_root / path), s)
        for row in g.itertuples():
            patch, pf = crop_square(rgb, row.nuc_x * s, row.nuc_y * s, size, pad_mode)
            rel = Path(row.dataset) / row.label_orig / f"{row.uid}.png"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(patch).save(out_dir / rel)
            crop_path[row.Index], pad_frac[row.Index] = str(rel), pf
    df["crop_path"] = pd.Series(crop_path)
    df["pad_frac"] = pd.Series(pad_frac)
    df["scale"] = df["dataset"].map(lambda d: scales[d]["scale"])
    df["nuc_diam_scaled"] = df["nuc_diam_mask"] * df["scale"]
    return df


CSV_COLUMNS = ["uid", "dataset", "country", "source_image", "cell_id", "label_orig", "label",
               "subgroup", "ascus", "image_path", "nuc_x", "nuc_y", "nuc_diam_mask", "nuc_source",
               "crop_from", "scale", "nuc_diam_scaled", "crop_path", "pad_frac"]


def save_grid(df: pd.DataFrame, out_dir: str | Path, path: str | Path, n: int = 50, seed: int = 0,
              title: str = ""):
    import matplotlib.pyplot as plt

    sample = df.sample(min(n, len(df)), random_state=seed)
    cols = 10
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, row in zip(np.ravel(axes), sample.itertuples()):
        ax.imshow(Image.open(Path(out_dir) / row.crop_path))
        ax.set_title(row.label_orig[:14], fontsize=7, color="crimson" if row.label else "black")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig
