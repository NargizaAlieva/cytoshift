from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

IMG_EXT = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

SIPAKMED_CELLS = {
    "superficial-intermediate": (831, 126),
    "parabasal": (787, 108),
    "koilocytotic": (825, 238),
    "dyskeratotic": (813, 223),
    "metaplastic": (793, 271),
}
HERLEV = {
    "superficiel": 74,
    "intermediate": 70,
    "columnar": 98,
    "light": 182,
    "moderate": 146,
    "severe": 197,
    "carcinoma": 150,
}
CRIC_CELLS = {"NILM": 6779, "ASC-US": 606, "LSIL": 1360, "ASC-H": 925, "HSIL": 1703, "SCC": 161}
CRIC_IMAGES = 400

LBC_IMAGES = {"NILM": 612, "LSIL": 113, "HSIL": 163, "SCC": 74}
LBC_TOTAL = sum(LBC_IMAGES.values())
LBC_KEYS = {
    "NILM": ("nilm", "negative"),
    "LSIL": ("lsil", "low"),
    "HSIL": ("hsil", "high"),
    "SCC": ("scc", "carcinoma"),
}


def _images(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]


def _norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(" ", "-")


def _row(dataset: str, item: str, expected: int | None, found: int) -> dict:
    ok = expected is None or expected == found
    return {"набор": dataset, "что": item, "ожидается": expected, "найдено": found, "ok": ok}


def check_sipakmed(root: Path) -> list[dict]:
    rows = []
    folders = [d for d in root.iterdir() if d.is_dir()] if root.exists() else []
    for cls, (n_cells, n_imgs) in SIPAKMED_CELLS.items():
        match = [d for d in folders if cls in _norm(d.name)]
        if not match:
            rows.append(_row("SIPaKMeD", f"{cls}: папка не найдена", n_cells, 0))
            continue
        d = match[0]
        imgs = _images(d)
        cells = [p for p in imgs if "cropped" in _norm(str(p.parent))]
        clusters = [p for p in imgs if "cropped" not in _norm(str(p.parent))]
        # Контуры ядер есть дважды: в координатах исходного снимка (рядом со снимком)
        # и в координатах вырезанной клетки (в CROPPED). Нам нужны вторые.
        nuc = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() == ".dat"
               and "nuc" in p.name.lower() and "cropped" in _norm(str(p.parent))]
        rows.append(_row("SIPaKMeD", f"{cls}: клетки (CROPPED)", n_cells, len(cells)))
        rows.append(_row("SIPaKMeD", f"{cls}: исходные снимки", n_imgs, len(clusters)))
        rows.append(_row("SIPaKMeD", f"{cls}: контуры ядер в CROPPED", n_cells, len(nuc)))
    return rows


def check_herlev(root: Path) -> list[dict]:
    rows = []
    folders = [d for d in root.rglob("*") if d.is_dir()] if root.exists() else []
    total = 0
    for key, n in HERLEV.items():
        match = [d for d in folders if key in _norm(d.name)]
        if not match:
            rows.append(_row("Herlev", f"{key}: папка не найдена", n, 0))
            continue
        imgs = _images(match[0])
        masks = [p for p in imgs if p.stem.lower().endswith("-d")]
        cells = [p for p in imgs if not p.stem.lower().endswith("-d")]
        total += len(cells)
        rows.append(_row("Herlev", f"{key}: клетки", n, len(cells)))
        rows.append(_row("Herlev", f"{key}: маски *-d", n, len(masks)))
    rows.append(_row("Herlev", "всего клеток", sum(HERLEV.values()), total))
    return rows


def _iter_cric_cells(data):
    if isinstance(data, dict):
        data = data.get("images") or data.get("data") or list(data.values())
    for img in data:
        if not isinstance(img, dict):
            continue
        image_id = img.get("image_id", img.get("image_name"))
        for cell in img.get("classifications", []):
            yield image_id, cell


def cric_label(raw: str) -> str:
    key = raw.lower().replace("-", "").replace("_", "").replace(" ", "")
    if key.startswith("negative") or key == "nilm":
        return "NILM"
    for code in CRIC_CELLS:
        if key == code.lower().replace("-", ""):
            return code
    return raw


def check_cric(root: Path) -> list[dict]:
    rows = []
    jsons = sorted(root.rglob("classifications*.json")) if root.exists() else []
    if not jsons:
        return [_row("CRIC", "classifications.json не найден", 1, 0)]
    with open(jsons[0], encoding="utf-8") as f:
        data = json.load(f)
    counts: Counter = Counter()
    raw_labels: Counter = Counter()
    image_ids = set()
    missing_xy = 0
    for image_id, cell in _iter_cric_cells(data):
        raw = str(cell.get("bethesda_system", "?")).strip()
        raw_labels[raw] += 1
        counts[cric_label(raw)] += 1
        image_ids.add(image_id)
        if cell.get("nucleus_x") is None or cell.get("nucleus_y") is None:
            missing_xy += 1
    print("CRIC, исходные метки:", dict(raw_labels))
    for cls, n in CRIC_CELLS.items():
        rows.append(_row("CRIC", f"{cls}: клетки", n, counts.get(cls, 0)))
    unknown = {k: v for k, v in raw_labels.items() if cric_label(k) not in CRIC_CELLS}
    if unknown:
        rows.append(_row("CRIC", f"неизвестные метки: {unknown}", 0, sum(unknown.values())))
    rows.append(_row("CRIC", "всего клеток", sum(CRIC_CELLS.values()), sum(counts.values())))
    rows.append(_row("CRIC", "снимков в JSON", CRIC_IMAGES, len(image_ids)))
    rows.append(_row("CRIC", "файлов-снимков на диске", CRIC_IMAGES, len(_images(root))))
    rows.append(_row("CRIC", "клеток без координат ядра", 0, missing_xy))
    return rows


def check_lbc(root: Path) -> list[dict]:
    rows = []
    folders = [d for d in root.rglob("*") if d.is_dir()] if root.exists() else []
    total = 0
    for cls, keys in LBC_KEYS.items():
        match = [d for d in folders if any(k in _norm(d.name) for k in keys)]
        match.sort(key=lambda d: len(d.parts), reverse=True)
        n = len(_images(match[0])) if match else 0
        total += n
        rows.append(_row("Mendeley LBC", f"{cls}: снимки" + ("" if match else " (папка не найдена)"), LBC_IMAGES[cls], n))
    rows.append(_row("Mendeley LBC", "всего снимков", LBC_TOTAL, total))
    return rows


def check_all(data_root: str | Path) -> list[dict]:
    data_root = Path(data_root)
    rows = (
        check_sipakmed(data_root / "sipakmed")
        + check_herlev(data_root / "herlev")
        + check_cric(data_root / "cric")
        + check_lbc(data_root / "mendeley_lbc")
    )
    width = max(len(r["что"]) for r in rows)
    print(f"{'набор':<14}{'что':<{width + 2}}{'ожидается':>10}{'найдено':>10}")
    for r in rows:
        exp = "—" if r["ожидается"] is None else r["ожидается"]
        mark = "OK" if r["ok"] else "!!"
        print(f"{r['набор']:<14}{r['что']:<{width + 2}}{exp!s:>10}{r['найдено']:>10}  {mark}")
    bad = [r for r in rows if not r["ok"]]
    print("\nВсё сходится." if not bad else f"\nРасхождений: {len(bad)}. Проверьте строки с '!!'.")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="папка data/ с четырьмя наборами")
    check_all(ap.parse_args().root)
