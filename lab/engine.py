from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from src.evaluate import ensemble_logit, sigmoid
from src.lbc import find_nuclei
from src.prepare import CROP_PX, TARGET_NUC_PX, crop_square, estimate_nucleus_diameter, resize
from src.train import load_checkpoint, predict

from .local import describe

RUN = "cric"
N_TOP, N_CONTROL = 24, 6
MAX_PIXELS = 40_000_000
MIN_SHARPNESS, MIN_LIGHT, MIN_NUCLEI = 0.135, 110, 10


def read_image(data: bytes) -> tuple[np.ndarray, str]:
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Снимок больше 40 мегапикселей. Разделите его на части.")
        if min(im.size) < CROP_PX:
            raise ValueError("Снимок слишком маленький.")
        return np.asarray(im.convert("RGB")), im.format or ""


def measure_diameter(rgb: np.ndarray, x: float, y: float) -> float | None:
    found = []
    for win in (48, 100, 160):
        d = estimate_nucleus_diameter(rgb, x, y, win)
        if np.isfinite(d) and win / 5 <= d <= win / 1.6:
            found.append(d)
    return round(float(np.median(found)), 1) if found else None


def sharpness(scaled: np.ndarray, nuclei: np.ndarray) -> float:
    gray, out = scaled.astype(float).mean(axis=2), []
    edges = ndi.gaussian_gradient_magnitude(gray, 1)
    for x, y, d in nuclei:
        box = slice(max(0, int(y - d)), int(y + d)), slice(max(0, int(x - d)), int(x + d))
        low, high = np.percentile(gray[box], (5, 90))
        out.append(np.percentile(edges[box], 95) / max(high - low, 1))
    return float(np.median(out))


def check_quality(scaled: np.ndarray, fmt: str, nuclei: np.ndarray) -> list[str]:
    notes = []
    if len(nuclei) and sharpness(scaled, nuclei) < MIN_SHARPNESS:
        notes.append("Снимок, похоже, не в фокусе")
    if np.percentile(scaled.mean(axis=2), 90) < MIN_LIGHT:
        notes.append("Снимок слишком тёмный")
    if len(nuclei) < MIN_NUCLEI:
        notes.append(f"Найдено мало ядер: {len(nuclei)}")
    if fmt in ("JPEG", "WEBP"):
        notes.append(f"Формат {fmt}: сжатие может изменить оценку, лучше PNG или TIFF")
    return notes


class Engine:
    def __init__(self, folder: str | Path, name: str = RUN):
        self.folder = folder = Path(folder)
        own = folder / f"{name}.json"
        self.settings = json.loads((folder / "demo.json").read_text(encoding="utf-8"))[RUN] if name == RUN else json.loads(own.read_text(encoding="utf-8"))
        digest = hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode())
        for f in self.settings["files"]:
            digest.update((folder / f).read_bytes())
        self.base = self.version = f"effb0-{name}-{digest.hexdigest()[:10]}"
        known = folder / "known.json"
        self.known = self.settings.get("known") if name != RUN else json.loads(known.read_text(encoding="utf-8")) if known.exists() else None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use(None)

    def use(self, tuned: Path | None) -> None:
        info = json.loads((tuned / "info.json").read_text(encoding="utf-8")) if tuned else self.settings
        self.models = [load_checkpoint((tuned or self.folder) / f, self.device) for f in info["files"]]
        self.temperature, self.version = info["temperature"], info["version"] if tuned else self.base
        self.look = info.get("look") if tuned else None

    @property
    def files(self) -> list[Path]:
        return [self.folder / f for f in self.settings["files"]]

    def score(self, crops: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
        logits = [predict(m, x, ck["cfg"], self.device, batch_size=32) / t
                  for (m, ck), t in zip(self.models, self.temperature)]
        return sigmoid(ensemble_logit(logits))

    def field(self, rgb: np.ndarray, diameter: float, fmt: str) -> tuple[list[dict], list[str]]:
        return self.inspect(rgb, diameter, fmt)[:2]

    def inspect(self, rgb: np.ndarray, diameter: float, fmt: str) -> tuple[list[dict], list[str], list[float] | None]:
        scale = TARGET_NUC_PX / diameter
        if rgb.shape[0] * rgb.shape[1] * scale ** 2 > MAX_PIXELS:
            raise ValueError("Проверьте размер нормального ядра в настройках: он слишком мал для этого снимка.")
        scaled = resize(rgb, scale)
        found = find_nuclei(scaled, liquid=self.settings.get("finder") == "liquid")
        notes = check_quality(scaled, fmt, found)
        if not len(found):
            return [], notes, None
        crops = [crop_square(scaled, x, y, CROP_PX)[0] for x, y, _ in found]
        p = self.score(crops)
        cells = [dict(x=float(x / scale), y=float(y / scale), p=float(q)) for (x, y, _), q in zip(found, p)]
        return cells, notes, describe(crops)


def cut_cells(rgb: np.ndarray, diameter: float, points: list[tuple[float, float]]) -> list[np.ndarray]:
    scale = TARGET_NUC_PX / diameter
    scaled = resize(rgb, scale)
    return [crop_square(scaled, x * scale, y * scale, CROP_PX)[0] for x, y in points]


def choose_cells(cells: list[dict], seed: int) -> list[dict]:
    out, fields = [], {}
    for c in cells:
        fields.setdefault(c.get("field_id"), []).append(c)
    for k, (fid, group) in enumerate(fields.items()):
        group = sorted(group, key=lambda c: -c["p"])
        top, rest = group[:N_TOP], group[N_TOP:]
        pick = np.random.default_rng(seed if k == 0 else (seed, k)).permutation(len(rest))[:N_CONTROL]
        out += [dict(c, source="ai") for c in top] + [dict(rest[i], source="control") for i in pick]
    return out
