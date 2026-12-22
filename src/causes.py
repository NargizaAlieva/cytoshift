from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import lab2rgb, rgb2lab

COMMON = {
    "sipakmed": {"superficial-intermediate", "koilocytotic", "dyskeratotic"},
    "herlev": {"normal_superficial", "normal_intermediate", "light_dysplastic", "moderate_dysplastic",
               "severe_dysplastic", "carcinoma_in_situ"},
    "cric": {"NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"},
}


def _lab(crops: torch.Tensor) -> np.ndarray:
    return rgb2lab(crops.permute(0, 2, 3, 1).numpy() / 255.0)


def color_stats(crops: torch.Tensor, n: int = 2000, seed: int = 0) -> dict:
    """Среднее и разброс каналов L*a*b* по всем пикселям набора."""
    idx = np.random.default_rng(seed).permutation(len(crops))[:n]
    lab = _lab(crops[np.sort(idx)]).reshape(-1, 3)
    return dict(mean=lab.mean(0), std=lab.std(0))


def recolor(crops: torch.Tensor, src: dict, dst: dict, batch: int = 512) -> torch.Tensor:
    out = []
    for i in range(0, len(crops), batch):
        lab = _lab(crops[i:i + batch])
        lab = (lab - src["mean"]) / src["std"] * dst["std"] + dst["mean"]
        lab[..., 0] = lab[..., 0].clip(0, 100)
        rgb = lab2rgb(lab).clip(0, 1)
        out.append(torch.from_numpy((rgb * 255).round().astype(np.uint8)).permute(0, 3, 1, 2))
    return torch.cat(out).contiguous()


def zoom(crops: torch.Tensor, factor: float) -> torch.Tensor:
    n, c, s, _ = crops.shape
    x = crops.float()
    size = int(round(s * factor))
    y = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if size >= s:
        o = (size - s) // 2
        return y[:, :, o:o + s, o:o + s].round().clamp(0, 255).to(torch.uint8).contiguous()
    edge = torch.cat([x[:, :, 0], x[:, :, -1], x[:, :, :, 0], x[:, :, :, -1]], dim=2)
    out = edge.median(dim=2).values[:, :, None, None].expand(n, c, s, s).clone()
    o = (s - size) // 2
    out[:, :, o:o + size, o:o + size] = y
    return out.round().clamp(0, 255).to(torch.uint8).contiguous()


def blur(crops: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(np.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(crops.float(), (r, r, r, r), mode="replicate")
    c = crops.shape[1]
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x.round().clamp(0, 255).to(torch.uint8).contiguous()
