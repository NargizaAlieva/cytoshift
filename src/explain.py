from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .train import prepare_batch, put_frame


def gradcam(model, crops: torch.Tensor, cfg: dict, device: str, batch_size: int = 128,
            sign: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, maps = [], []
    for i in range(0, len(crops), batch_size):
        x = crops[i:i + batch_size].to(device).float() / 255
        with torch.no_grad():
            feats = model.forward_features(prepare_batch(x, model, cfg["img_size"]))
        feats = feats.detach().requires_grad_(True)
        z = model.forward_head(feats).squeeze(1)
        side = torch.where(z >= 0, 1.0, -1.0).detach() if sign is None else sign
        grad, = torch.autograd.grad((z * side).sum(), feats)
        cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * feats).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=crops.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        logits.append(z.detach().cpu().numpy())
        maps.append(cam.cpu().numpy())
    return np.concatenate(logits), np.concatenate(maps)


def center_disk(size: int, radius: float) -> np.ndarray:
    d = np.arange(size) - (size - 1) / 2
    return d[:, None] ** 2 + d[None] ** 2 <= radius ** 2


def center_share(maps: np.ndarray, radius: float) -> np.ndarray:
    total = maps.sum(axis=(1, 2))
    inside = maps[:, center_disk(maps.shape[-1], radius)].sum(axis=1)
    return np.where(total > 0, inside / np.maximum(total, 1e-12), np.nan)


def only_center(crops: torch.Tensor, half: int) -> torch.Tensor:
    c = crops.shape[-1] // 2
    return torch.stack([put_frame(x, c - half, c + half, c - half, c + half) for x in crops])


def hide_center(crops: torch.Tensor, radius: float) -> torch.Tensor:
    disk = torch.from_numpy(center_disk(crops.shape[-1], radius))
    out = crops.clone()
    out[:, :, disk] = crops[:, :, ~disk].median(dim=2, keepdim=True).values
    return out
