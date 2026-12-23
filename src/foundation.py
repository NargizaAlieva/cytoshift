from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BACKBONES = {
    "effb0_imagenet": ("timm", "efficientnet_b0.ra_in1k"),
    "dinov2_small": ("timm", "vit_small_patch14_dinov2.lvd142m"),
    "dinov2_base": ("timm", "vit_base_patch14_dinov2.lvd142m"),
    "phikon": ("hf", "owkin/phikon"),
    "unicas": ("unicas", "jianght/UniCAS"),
}
NAMES = {"effb0_imagenet": "EfficientNet-B0 ImageNet", "dinov2_small": "DINOv2 ViT-S", "dinov2_base": "DINOv2 ViT-B",
         "phikon": "Phikon (гистология)",
         "unicas": "UniCAS (цитология)"}


def load_backbone(name: str, device: str):
    kind, ref = BACKBONES[name]
    if kind == "timm":
        extra = dict(img_size=224) if "dinov2" in ref else {}
        model = timm.create_model(ref, pretrained=True, num_classes=0, **extra).to(device).eval()
        return model, model, (model.pretrained_cfg["mean"], model.pretrained_cfg["std"])
    if kind == "unicas":
        return _unicas(ref, device)
    from transformers import ViTModel
    model = ViTModel.from_pretrained(ref, add_pooling_layer=False).to(device).eval()
    return model, (lambda x: model(pixel_values=x).last_hidden_state[:, 0]), IMAGENET


def unicas_architecture():
    return timm.models.VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, init_values=1e-5, mlp_ratio=2.671875 * 2,
        mlp_layer=functools.partial(timm.layers.mlp.GluMlp, gate_last=False), act_layer=torch.nn.SiLU,
        no_embed_class=False, img_size=224, num_classes=0, in_chans=3)


def _unicas(ref: str, device: str):
    from huggingface_hub import hf_hub_download
    model = unicas_architecture()
    result = model.load_state_dict(torch.load(hf_hub_download(ref, "UniCAS.pth"), map_location="cpu"), strict=False)
    assert not result.missing_keys, f"веса UniCAS не подошли: {result.missing_keys[:5]}"
    print("UniCAS: лишних ключей в весах", len(result.unexpected_keys))
    model = model.to(device).eval()
    return model, model, IMAGENET


@torch.no_grad()
def embed(name: str, crops: torch.Tensor, device: str, batch_size: int = 128, progress=None) -> np.ndarray:
    model, forward, (mean, std) = load_backbone(name, device)
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out, steps = [], range(0, len(crops), batch_size)
    for i in (progress(steps) if progress else steps):
        x = F.interpolate(crops[i:i + batch_size].to(device).float() / 255, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.autocast(device, enabled=device == "cuda"):
            f = forward((x - mean) / std)
        out.append(f.float().cpu().numpy().astype(np.float16))
    del model
    return np.concatenate(out)


def cached_embed(name: str, crops: torch.Tensor, uid, folder: str | Path, device: str, progress=None) -> np.ndarray:
    path = Path(folder) / f"{name}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["uid"]) == list(uid):
            return z["feats"]
    feats = embed(name, crops, device, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, feats=feats, uid=np.asarray(uid, dtype=str))
    return feats


def probe(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, tol=1e-3))


def fit_probe(x, y, x_val, y_val, Cs=(0.001, 0.01, 0.1, 1.0)):
    best = None
    for C in Cs:
        p = probe(C).fit(x, y)
        auc = roc_auc_score(y_val, p.decision_function(x_val))
        if best is None or auc > best[0]:
            best = (auc, C, p)
    return best[2], best[1]


def fit_with_local(x, y, x_loc, y_loc, C: float):
    w = np.r_[np.ones(len(y)), np.full(len(y_loc), len(y) / len(y_loc))]
    return probe(C).fit(np.vstack([x, x_loc]), np.r_[y, y_loc], logisticregression__sample_weight=w)
