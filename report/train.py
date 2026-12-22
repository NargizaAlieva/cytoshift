from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from .evaluate import binary_metrics

RUNS = {
    "sipakmed": ["sipakmed"],
    "cric": ["cric"],
    "both": ["sipakmed", "cric"],
}


def load_config(path: str | Path, *extra: str | Path, **overrides) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for p in extra:
        cfg |= yaml.safe_load(Path(p).read_text(encoding="utf-8"))
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise KeyError(f"нет таких параметров в {path}: {sorted(unknown)}")
    return {**cfg, **overrides}


def load_crops(splits: pd.DataFrame, crop_root: str | Path, progress=None) -> torch.Tensor:
    paths = splits["crop_path"]
    arr = []
    for p in (progress(paths) if progress else paths):
        with Image.open(Path(crop_root) / p) as im:
            arr.append(np.asarray(im.convert("RGB")))
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()


def fingerprint(cfg: dict, train_sets: list[str], splits: pd.DataFrame) -> str:
    cols = ["uid", "label", "split", "scale", "nuc_x", "nuc_y", "pad_frac"]
    table = splits[cols].sort_values("uid").round(4).to_csv(index=False)
    text = json.dumps([cfg, sorted(train_sets)], sort_keys=True) + table
    return hashlib.md5(text.encode()).hexdigest()


# аугментации (на GPU, x — float 0..1, N×3×H×W)

def random_geometry(x: torch.Tensor, max_scale: float) -> torch.Tensor:
    n = len(x)
    angle = torch.rand(n, device=x.device) * 2 * math.pi
    s = 1 + (torch.rand(n, device=x.device) * 2 - 1) * max_scale
    flip = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    cos, sin, zero = torch.cos(angle) / s, torch.sin(angle) / s, torch.zeros_like(s)
    theta = torch.stack([torch.stack([cos * flip, -sin, zero], 1),
                         torch.stack([sin * flip, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def random_color(x: torch.Tensor, prob: float, stain: float, brightness: float, contrast: float,
                 saturation: float, hue: float) -> torch.Tensor:
    n, dev = len(x), x.device

    def rand(limit, channels=1):
        return (torch.rand(n, channels, 1, 1, device=dev) * 2 - 1) * limit

    z = torch.exp(torch.log(x.clamp(min=1 / 255)) * (1 + rand(stain, 3)))
    z = z * (1 + rand(brightness))
    mean = z.mean(dim=(1, 2, 3), keepdim=True)
    z = mean + (z - mean) * (1 + rand(contrast))

    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    y, i, q = torch.einsum("cd,ndhw->nchw", to_yiq, z).unsqueeze(2).unbind(1)
    a, k = rand(hue) * 2 * math.pi, 1 + rand(saturation)
    yiq = torch.cat([y, k * (i * torch.cos(a) - q * torch.sin(a)), k * (i * torch.sin(a) + q * torch.cos(a))], 1)
    z = torch.einsum("cd,ndhw->nchw", torch.linalg.inv(to_yiq), yiq).clamp(0, 1)
    return torch.where(torch.rand(n, 1, 1, 1, device=dev) < prob, z, x)


def put_frame(im: torch.Tensor, top: int, bottom: int, left: int, right: int) -> torch.Tensor:
    box = im[:, top:bottom, left:right]
    edge = torch.cat([box[:, 0], box[:, -1], box[:, :, 0], box[:, :, -1]], dim=1)
    out = edge.median(dim=1).values[:, None, None].expand_as(im).clone()
    out[:, top:bottom, left:right] = box
    return out


def find_frame(im: torch.Tensor) -> tuple[int, int, int, int]:
    def margin(lines):
        same = (lines == lines[:, :1, :1]).all(dim=2).all(dim=0)
        return int(same.int().cumprod(0).sum())

    rows, cols = im, im.transpose(1, 2)
    size = im.shape[-1]
    return margin(rows), size - margin(rows.flip(1)), margin(cols), size - margin(cols.flip(1))


def random_frame(x: torch.Tensor, prob: float, min_half: int) -> torch.Tensor:
    size = x.shape[-1]
    c = size // 2
    x = x.clone()
    for i in np.flatnonzero(torch.rand(len(x)).numpy() < prob):
        left, right, top, bottom = torch.randint(min_half, int(c * 1.25) + 1, (4,)).clamp(max=c).tolist()
        x[i] = put_frame(x[i], c - top, c + bottom, c - left, c + right)
    return x


def augment(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    x = random_geometry(x, cfg["max_scale"])
    if cfg.get("color"):
        x = random_color(x, **cfg["color"])
    return random_frame(x, cfg["frame_prob"], cfg["frame_min_half"])


# модель

def build_model(cfg: dict, pretrained: bool | None = None) -> torch.nn.Module:
    pretrained = cfg["pretrained"] if pretrained is None else pretrained
    return timm.create_model(cfg["model"], pretrained=pretrained, num_classes=1,
                             drop_rate=cfg["drop_rate"])


def prepare_batch(x: torch.Tensor, model: torch.nn.Module, img_size: int) -> torch.Tensor:
    x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mean = torch.tensor(model.pretrained_cfg["mean"], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(model.pretrained_cfg["std"], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict(model, crops: torch.Tensor, cfg: dict, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        x = prepare_batch(crops[i:i + batch_size].to(device).float() / 255, model, cfg["img_size"])
        with torch.autocast(device, enabled=device == "cuda"):
            z = model(x)
        out.append(z.float().squeeze(1).cpu().numpy())
    return np.concatenate(out)


def load_checkpoint(path: str | Path, device: str):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["cfg"], pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def train_run(run: str, train_sets: list[str], splits: pd.DataFrame, crops: torch.Tensor, cfg: dict,
              ckpt_dir: str | Path, out_dir: str | Path, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir, out_dir = Path(ckpt_dir), Path(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt, pred_path = ckpt_dir / f"{run}.pt", out_dir / f"{run}_pred.csv"
    splits = splits.reset_index(drop=True)
    assert len(splits) == len(crops), "число вырезок не совпадает со splits"
    fp = fingerprint(cfg, train_sets, splits)

    if ckpt.exists() and pred_path.exists():
        old = torch.load(ckpt, map_location="cpu", weights_only=True)
        if old["fingerprint"] == fp:
            print(f"{run}: уже обучена (эпоха {old['epoch']}) — пропускаю")
            return dict(run=run, epoch=old["epoch"], **old["val"])

    in_domain = splits["dataset"].isin(train_sets)
    tr = np.flatnonzero(in_domain & (splits["split"] == "train"))
    va = np.flatnonzero(in_domain & (splits["split"] == "val"))
    assert len(tr) and len(va), f"нет данных для {train_sets}"
    y_all = torch.tensor(splits["label"].to_numpy(), dtype=torch.float32)
    y_va = splits["label"].to_numpy()[va]

    torch.manual_seed(cfg["seed"])
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = cfg["batch_size"]
    steps = len(tr) // bs
    assert steps > 0, "обучающих клеток меньше, чем batch_size"
    warm, total = cfg["warmup_epochs"] * steps, cfg["epochs"] * steps

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    history, best = [], None
    print(f"{run}: train {len(tr)}, val {len(va)}, {steps} шагов на эпоху")
    for epoch in range(1, cfg["epochs"] + 1):
        t0, losses = time.time(), []
        model.train()
        order = tr[torch.randperm(len(tr)).numpy()]
        for k in range(steps):
            idx = torch.from_numpy(order[k * bs:(k + 1) * bs])
            x = augment(crops[idx].to(device).float() / 255, cfg)
            x = prepare_batch(x, model, cfg["img_size"])
            with torch.autocast(device, enabled=device == "cuda"):
                z = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(z.float(), y_all[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.detach())
        val = binary_metrics(y_va, predict(model, crops[va], cfg, device))
        train_loss = torch.stack(losses).mean().item()
        history.append(dict(run=run, epoch=epoch, train_loss=train_loss,
                            **{f"val_{k}": v for k, v in val.items()}))
        mark = ""
        if best is None or val["loss"] < best["val"]["loss"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best, mark = dict(epoch=epoch, val=val, state_dict=state), " *"
        print(f"  {epoch:2d}: train loss {train_loss:.3f} | val loss {val['loss']:.3f}, AUC {val['auc']:.4f}, "
              f"чувств. {val['sens']:.3f}, специф. {val['spec']:.3f} | {time.time() - t0:.0f} с{mark}")

    model.load_state_dict(best["state_dict"])
    ev = splits[splits["split"].isin(["val", "test"])]
    pred = ev[["uid", "dataset", "source_image", "label_orig", "label", "subgroup", "split", "pad_frac"]].copy()
    pred.insert(0, "run", run)
    pred["logit"] = predict(model, crops[ev.index.to_numpy()], cfg, device)
    pred.to_csv(pred_path, index=False)
    pd.DataFrame(history).to_csv(out_dir / f"{run}_history.csv", index=False)
    torch.save(dict(**best, cfg=cfg, train_sets=list(train_sets), fingerprint=fp), ckpt)
    return dict(run=run, epoch=best["epoch"], **best["val"])
