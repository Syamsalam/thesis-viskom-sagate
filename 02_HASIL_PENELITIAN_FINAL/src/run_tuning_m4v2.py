"""Eksperimen Tuning M4_v2 (VG-SA-Gate v2) vs Baseline Adil M0_v2 pada Dataset PothRGBD.

Empat perbaikan pada M4_v2 (tanpa mengubah atau menimpa checkpoint lama):
1. Zero-Initialized Residual Gate (F_fused = F_R + gamma * delta_gate, gamma init 0.0).
2. Input Depth 3-kanal geometri di DepthEncoderV2 (depth ternormalisasi + Local Depth Residual + gradien tepi).
3. ValidityMaskExtractorV2 yang hanya meredam sigma_loc di sekitar zero-depth / lonjakan ekstrem.
4. Pelatihan 2-tahap (Stage 1 freeze RGB backbone -> Stage 2 end-to-end differential LR, 80-100 epoch)
   dengan augmentasi dua arah:
   - Synthetic RGB shadow/darkening (diterapkan identik ke M0_v2 dan M4_v2 agar apple-to-apple),
   - Progressive light depth-dropout (p = 0.0 -> 0.18 pada M4_v2).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import pathlib
import subprocess
import sys
import time
from copy import copy, deepcopy

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from run_pilot_s4 import (
    DATA_DIR,
    DEFAULT_DEPTH_ENCODING,
    FIG_DIR,
    META_PATH,
    METRICS_DIR,
    RGB_YAML,
    RGBD_DIRS,
    RGBD_YAMLS,
    RUN_SUFFIX,
    RUNS_DIR,
    WEIGHTS_PT,
    benchmark_fps_and_params,
    boundary_f1,
    common_train_args,
    infer_binary_mask,
    rasterize_gt_mask,
    run_ultralytics_val,
)
from vg_sa_gate_model import DEPTH_ENCODINGS, DualBranchYOLO26Seg

CONDITIONS_CSV = DATA_DIR / "pothrgbd_test_conditions.csv"


def zero_depth_pad_borders(imgs: torch.Tensor) -> torch.Tensor:
    """Hilangkan artefak borderValue=114 pada kanal depth (ch=3) hasil warpAffine/LetterBox.

    Piksel border dari cv2.warpAffine memiliki nilai tepat 114/255 pada keempat kanal;
    menyetel kanal depth-nya ke 0.0 membuatnya otomatis dikenali sebagai zero-depth (M_valid=0).
    """
    if imgs.shape[1] < 4:
        return imgs
    pad_val = 114.0 / 255.0
    is_pad = (imgs[:, :4] - pad_val).abs().amax(dim=1, keepdim=True) < (0.5 / 255.0)
    if is_pad.any():
        imgs = imgs.clone()
        imgs[:, 3:4] = torch.where(is_pad, torch.zeros_like(imgs[:, 3:4]), imgs[:, 3:4])
    return imgs


def apply_synthetic_rgb_shadow(imgs: torch.Tensor, p: float = 0.25) -> torch.Tensor:
    """Augmentasi synthetic RGB shadow / darkening realistis pada kanal [:3] saja (depth utuh).

    Diterapkan identik untuk M0_v2 dan M4_v2 agar perbandingan apple-to-apple.
    """
    if p <= 0.0:
        return imgs
    b, c, h, w = imgs.shape
    device, dtype = imgs.device, imgs.dtype
    out = imgs.clone()

    # Grid koordinat ternormalisasi untuk bayangan miring/elips lokal
    gh = max(8, h // 16)
    gw = max(8, w // 16)
    yy = torch.linspace(-1.0, 1.0, gh, device=device, dtype=torch.float32).view(gh, 1).expand(gh, gw)
    xx = torch.linspace(-1.0, 1.0, gw, device=device, dtype=torch.float32).view(1, gw).expand(gh, gw)

    for i in range(b):
        if torch.rand(1).item() >= p:
            continue
        rgb = out[i, :3].float()
        if torch.rand(1).item() < 0.75:
            # 75%: Bayangan lokal luar ruang realistis (half-plane miring atau patch elips lembut)
            if torch.rand(1).item() < 0.60:
                theta = torch.rand(1).item() * 2.0 * np.pi
                offset = -0.35 + 0.70 * torch.rand(1).item()
                sharpness = 3.0 + 5.0 * torch.rand(1).item()
                proj = xx * float(np.cos(theta)) + yy * float(np.sin(theta)) - offset
                mask_low = torch.sigmoid(proj * sharpness)
            else:
                cx = -0.5 + 1.0 * torch.rand(1).item()
                cy = -0.5 + 1.0 * torch.rand(1).item()
                rx = 0.35 + 0.45 * torch.rand(1).item()
                ry = 0.35 + 0.45 * torch.rand(1).item()
                dist2 = ((xx - cx) / rx).square() + ((yy - cy) / ry).square()
                mask_low = torch.sigmoid((1.0 - dist2) * 4.0)

            mask = F.interpolate(
                mask_low.unsqueeze(0).unsqueeze(0),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )[0]  # (1, H, W)
            dark_alpha = 0.38 + 0.30 * torch.rand(1).item()  # 0.38 .. 0.68 (bayangan alami)
            tint = torch.tensor([0.96, 0.99, 1.04], device=device, dtype=torch.float32).view(3, 1, 1)
            factor = (1.0 - mask) + mask * (dark_alpha * tint)
            rgb = (rgb * factor).clamp(0.0, 1.0)
        else:
            # 25%: Peredupan mendung / low-light ringan (tanpa menggelapkan ekstrem)
            gamma_v = 1.15 + 0.30 * torch.rand(1).item()  # 1.15 .. 1.45
            scale = 0.55 + 0.25 * torch.rand(1).item()    # 0.55 .. 0.80
            rgb = (rgb.clamp(min=1e-4).pow(gamma_v) * scale).clamp(0.0, 1.0)

        out[i, :3] = rgb.to(dtype)
    return out


def make_fair_m0_trainer(shadow_p: float = 0.30):
    """Trainer M0_v2 (YOLO26n-seg RGB-Only) dengan protokol & augmentasi RGB shadow identik."""

    class FairM0V2Trainer(SegmentationTrainer):
        def preprocess_batch(self, batch: dict) -> dict:
            batch = super().preprocess_batch(batch)
            if self.model.training:
                batch["img"] = zero_depth_pad_borders(batch["img"])
                if shadow_p > 0.0:
                    batch["img"] = apply_synthetic_rgb_shadow(batch["img"], p=shadow_p)
            return batch

    return FairM0V2Trainer


def make_m4_v2_trainer(
    warmup_freeze_epochs: int = 10,
    max_depth_drop: float = 0.18,
    ramp_end_epoch: int = 45,
    shadow_p: float = 0.30,
    backbone_lr_mult: float = 0.35,
    neck_lr_mult: float = 1.00,
    gate_lr_mult: float = 1.50,
    init_rgb_ckpt: str | None = None,
    depth_encoding: str = DEFAULT_DEPTH_ENCODING,
):
    """Trainer M4_v2 (DualBranchYOLO26Seg vg_sa_gate_v2) 2-tahap + differential LR + 2-way aug."""

    backbone_prefixes = tuple(f"model.{idx}." for idx in range(11))
    depth_gate_prefixes = ("depth_encoder.", "gate_p3.", "gate_p4.", "gate_p5.", "validity_extractor.")

    class M4V2SegTrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            src_weights = init_rgb_ckpt if init_rgb_ckpt else WEIGHTS_PT
            pre = YOLO(src_weights).model
            m_cfg = copy(pre.yaml)
            m_cfg["nc"] = self.data["nc"]
            model = self.set_model_names_for_load(
                DualBranchYOLO26Seg(
                    cfg=m_cfg,
                    nc=self.data["nc"],
                    ch=self.data["channels"],
                    verbose=verbose,
                    fusion_mode="vg_sa_gate_v2",
                    depth_dropout_p=0.0,
                    depth_encoding=depth_encoding,
                )
            )
            if init_rgb_ckpt:
                # Salin persis seluruh backbone + neck + Segment26 (termasuk lebar cv3=80) dari Stage-1 RGB
                # agar pada init gamma=0.0 keluaran M4_v2 100% identik (max diff = 0.0) dengan Stage-1 RGB!
                from copy import deepcopy
                pre_f = pre.float()
                model.model = deepcopy(pre_f.model)
                model.save = deepcopy(pre_f.save)
                model.stride = pre_f.stride.clone()
                model.names = deepcopy(pre_f.names)
                LOGGER.info(
                    f"{colorstr('M4_v2 init:')} Exact Stage-1 RGB module transfer (100% weights, gamma=0) from {src_weights}"
                )
            else:
                model.load(pre)
            return model

        def build_optimizer(self, model, name="auto", lr=0.002, momentum=0.9, decay=5e-4, iterations=1e5):
            """AdamW dengan differential LR:
            - RGB backbone (model.0..10): base_lr * backbone_lr_mult
            - Neck & Head (model.11..23): base_lr * neck_lr_mult
            - DepthEncoderV2 & VGSAGateV2: base_lr * gate_lr_mult
            """
            base_lr = float(self.args.lr0)
            bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)

            buckets: dict[tuple[str, str], list[nn.Parameter]] = {}
            for module_name, module in model.named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    fullname = f"{module_name}.{param_name}" if module_name else param_name
                    if fullname.startswith(backbone_prefixes):
                        tier = "backbone"
                    elif fullname.startswith(depth_gate_prefixes):
                        tier = "depth_gate"
                    else:
                        tier = "neck_head"

                    if "bias" in fullname:
                        kind = "bias"
                    elif isinstance(module, bn_types) or param_name == "gamma" or "logit_scale" in fullname:
                        kind = "no_decay"
                    else:
                        kind = "weight"

                    buckets.setdefault((tier, kind), []).append(param)

            tier_mult = {
                "backbone": backbone_lr_mult,
                "neck_head": neck_lr_mult,
                "depth_gate": gate_lr_mult,
            }
            param_groups = []
            for (tier, kind), params in buckets.items():
                if not params:
                    continue
                group_lr = base_lr * tier_mult[tier]
                wd = decay if kind == "weight" else 0.0
                pg_tag = "bias" if kind == "bias" else ("bn" if kind == "no_decay" else "weight")
                param_groups.append(
                    {
                        "params": params,
                        "lr": group_lr,
                        "betas": (momentum, 0.999),
                        "weight_decay": wd,
                        "param_group": pg_tag,
                        "tier": tier,
                    }
                )

            fused = {"fused": True} if next(model.parameters()).is_cuda else {}
            optimizer = torch.optim.AdamW(param_groups, **fused)
            LOGGER.info(
                f"{colorstr('optimizer M4_v2:')} AdamW differential LR "
                f"(backbone={base_lr * backbone_lr_mult:.5f}, neck/head={base_lr * neck_lr_mult:.5f}, "
                f"depth/gate={base_lr * gate_lr_mult:.5f}, groups={len(param_groups)})"
            )
            return optimizer

        def preprocess_batch(self, batch: dict) -> dict:
            batch = super().preprocess_batch(batch)
            if self.model.training:
                batch["img"] = zero_depth_pad_borders(batch["img"])
                if shadow_p > 0.0:
                    batch["img"] = apply_synthetic_rgb_shadow(batch["img"], p=shadow_p)
            return batch

    def on_epoch_start_hook(trainer: SegmentationTrainer):
        ep = int(trainer.epoch)
        raw_m = unwrap_model(trainer.model)

        # Stage 1 -> Stage 2 unfreeze seluruh cabang RGB yang dibekukan (model.0..10 atau model.0..23)
        if ep == warmup_freeze_epochs and warmup_freeze_epochs > 0:
            unfrozen = 0
            for k, p in trainer.model.named_parameters():
                if k.startswith("model.") and ".dfl" not in k and p.dtype.is_floating_point:
                    if not p.requires_grad:
                        p.requires_grad = True
                        unfrozen += 1
            trainer.freeze_layer_names = [".dfl"]
            LOGGER.info(
                f"{colorstr('bold', 'green', '[M4_v2 Stage 2]')} Epoch {ep + 1}/{trainer.epochs}: "
                f"Unfroze {unfrozen} RGB tensors (differential LR aktif)."
            )

        # Progressive light depth-dropout: 0.0 selama Stage 1 -> ramp linear -> max_depth_drop
        if ep < warmup_freeze_epochs:
            cur_p = 0.0
        elif ramp_end_epoch <= warmup_freeze_epochs:
            cur_p = max_depth_drop
        else:
            frac = min(1.0, max(0.0, (ep - warmup_freeze_epochs) / float(ramp_end_epoch - warmup_freeze_epochs)))
            cur_p = round(max_depth_drop * frac, 4)

        raw_m.depth_dropout_p = cur_p
        if ep in (0, warmup_freeze_epochs, ramp_end_epoch, trainer.epochs - 1) or ep % 20 == 0:
            g3 = float(raw_m.gate_p3.gamma.detach().abs().mean().item())
            g4 = float(raw_m.gate_p4.gamma.detach().abs().mean().item())
            g5 = float(raw_m.gate_p5.gamma.detach().abs().mean().item())
            LOGGER.info(
                f"{colorstr('[M4_v2 Schedule]')} Epoch {ep + 1}/{trainer.epochs} | "
                f"depth_dropout_p={cur_p:.3f} | mean|gamma|=(P3:{g3:.4f}, P4:{g4:.4f}, P5:{g5:.4f})"
            )

    return M4V2SegTrainer, on_epoch_start_hook


def fair_v2_train_args(
    data_yaml: str,
    name: str,
    epochs: int,
    batch: int,
    freeze: int = 0,
    lr0: float = 0.0012,
    lrf: float = 0.01,
    weight_decay: float = 0.001,
    scale: float = 0.25,
    translate: float = 0.08,
) -> dict:
    args = common_train_args(data_yaml, name, epochs, batch)
    args.update(
        {
            "optimizer": "AdamW",
            "lr0": lr0,
            "lrf": lrf,
            "momentum": 0.9,
            "cos_lr": True,
            "weight_decay": weight_decay,
            "warmup_epochs": 3.0,
            "patience": max(epochs, 80),  # Hindari early-stop tak adil
            "scale": scale,
            "translate": translate,
            "cache": False,
            "plots": True,
            "freeze": freeze if freeze > 0 else None,
        }
    )
    return args


def is_run_complete(run_dir: pathlib.Path, epochs: int) -> bool:
    ckpt = run_dir / "weights/best.pt"
    csv_p = run_dir / "results.csv"
    if not (ckpt.exists() and csv_p.exists()):
        return False
    lines = [ln for ln in csv_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return (len(lines) - 1) >= epochs


def train_m0_v2(
    run_name: str,
    epochs: int,
    batch: int,
    shadow_p: float,
    lr0: float = 0.0012,
    lrf: float = 0.01,
    weight_decay: float = 0.001,
    scale: float = 0.25,
    translate: float = 0.08,
    init_rgb_ckpt: str | None = None,
):
    t0 = time.perf_counter()
    print(
        f"\n================ MELATIH M0_v2 ({run_name}, {epochs} epoch, lr0={lr0}, "
        f"scale={scale}, trans={translate}, shadow_p={shadow_p}, "
        f"init={pathlib.Path(init_rgb_ckpt).parent.parent.name if init_rgb_ckpt else 'COCO'}) ================",
        flush=True,
    )
    trainer_cls = make_fair_m0_trainer(shadow_p=shadow_p)
    args = fair_v2_train_args(
        RGB_YAML, run_name, epochs, batch, freeze=0,
        lr0=lr0, lrf=lrf, weight_decay=weight_decay, scale=scale, translate=translate,
    )
    if init_rgb_ckpt:
        args["model"] = init_rgb_ckpt
        args["warmup_bias_lr"] = 0.0
        args["warmup_epochs"] = 1.0
    trainer = trainer_cls(overrides=args)
    trainer.train()
    print(f"[SELESAI] M0_v2 dalam {(time.perf_counter() - t0)/60:.1f} menit.", flush=True)


def train_m4_v2(
    run_name: str,
    epochs: int,
    batch: int,
    warmup_freeze: int,
    max_drop: float,
    ramp_end: int,
    shadow_p: float,
    backbone_lr_mult: float,
    neck_lr_mult: float,
    gate_lr_mult: float,
    lr0: float = 0.0012,
    lrf: float = 0.01,
    weight_decay: float = 0.001,
    scale: float = 0.25,
    translate: float = 0.08,
    init_rgb_ckpt: str | None = None,
    depth_encoding: str = DEFAULT_DEPTH_ENCODING,
):
    t0 = time.perf_counter()
    print(
        f"\n================ MELATIH M4_v2 ({run_name}, {epochs} epoch, lr0={lr0}, "
        f"freeze={warmup_freeze}, drop=0->{max_drop}@{ramp_end}, scale={scale}, shadow_p={shadow_p}, "
        f"depth={depth_encoding}, "
        f"init_rgb={pathlib.Path(init_rgb_ckpt).parent.parent.name if init_rgb_ckpt else 'COCO'}) ================",
        flush=True,
    )
    trainer_cls, hook = make_m4_v2_trainer(
        warmup_freeze_epochs=warmup_freeze,
        max_depth_drop=max_drop,
        ramp_end_epoch=ramp_end,
        shadow_p=shadow_p,
        backbone_lr_mult=backbone_lr_mult,
        neck_lr_mult=neck_lr_mult,
        gate_lr_mult=gate_lr_mult,
        init_rgb_ckpt=init_rgb_ckpt,
        depth_encoding=depth_encoding,
    )
    args = fair_v2_train_args(
        RGBD_YAMLS[depth_encoding], run_name, epochs, batch,
        freeze=(24 if init_rgb_ckpt else 11) if warmup_freeze > 0 else 0,
        lr0=lr0, lrf=lrf, weight_decay=weight_decay, scale=scale, translate=translate,
    )
    if init_rgb_ckpt:
        # Penting: hindari warmup_bias_lr=0.1 yang menghancurkan bias head Stage-1 di iterasi awal!
        args["warmup_bias_lr"] = 0.0
        args["warmup_epochs"] = 1.0
    trainer = trainer_cls(overrides=args)
    trainer.add_callback("on_train_epoch_start", hook)
    trainer.train()
    print(f"[SELESAI] M4_v2 dalam {(time.perf_counter() - t0)/60:.1f} menit.", flush=True)


def load_real_conditions() -> dict[str, str]:
    if not CONDITIONS_CSV.exists():
        return {}
    cond_map = {}
    with CONDITIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if "key" in row and "condition" in row:
                cond_map[row["key"]] = row["condition"]
    return cond_map


def evaluate_models(specs: list[tuple[str, str, pathlib.Path, int]], meta: dict) -> dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records = [r for r in meta["records"] if r["split"] == "test"]
    cond_map = load_real_conditions()

    active = [(k, lbl, p, ch) for k, lbl, p, ch in specs if p.exists()]
    active_keys = [s[0] for s in active]

    val_metrics = {}
    eff = {}
    models = {}
    gamma_stats = {}
    encodings = {}

    for key, label, ckpt, ch in active:
        raw = torch.load(ckpt, map_location=device, weights_only=False)
        m = raw["model"].float().to(device).eval()
        models[key] = m
        encodings[key] = getattr(m, "depth_encoding", "abs_u8") if ch == 4 else None

        yaml_p = RGB_YAML if ch == 3 else RGBD_YAMLS[encodings[key]]
        print(f"[VAL] {key}: {label} ({ckpt.parent.parent.name}, depth={encodings[key]}) ...", flush=True)
        val_metrics[key] = run_ultralytics_val(ckpt, yaml_p, f"{key}_test")

        params, fps = benchmark_fps_and_params(ckpt, ch, device)
        eff[key] = {"params": params, "params_m": round(params / 1e6, 3), "fps": round(fps, 1)}

        if hasattr(m, "gate_p3") and hasattr(m.gate_p3, "gamma"):
            gamma_stats[key] = {}
            for gname in ("gate_p3", "gate_p4", "gate_p5"):
                gmod = getattr(m, gname, None)
                if gmod is not None and hasattr(gmod, "gamma"):
                    g = gmod.gamma.detach().cpu().float()
                    gamma_stats[key][gname] = {
                        "mean_abs": round(float(g.abs().mean().item()), 4),
                        "max_abs": round(float(g.abs().max().item()), 4),
                        "mean": round(float(g.mean().item()), 4),
                    }

    # Evaluasi Pixel-level & strata
    rgb_img_dir = DATA_DIR / "pothrgbd_rgb/images/test"
    lbl_dir = DATA_DIR / "pothrgbd_rgb/labels/test"
    used_encodings = sorted({enc for enc in encodings.values() if enc})

    strata_scores = {
        k: {"all": [], "shadow": [], "high_zero": [], "real_wet": [], "real_dry": []}
        for k in active_keys
    }
    sample_cache = []

    for rec in records:
        img_key = rec["key"]
        gt = rasterize_gt_mask(lbl_dir / f"{img_key}.txt", 480, 640)
        bgr = cv2.imread(str(rgb_img_dir / f"{img_key}.png"), cv2.IMREAD_COLOR)

        t_rgb = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        t_rgbd = {}
        for enc in used_encodings:
            rgbd = cv2.imread(str(DATA_DIR / RGBD_DIRS[enc] / "images/test" / f"{img_key}.png"), cv2.IMREAD_UNCHANGED)
            t_rgbd[enc] = torch.from_numpy(rgbd.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

        preds_clean = {}
        cond = cond_map.get(img_key, "")
        for key, _, _, ch in active:
            inp = t_rgb if ch == 3 else t_rgbd[encodings[key]]
            pred = infer_binary_mask(models[key], inp, conf=0.25)
            preds_clean[key] = pred

            inter = float((pred & gt).sum())
            union = float((pred | gt).sum())
            gt_sum = float(gt.sum())
            pred_sum = float(pred.sum())
            iou = inter / union if union > 0 else 1.0
            dice = 2 * inter / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
            rec_px = inter / gt_sum if gt_sum > 0 else 1.0
            bf1 = boundary_f1(pred, gt, tol_px=3)
            row = {"iou": iou, "dice": dice, "recall_px": rec_px, "bf1": bf1}
            strata_scores[key]["all"].append(row)
            if rec["is_shadow"]:
                strata_scores[key]["shadow"].append(row)
            if rec["is_high_zero"]:
                strata_scores[key]["high_zero"].append(row)
            if cond == "wet":
                strata_scores[key]["real_wet"].append(row)
            elif cond == "dry_lit":
                strata_scores[key]["real_dry"].append(row)

        sample_cache.append((rec, gt, preds_clean, t_rgbd))

    def agg(rows):
        if not rows:
            return {"n": 0, "iou": 0.0, "dice": 0.0, "recall_px": 0.0, "bf1": 0.0}
        return {
            "n": len(rows),
            "iou": round(float(np.mean([r["iou"] for r in rows])), 4),
            "dice": round(float(np.mean([r["dice"] for r in rows])), 4),
            "recall_px": round(float(np.mean([r["recall_px"] for r in rows])), 4),
            "bf1": round(float(np.mean([r["bf1"] for r in rows])), 4),
        }

    pixel_summary = {
        k: {st_name: agg(rows) for st_name, rows in st_dict.items()}
        for k, st_dict in strata_scores.items()
    }

    for k in active_keys:
        eff[k]["iou_per_mparams"] = round((pixel_summary[k]["all"]["iou"] * 100.0) / eff[k]["params_m"], 2)

    # Controlled Wet-Surface Stress Test (identik dengan run_pilot_s4.py & run_ablation_s4.py: seed=123)
    rng = np.random.default_rng(123)
    drop_rates = [0.0, 0.30, 0.60, 0.90]
    rgbd_keys = [s[0] for s in active if s[3] == 4]
    rgb_keys = [s[0] for s in active if s[3] == 3]

    stress_results = {k: {} for k in active_keys}
    stress_wilcoxon = {}

    for rate in drop_rates:
        scores_m = {k: [] for k in active_keys}
        for rec, gt, preds_clean, t_rgbd in sample_cache:
            gt_sum = float(gt.sum())
            if rate == 0.0:
                for k in active_keys:
                    p = preds_clean[k]
                    inter = float((p & gt).sum())
                    union = float((p | gt).sum())
                    scores_m[k].append(
                        {
                            "iou": inter / union if union > 0 else 1.0,
                            "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                        }
                    )
                continue

            for k in rgb_keys:
                p = preds_clean[k]
                inter = float((p & gt).sum())
                union = float((p | gt).sum())
                scores_m[k].append(
                    {
                        "iou": inter / union if union > 0 else 1.0,
                        "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                    }
                )

            t_corr = {}
            spike_mask = torch.from_numpy((rng.random((480, 640)) < rate * 0.45).astype(np.float32)).to(device)
            spike_vals = torch.from_numpy(rng.uniform(0.15, 1.0, (480, 640)).astype(np.float32)).to(device)
            zero_mask = torch.from_numpy((rng.random((480, 640)) >= rate * 0.45).astype(np.float32)).to(device)
            ys, xs = np.where(gt > 0)
            if len(ys) > 0:
                y1, y2 = int(ys.min()), int(ys.max())
                x1, x2 = int(xs.min()), int(xs.max())
                cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
                bh = max(8, int((y2 - y1) * np.sqrt(rate) * 0.8))
                bw = max(8, int((x2 - x1) * np.sqrt(rate) * 0.8))
                zero_mask[
                    max(0, cy - bh // 2) : min(480, cy + bh // 2),
                    max(0, cx - bw // 2) : min(640, cx + bw // 2),
                ] = 0.0
            for enc, t_clean in t_rgbd.items():
                t_corr[enc] = t_clean.clone()
                d_new = t_corr[enc][0, 3] * (1.0 - spike_mask) + spike_vals * spike_mask
                t_corr[enc][0, 3] = d_new * zero_mask

            for k in rgbd_keys:
                pm = infer_binary_mask(models[k], t_corr[encodings[k]], conf=0.25)
                inter = float((pm & gt).sum())
                union = float((pm | gt).sum())
                scores_m[k].append(
                    {
                        "iou": inter / union if union > 0 else 1.0,
                        "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                    }
                )

        r_key = str(int(rate * 100))
        for k in active_keys:
            stress_results[k][r_key] = {
                "iou": round(float(np.mean([s["iou"] for s in scores_m[k]])), 4),
                "recall_px": round(float(np.mean([s["recall_px"] for s in scores_m[k]])), 4),
            }

        if "M4_v2" in scores_m:
            w_dict = {}
            for base_k in ("M0_v2", "M0_old", "M4_old", "M4_dd_old"):
                if base_k not in scores_m:
                    continue
                d_iou = np.array([a["iou"] - b["iou"] for a, b in zip(scores_m["M4_v2"], scores_m[base_k])])
                d_rec = np.array([a["recall_px"] - b["recall_px"] for a, b in zip(scores_m["M4_v2"], scores_m[base_k])])
                p_iou = float(st.wilcoxon(d_iou, alternative="greater").pvalue) if np.any(d_iou != 0) else 1.0
                p_rec = float(st.wilcoxon(d_rec, alternative="greater").pvalue) if np.any(d_rec != 0) else 1.0
                w_dict[f"M4_v2_gt_{base_k}"] = {"p_iou": p_iou, "p_recall": p_rec}
            stress_wilcoxon[r_key] = w_dict

    return {
        "models_order": active_keys,
        "labels": {s[0]: s[1] for s in active},
        "val_metrics_test": val_metrics,
        "pixel_summary_test": pixel_summary,
        "stress_test": stress_results,
        "stress_wilcoxon": stress_wilcoxon,
        "efficiency": eff,
        "gamma_stats": gamma_stats,
        "depth_encodings": encodings,
    }


def make_comparison_figure(res: dict, out_path: pathlib.Path):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Segoe UI"

    keys = [k for k in ("M0_old", "M4_old", "M4_dd_old", "M0_v2", "M4_v2") if k in res["val_metrics_test"]]
    colors = {
        "M0_old": "#A1A1AA",
        "M4_old": "#D97706",
        "M4_dd_old": "#C2410C",
        "M0_v2": "#3F3F46",
        "M4_v2": "#6B1D14",
    }
    short = {
        "M0_old": "M0 (30e)",
        "M4_old": "M4 lama (30e)",
        "M4_dd_old": "M4+DD (30e)",
        "M0_v2": "M0_v2 (adil)",
        "M4_v2": "M4_v2 (usulan)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)

    # Panel A: Main metrics bar chart
    metric_labels = ["mAP50", "mAP50-95", "Pixel IoU", "Pixel Dice", "Recall", "Shadow IoU"]
    x = np.arange(len(metric_labels))
    w = 0.78 / max(1, len(keys))
    for idx, k in enumerate(keys):
        v = res["val_metrics_test"][k]
        p = res["pixel_summary_test"][k]
        vals = [
            v["mask_mAP50"] * 100,
            v["mask_mAP50_95"] * 100,
            p["all"]["iou"] * 100,
            p["all"]["dice"] * 100,
            p["all"]["recall_px"] * 100,
            p["shadow"]["iou"] * 100,
        ]
        offs = (idx - (len(keys) - 1) / 2.0) * w
        bars = axes[0].bar(x + offs, vals, w, label=short[k], color=colors[k])
        if k in ("M0_v2", "M4_v2"):
            for bar in bars:
                h = bar.get_height()
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.6,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=colors[k],
                )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels, fontsize=8.8)
    axes[0].set_ylim(55, 104)
    axes[0].set_ylabel("Skor (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("A. Perbandingan Metrik Utama Test Set (n=147)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Wet-Surface Stress Test IoU curve (0% - 90%)
    rates = [0, 30, 60, 90]
    styles = {
        "M0_old": ":o",
        "M4_old": "-^",
        "M4_dd_old": "-s",
        "M0_v2": "--o",
        "M4_v2": "-*",
    }
    for k in keys:
        ys = [res["stress_test"][k][str(r)]["iou"] * 100 for r in rates]
        lw = 2.8 if k == "M4_v2" else (2.1 if k == "M0_v2" else 1.7)
        ms = 9 if k == "M4_v2" else 5.5
        axes[1].plot(rates, ys, styles[k], color=colors[k], linewidth=lw, markersize=ms, label=short[k])
        if k in ("M0_v2", "M4_v2", "M4_old"):
            axes[1].annotate(
                f"{ys[-1]:.1f}%",
                (90, ys[-1]),
                textcoords="offset points",
                xytext=(5, 0),
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=colors[k],
            )
    axes[1].set_xticks(rates)
    axes[1].set_xticklabels([f"{r}%" for r in rates])
    axes[1].set_xlim(-4, 104)
    axes[1].set_xlabel("Intensitas Korupsi Basah: Zero-Depth + Flying Pixels (%)", fontsize=9.2, fontweight="bold")
    axes[1].set_ylabel("Pixel IoU (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Ketahanan Wet-Surface Stress Test (0%–90%)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(keys), frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--warmup-freeze", type=int, default=8)
    parser.add_argument("--max-drop", type=float, default=0.16)
    parser.add_argument("--ramp-end", type=int, default=45)
    parser.add_argument("--shadow-p", type=float, default=0.25)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.70)
    parser.add_argument("--neck-lr-mult", type=float, default=1.00)
    parser.add_argument("--gate-lr-mult", type=float, default=1.80)
    parser.add_argument("--lr0", type=float, default=0.0012)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--translate", type=float, default=0.08)
    parser.add_argument("--m0-ref-run", type=str, default="", help="Nama run M0_v2 referensi yang sudah selesai (untuk perbandingan)")
    parser.add_argument("--init-rgb-ckpt", type=str, default="", help="Path ckpt RGB Stage-1 untuk warm-start M4_v2")
    parser.add_argument("--tag", type=str, default="e80b", help="Suffix nama folder run agar tak menimpa run lama")
    parser.add_argument("--only", type=str, default="", help="Latih salah satu: M0_v2 atau M4_v2")
    parser.add_argument("--depth-encoding", choices=DEPTH_ENCODINGS, default=DEFAULT_DEPTH_ENCODING,
                        help="Kanal depth M4_v2: plane_residual_u8 (default, pothrgbd_rgbd_plane) atau abs_u8 (data lama); "
                             "run & metrik plane diberi akhiran _plane")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    suffix = RUN_SUFFIX[args.depth_encoding]
    m0_run = args.m0_ref_run if args.m0_ref_run else f"M0_rgb_v2_{args.tag}"
    m4_run = f"M4_v2_vg_sa_gate_{args.tag}{suffix}"

    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else {"M0_v2", "M4_v2"}

    if not args.skip_train:
        if len(only_set) == 1:
            target = next(iter(only_set))
            if target == "M0_v2":
                if args.force or not is_run_complete(RUNS_DIR / m0_run, args.epochs):
                    train_m0_v2(
                        m0_run, args.epochs, args.batch, args.shadow_p,
                        lr0=args.lr0, lrf=args.lrf, weight_decay=args.weight_decay,
                        scale=args.scale, translate=args.translate,
                        init_rgb_ckpt=args.init_rgb_ckpt or None,
                    )
                else:
                    print(f"[SKIP] {m0_run} sudah selesai {args.epochs} epoch.")
            elif target == "M4_v2":
                if args.force or not is_run_complete(RUNS_DIR / m4_run, args.epochs):
                    train_m4_v2(
                        m4_run,
                        args.epochs,
                        args.batch,
                        args.warmup_freeze,
                        args.max_drop,
                        args.ramp_end,
                        args.shadow_p,
                        args.backbone_lr_mult,
                        args.neck_lr_mult,
                        args.gate_lr_mult,
                        lr0=args.lr0,
                        lrf=args.lrf,
                        weight_decay=args.weight_decay,
                        scale=args.scale,
                        translate=args.translate,
                        init_rgb_ckpt=args.init_rgb_ckpt or None,
                        depth_encoding=args.depth_encoding,
                    )
                else:
                    print(f"[SKIP] {m4_run} sudah selesai {args.epochs} epoch.")
            else:
                raise ValueError(f"Model tidak dikenal: {target}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            # Jalankan subprocess bersih per model agar VRAM/RAM 100% bebas fragmentasi
            for target in ("M0_v2", "M4_v2"):
                if target not in only_set:
                    continue
                run_dir = RUNS_DIR / (m0_run if target == "M0_v2" else m4_run)
                if not args.force and is_run_complete(run_dir, args.epochs):
                    print(f"[SKIP] {run_dir.name} sudah selesai {args.epochs} epoch.", flush=True)
                    continue
                cmd = [
                    sys.executable,
                    str(pathlib.Path(__file__).resolve()),
                    "--epochs", str(args.epochs),
                    "--batch", str(args.batch),
                    "--warmup-freeze", str(args.warmup_freeze),
                    "--max-drop", str(args.max_drop),
                    "--ramp-end", str(args.ramp_end),
                    "--shadow-p", str(args.shadow_p),
                    "--backbone-lr-mult", str(args.backbone_lr_mult),
                    "--neck-lr-mult", str(args.neck_lr_mult),
                    "--gate-lr-mult", str(args.gate_lr_mult),
                    "--lr0", str(args.lr0),
                    "--lrf", str(args.lrf),
                    "--weight-decay", str(args.weight_decay),
                    "--scale", str(args.scale),
                    "--translate", str(args.translate),
                    "--tag", args.tag,
                    "--only", target,
                    "--depth-encoding", args.depth_encoding,
                    "--no-eval",
                ]
                if args.m0_ref_run:
                    cmd.extend(["--m0-ref-run", args.m0_ref_run])
                if args.init_rgb_ckpt:
                    cmd.extend(["--init-rgb-ckpt", args.init_rgb_ckpt])
                if args.force:
                    cmd.append("--force")
                subprocess.run(cmd, check=True)

    if args.no_eval:
        return

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    specs = [
        ("M0_old", "M0 RGB-Only (30e lama)", RUNS_DIR / "M0_rgb_only/weights/best.pt", 3),
        ("M4_old", "M4 VG-SA-Gate (30e lama)", RUNS_DIR / "M4_vg_sa_gate/weights/best.pt", 4),
        ("M4_dd_old", "M4+DD (30e lama)", RUNS_DIR / "M4_dd_vg_sa_gate/weights/best.pt", 4),
        ("M0_v2", f"M0_v2 RGB-Only ({args.epochs}e adil)", RUNS_DIR / f"{m0_run}/weights/best.pt", 3),
        ("M4_v2", f"M4_v2 VG-SA-Gate v2 ({args.epochs}e)", RUNS_DIR / f"{m4_run}/weights/best.pt", 4),
    ]
    res = evaluate_models(specs, meta)
    res["config"] = {
        "epochs": args.epochs,
        "batch": args.batch,
        "warmup_freeze": args.warmup_freeze,
        "max_drop": args.max_drop,
        "ramp_end": args.ramp_end,
        "shadow_p": args.shadow_p,
        "backbone_lr_mult": args.backbone_lr_mult,
        "gate_lr_mult": args.gate_lr_mult,
        "depth_encoding": args.depth_encoding,
        "m0_run": m0_run,
        "m4_run": m4_run,
    }

    out_json = METRICS_DIR / f"m4_v2_tuning_{args.tag}{suffix}.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    fig_path = FIG_DIR / f"m4_v2_comparison_{args.tag}{suffix}.png"
    make_comparison_figure(res, fig_path)

    print(f"\n=== HASIL TUNING TERSIMPAN DI: {out_json} ===", flush=True)
    header = (
        f"{'Model':10s} | {'mAP50':>6s} | {'mAP50-95':>8s} | {'IoU':>6s} | {'Dice':>6s} | "
        f"{'Rec':>6s} | {'ShadIoU':>7s} | {'W30':>6s} | {'W60':>6s} | {'W90':>6s} | {'FPS':>5s}"
    )
    print(header)
    print("-" * len(header))
    for k in res["models_order"]:
        v = res["val_metrics_test"][k]
        p = res["pixel_summary_test"][k]
        s = res["stress_test"][k]
        e = res["efficiency"][k]
        print(
            f"{k:10s} | {v['mask_mAP50']*100:6.2f} | {v['mask_mAP50_95']*100:8.2f} | "
            f"{p['all']['iou']*100:6.2f} | {p['all']['dice']*100:6.2f} | {p['all']['recall_px']*100:6.2f} | "
            f"{p['shadow']['iou']*100:7.2f} | {s['30']['iou']*100:6.2f} | "
            f"{s['60']['iou']*100:6.2f} | {s['90']['iou']*100:6.2f} | {e['fps']:5.1f}",
            flush=True,
        )
    if res["gamma_stats"]:
        print("\n=== LEARNED GAMMA STATS (M4_v2) ===")
        print(json.dumps(res["gamma_stats"], indent=2))


if __name__ == "__main__":
    main()
