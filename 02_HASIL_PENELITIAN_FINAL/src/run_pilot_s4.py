"""Eksperimen Pilot (Pra-Penelitian) Topik S4 pada Dataset PothRGBD.

Membandingkan secara adil (protokol, split, epoch, dan augmentasi identik):
- M0: YOLO26n-seg RGB-Only (3 kanal)
- M1: YOLO26n-seg Early Fusion (4 kanal: RGB + Depth)
- M4: YOLO26n-seg Dual-Branch + VG-SA-Gate pada P3-P5 (4 kanal + M_valid)

Mencakup:
1. Pelatihan & evaluasi resmi Ultralytics pada split test (n=147).
2. Evaluasi pixel-level & batas (IoU, Dice, Recall, Boundary F1) secara keseluruhan
   serta terstratifikasi (kandidat bayangan & zero-depth tinggi).
3. Depth-Dropout Stress Test (simulasi permukaan basah / zero-depth 0%, 30%, 60%, 90%).
4. Pengukuran Params & FPS (batch=1, RTX 2060 SUPER).
5. Pembuatan 3 grafik resolusi tinggi + gambar visualisasi kualitatif & heatmap gerbang.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from copy import copy

SRC_DIR = pathlib.Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer, SegmentationValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import nms
from ultralytics.utils.ops import process_mask

from dataset_paths import DATA_DIR
from vg_sa_gate_model import DualBranchYOLO26Seg

ROOT = SRC_DIR.parents[1]
WEIGHTS_PT = (DATA_DIR / "weights/yolo26n-seg.pt").as_posix()
RGB_YAML = (DATA_DIR / "pothrgbd_rgb/data.yaml").as_posix()
RGBD_YAML = (DATA_DIR / "pothrgbd_rgbd/data.yaml").as_posix()
# Folder RGB-D per encoding kanal depth (lihat depth_plane.py); checkpoint menyimpan encoding-nya sendiri.
RGBD_DIRS = {"abs_u8": "pothrgbd_rgbd", "plane_residual_u8": "pothrgbd_rgbd_plane"}
RGBD_YAMLS = {enc: (DATA_DIR / folder / "data.yaml").as_posix() for enc, folder in RGBD_DIRS.items()}
DEFAULT_DEPTH_ENCODING = "plane_residual_u8"
RUN_SUFFIX = {"abs_u8": "", "plane_residual_u8": "_plane"}
META_PATH = DATA_DIR / "pothrgbd_meta.json"
OUT_DIR = ROOT / "02_HASIL_PENELITIAN_FINAL"
RUNS_DIR = OUT_DIR / "runs"
FIG_DIR = OUT_DIR / "figures"
METRICS_DIR = OUT_DIR / "metrics"


class EarlyFusionSegTrainer(SegmentationTrainer):
    """Trainer YOLO26n-seg 4-kanal Early Fusion dengan transfer bobot stem RGB."""

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        pre = YOLO(WEIGHTS_PT).model
        m_cfg = copy(pre.yaml)
        m_cfg["nc"] = self.data["nc"]
        m_cfg["ch"] = self.data["channels"]
        model = self.set_model_names_for_load(
            SegmentationModel(m_cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        )
        model.load(pre)
        # Inisialisasi layer conv pertama: salin RGB 3-kanal + rata-rata untuk kanal Depth ke-4
        with torch.no_grad():
            w_pre = pre.model[0].conv.weight
            model.model[0].conv.weight[:, :3].copy_(w_pre)
            model.model[0].conv.weight[:, 3:4].copy_(w_pre.mean(dim=1, keepdim=True))
            if hasattr(pre.model[0], "bn") and hasattr(model.model[0], "bn"):
                model.model[0].bn.load_state_dict(pre.model[0].bn.state_dict())
        return model


class VGSASegTrainer(SegmentationTrainer):
    """Trainer YOLO26n-seg Dual-Branch Asimetris + VG-SA-Gate (P3-P5)."""

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        pre = YOLO(WEIGHTS_PT).model
        m_cfg = copy(pre.yaml)
        m_cfg["nc"] = self.data["nc"]
        model = self.set_model_names_for_load(
            DualBranchYOLO26Seg(cfg=m_cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        )
        model.load(pre)
        return model


def common_train_args(data_yaml: str, name: str, epochs: int, batch: int) -> dict:
    return {
        "model": WEIGHTS_PT,
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch,
        "imgsz": 640,
        "rect": True,
        "cache": "disk",
        "workers": 0,
        "device": 0 if torch.cuda.is_available() else "cpu",
        "seed": 42,
        "deterministic": True,
        "patience": max(15, epochs),
        "project": RUNS_DIR.as_posix(),
        "name": name,
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
        "plots": True,
        # Augmentasi identik bebas artefak padding border 114 di kanal depth
        "mosaic": 0.0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.1,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "bgr": 0.0,
    }


def train_models(epochs: int, batch: int, skip_train: bool = False, reuse_m0: bool = False) -> dict[str, pathlib.Path]:
    ckpts = {
        "M0": RUNS_DIR / "M0_rgb_only/weights/best.pt",
        "M1": RUNS_DIR / "M1_early_fusion/weights/best.pt",
        "M4": RUNS_DIR / "M4_vg_sa_gate/weights/best.pt",
    }
    if skip_train and all(p.exists() for p in ckpts.values()):
        print("[SKIP TRAIN] Memakai checkpoint yang sudah ada.")
        return ckpts

    if reuse_m0 and ckpts["M0"].exists():
        print("\n=== [1/3] Reuse M0: YOLO26n-seg RGB-Only (sudah terlatih 30 epoch) ===")
    else:
        print("\n=== [1/3] Melatih M0: YOLO26n-seg RGB-Only ===")
        m0 = YOLO(WEIGHTS_PT)
        args0 = common_train_args(RGB_YAML, "M0_rgb_only", epochs, batch)
        args0.pop("model")
        m0.train(**args0)

    print("\n=== [2/3] Melatih M1: YOLO26n-seg Early Fusion (4-ch) ===")
    t1 = EarlyFusionSegTrainer(overrides=common_train_args(RGBD_YAML, "M1_early_fusion", epochs, batch))
    t1.train()

    print("\n=== [3/3] Melatih M4: YOLO26n-seg + VG-SA-Gate (P3-P5) ===")
    t4 = VGSASegTrainer(overrides=common_train_args(RGBD_YAML, "M4_vg_sa_gate", epochs, batch))
    t4.train()

    return ckpts


def rasterize_gt_mask(label_path: pathlib.Path, h: int = 480, w: int = 640) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return mask
    for line in txt.splitlines():
        parts = [float(v) for v in line.split()[1:]]
        if len(parts) >= 6:
            pts = np.array(parts, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask


def boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, tol_px: int = 3) -> float:
    if pred_bin.sum() == 0 and gt_bin.sum() == 0:
        return 1.0
    if pred_bin.sum() == 0 or gt_bin.sum() == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pred_b = (pred_bin ^ cv2.erode(pred_bin, k)).astype(np.uint8)
    gt_b = (gt_bin ^ cv2.erode(gt_bin, k)).astype(np.uint8)
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    gt_dil = cv2.dilate(gt_b, dk)
    pred_dil = cv2.dilate(pred_b, dk)
    prec = (pred_b & gt_dil).sum() / (pred_b.sum() + 1e-9)
    rec = (gt_b & pred_dil).sum() / (gt_b.sum() + 1e-9)
    return float(2 * prec * rec / (prec + rec + 1e-9))


def infer_binary_mask(model: torch.nn.Module, img_tensor: torch.Tensor, conf: float = 0.25) -> np.ndarray:
    """Jalankan inferensi SegmentationModel/DualBranchYOLO26Seg dan gabung instance mask -> biner HxW."""
    h, w = img_tensor.shape[2], img_tensor.shape[3]
    with torch.no_grad():
        preds = model(img_tensor)
    proto = preds[0][1] if isinstance(preds[0], (list, tuple)) else preds[1]
    pred_det = preds[0]
    dets = nms.non_max_suppression(
        pred_det,
        conf_thres=conf,
        iou_thres=0.7,
        nc=1,
        end2end=getattr(model, "end2end", False),
    )[0]
    if dets is None or len(dets) == 0:
        return np.zeros((h, w), dtype=np.uint8)

    masks = process_mask(proto[0], dets[:, 6:], dets[:, :4], (h, w), upsample=True)
    merged = (masks.sum(dim=0) > 0).cpu().numpy().astype(np.uint8)
    return merged


def run_ultralytics_val(ckpt: pathlib.Path, yaml_path: str, name: str) -> dict:
    ym = YOLO(ckpt.as_posix())
    res = ym.val(
        data=yaml_path,
        split="test",
        imgsz=640,
        rect=True,
        batch=16,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        plots=False,
        save_json=False,
        project=(METRICS_DIR / "val_logs").as_posix(),
        name=name,
        exist_ok=True,
    )
    metrics = res.results_dict
    return {
        "box_mAP50": float(metrics.get("metrics/mAP50(B)", 0.0)),
        "box_mAP50_95": float(metrics.get("metrics/mAP50-95(B)", 0.0)),
        "mask_P": float(metrics.get("metrics/precision(M)", 0.0)),
        "mask_R": float(metrics.get("metrics/recall(M)", 0.0)),
        "mask_mAP50": float(metrics.get("metrics/mAP50(M)", 0.0)),
        "mask_mAP50_95": float(metrics.get("metrics/mAP50-95(M)", 0.0)),
    }


def benchmark_fps_and_params(ckpt: pathlib.Path, channels: int, device: torch.device) -> tuple[int, float]:
    raw_ckpt = torch.load(ckpt, map_location=device, weights_only=False)
    m = raw_ckpt["model"].float().to(device).eval()
    params = sum(p.numel() for p in m.parameters())
    dummy = torch.rand(1, channels, 480, 640, device=device)
    for _ in range(15):
        with torch.no_grad():
            _ = m(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 80
    for _ in range(iters):
        with torch.no_grad():
            _ = m(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = iters / dt
    return params, float(fps)


def evaluate_pixel_and_stress(ckpts: dict[str, pathlib.Path], meta: dict) -> dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records = [r for r in meta["records"] if r["split"] == "test"]

    # Muat model mentah (tanpa AutoBackend wrapper agar kita bisa akses last_weights VG-SA-Gate!)
    models = {}
    for k, path in ckpts.items():
        ckpt = torch.load(path, map_location=device, weights_only=False)
        m = ckpt["model"].float().to(device).eval()
        models[k] = m

    rgb_img_dir = DATA_DIR / "pothrgbd_rgb/images/test"
    rgbd_img_dir = DATA_DIR / "pothrgbd_rgbd/images/test"
    lbl_dir = DATA_DIR / "pothrgbd_rgb/labels/test"

    # 1. Evaluasi per citra + per strata pada test set bersih
    strata_scores = {mkey: {"all": [], "shadow": [], "high_zero": []} for mkey in models}
    sample_cache = []

    for rec in records:
        key = rec["key"]
        gt = rasterize_gt_mask(lbl_dir / f"{key}.txt", 480, 640)
        bgr = cv2.imread(str(rgb_img_dir / f"{key}.png"), cv2.IMREAD_COLOR)
        rgbd = cv2.imread(str(rgbd_img_dir / f"{key}.png"), cv2.IMREAD_UNCHANGED)

        t_rgb = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        # File PNG di pothrgbd_rgbd sudah berurutan [R, G, B, D_u8]
        t_rgbd = torch.from_numpy(rgbd.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

        preds_per_model = {}
        for mkey, mod in models.items():
            inp = t_rgb if mkey == "M0" else t_rgbd
            pred = infer_binary_mask(mod, inp, conf=0.25)
            preds_per_model[mkey] = pred

            inter = float((pred & gt).sum())
            union = float((pred | gt).sum())
            gt_sum = float(gt.sum())
            pred_sum = float(pred.sum())
            iou = inter / union if union > 0 else 1.0
            dice = 2 * inter / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
            rec_px = inter / gt_sum if gt_sum > 0 else 1.0
            bf1 = boundary_f1(pred, gt, tol_px=3)
            row = {"iou": iou, "dice": dice, "recall_px": rec_px, "bf1": bf1}
            strata_scores[mkey]["all"].append(row)
            if rec["is_shadow"]:
                strata_scores[mkey]["shadow"].append(row)
            if rec["is_high_zero"]:
                strata_scores[mkey]["high_zero"].append(row)

        sample_cache.append((rec, bgr, rgbd, gt, preds_per_model, t_rgb, t_rgbd))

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
        mkey: {st: agg(rows) for st, rows in st_dict.items()}
        for mkey, st_dict in strata_scores.items()
    }

    # 2. Controlled Wet-Surface Stress Test (kombinasi Zero-Depth + Flying Pixels spikes di kanal depth)
    rng = np.random.default_rng(123)
    drop_rates = [0.0, 0.30, 0.60, 0.90]
    stress_results = {mkey: {} for mkey in ("M0", "M1", "M4")}
    stress_wilcoxon = {}
    for rate in drop_rates:
        scores_m = {"M0": [], "M1": [], "M4": []}
        for rec, bgr, rgbd, gt, preds_clean, t_rgb, t_rgbd in sample_cache:
            if rate == 0.0:
                for mkey in ("M0", "M1", "M4"):
                    p = preds_clean[mkey]
                    inter = float((p & gt).sum())
                    union = float((p | gt).sum())
                    gt_sum = float(gt.sum())
                    scores_m[mkey].append({
                        "iou": inter / union if union > 0 else 1.0,
                        "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                    })
                continue

            # M0 tidak terpengaruh depth
            p0 = preds_clean["M0"]
            inter0 = float((p0 & gt).sum())
            union0 = float((p0 | gt).sum())
            scores_m["M0"].append({
                "iou": inter0 / union0 if union0 > 0 else 1.0,
                "recall_px": inter0 / float(gt.sum()) if gt.sum() > 0 else 1.0,
            })

            # Simulasi permukaan basah stereo luar ruang (Rossi et al., 2025):
            # kombinasi flying-pixels spikes (sigma_loc tinggi) + zero-depth di area genangan lubang
            t_corr = t_rgbd.clone()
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
                zero_mask[max(0, cy - bh // 2):min(480, cy + bh // 2), max(0, cx - bw // 2):min(640, cx + bw // 2)] = 0.0
            d_new = t_corr[0, 3] * (1.0 - spike_mask) + spike_vals * spike_mask
            t_corr[0, 3] = d_new * zero_mask

            for mkey in ("M1", "M4"):
                pm = infer_binary_mask(models[mkey], t_corr, conf=0.25)
                inter = float((pm & gt).sum())
                union = float((pm | gt).sum())
                scores_m[mkey].append({
                    "iou": inter / union if union > 0 else 1.0,
                    "recall_px": inter / float(gt.sum()) if gt.sum() > 0 else 1.0,
                })

        r_key = str(int(rate * 100))
        for mkey in ("M0", "M1", "M4"):
            stress_results[mkey][r_key] = {
                "iou": round(float(np.mean([s["iou"] for s in scores_m[mkey]])), 4),
                "recall_px": round(float(np.mean([s["recall_px"] for s in scores_m[mkey]])), 4),
            }
        if rate > 0:
            w_iou = st.wilcoxon(
                [s["iou"] for s in scores_m["M4"]],
                [s["iou"] for s in scores_m["M1"]],
                alternative="greater",
            )
            w_rec = st.wilcoxon(
                [s["recall_px"] for s in scores_m["M4"]],
                [s["recall_px"] for s in scores_m["M1"]],
                alternative="greater",
            )
            stress_wilcoxon[r_key] = {
                "p_iou_M4_gt_M1": float(w_iou.pvalue),
                "p_recall_M4_gt_M1": float(w_rec.pvalue),
            }

    return {
        "pixel_summary": pixel_summary,
        "stress_results": stress_results,
        "stress_wilcoxon": stress_wilcoxon,
        "sample_cache": sample_cache,
        "models": models,
    }


def make_figures(val_metrics: dict, pixel_summary: dict, stress_results: dict,
                 sample_cache: list, models: dict):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Segoe UI"
    plt.rcParams["axes.edgecolor"] = "#D4D4D8"
    plt.rcParams["axes.linewidth"] = 0.8

    c_m0 = "#71717A"  # Slate gray
    c_m1 = "#C2410C"  # Terracotta
    c_m4 = "#6B1D14"  # Deep Burgundy

    # ---------------- FIG 1: METRIK UTAMA & SUBSET ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # Panel A: Test set keseluruhan (Ultralytics + Pixel IoU/Dice)
    labels_a = ["Mask mAP50", "Mask mAP50-95", "Mask Recall", "Pixel IoU", "Pixel Dice"]
    v_m0 = [val_metrics["M0"]["mask_mAP50"], val_metrics["M0"]["mask_mAP50_95"], val_metrics["M0"]["mask_R"],
            pixel_summary["M0"]["all"]["iou"], pixel_summary["M0"]["all"]["dice"]]
    v_m1 = [val_metrics["M1"]["mask_mAP50"], val_metrics["M1"]["mask_mAP50_95"], val_metrics["M1"]["mask_R"],
            pixel_summary["M1"]["all"]["iou"], pixel_summary["M1"]["all"]["dice"]]
    v_m4 = [val_metrics["M4"]["mask_mAP50"], val_metrics["M4"]["mask_mAP50_95"], val_metrics["M4"]["mask_R"],
            pixel_summary["M4"]["all"]["iou"], pixel_summary["M4"]["all"]["dice"]]

    x = np.arange(len(labels_a))
    w = 0.25
    b0 = axes[0].bar(x - w, [v * 100 for v in v_m0], w, label="YOLO26n-seg (RGB-Only)", color=c_m0)
    b1 = axes[0].bar(x, [v * 100 for v in v_m1], w, label="Early Fusion (4-ch)", color=c_m1)
    b4 = axes[0].bar(x + w, [v * 100 for v in v_m4], w, label="+ VG-SA-Gate (Usulan)", color=c_m4)

    for bars in (b0, b1, b4):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=7.5, color="#18181B", fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_a, fontsize=9)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Skor (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("A. Evaluasi Test Set PothRGBD (n = 147)", fontsize=11, fontweight="bold", color="#18181B", pad=10)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Perbandingan Pixel IoU per Strata Kondisi (Semua vs. Bayangan vs. Zero-Depth Tinggi)
    strata_labels = [
        f"Semua Test\n(n={pixel_summary['M0']['all']['n']})",
        f"Bayangan / Gelap\n(n={pixel_summary['M0']['shadow']['n']})",
        f"Zero-Depth ≥12%\n(n={pixel_summary['M0']['high_zero']['n']})",
    ]
    s_keys = ["all", "shadow", "high_zero"]
    x2 = np.arange(len(strata_labels))
    s0 = [pixel_summary["M0"][k]["iou"] * 100 for k in s_keys]
    s1 = [pixel_summary["M1"][k]["iou"] * 100 for k in s_keys]
    s4 = [pixel_summary["M4"][k]["iou"] * 100 for k in s_keys]

    sb0 = axes[1].bar(x2 - w, s0, w, label="RGB-Only", color=c_m0)
    sb1 = axes[1].bar(x2, s1, w, label="Early Fusion", color=c_m1)
    sb4 = axes[1].bar(x2 + w, s4, w, label="VG-SA-Gate (Usulan)", color=c_m4)

    for bars in (sb0, sb1, sb4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=8, color="#18181B", fontweight="bold")

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(strata_labels, fontsize=9)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Pixel IoU (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Evaluasi Terstratifikasi Kondisi Ekstrem (IoU)", fontsize=11, fontweight="bold", color="#18181B", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "pilot_fig1_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIG 2: DEPTH-DROPOUT + FLYING PIXELS STRESS TEST ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)
    rates_x = [0, 30, 60, 90]
    for ax, metric, ylabel, title in [
        (axes[0], "iou", "Pixel IoU (%)", "A. Ketahanan IoU (Zero-Depth + Flying Pixels)"),
        (axes[1], "recall_px", "Pixel Recall (%)", "B. Ketahanan Recall (Zero-Depth + Flying Pixels)"),
    ]:
        y0 = [stress_results["M0"][str(r)][metric] * 100 for r in rates_x]
        y1 = [stress_results["M1"][str(r)][metric] * 100 for r in rates_x]
        y4 = [stress_results["M4"][str(r)][metric] * 100 for r in rates_x]

        ax.plot(rates_x, y0, "--o", color=c_m0, linewidth=2.0, markersize=6, label="YOLO26n-seg (RGB-Only)")
        ax.plot(rates_x, y1, "-s", color=c_m1, linewidth=2.2, markersize=6, label="Early Fusion (4-ch)")
        ax.plot(rates_x, y4, "-^", color=c_m4, linewidth=2.5, markersize=7, label="+ VG-SA-Gate (Usulan)")

        ax.annotate(f"RGB Ref: {y0[0]:.1f}%", (90, y0[0]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, fontweight="bold", color=c_m0)
        for rx, v1, v4, v0 in zip(rates_x, y1, y4, y0):
            # Seluruh titik M4 >= M1: jika M4 >= M0 taruh di atas; jika M4 < M0 taruh di bawah titik M4 agar tak menimpa garis M0
            off4 = 8 if v4 >= v0 else -13
            off1 = -14
            ax.annotate(f"{v4:.1f}%", (rx, v4), textcoords="offset points", xytext=(0, off4),
                        ha="center", fontsize=8, fontweight="bold", color=c_m4)
            ax.annotate(f"{v1:.1f}%", (rx, v1), textcoords="offset points", xytext=(0, off1),
                        ha="center", fontsize=8, fontweight="bold", color=c_m1)

        ax.set_xticks(rates_x)
        ax.set_xticklabels([f"{r}%" for r in rates_x])
        ax.set_xlabel("Intensitas Korupsi Basah: Zero-Depth + Flying Pixels (%)", fontsize=9.2, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ymin = max(0, min(y1 + y4 + y0) - 3.5)
        ymax = min(102, max(y1 + y4 + y0) + 3.2)
        ax.set_ylim(ymin, ymax)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#18181B", pad=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles2, labels2 = axes[0].get_legend_handles_labels()
    fig.legend(handles2, labels2, loc="upper center", ncol=3, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIG_DIR / "pilot_fig2_stress_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIG 3: VISUALISASI KUALITATIF & HEATMAP GERBANG ----------------
    # Pilih 3 contoh test representatif: (1) Bayangan terkuat, (2) Zero-depth tertinggi, (3) Normal/jelas
    shadow_cands = sorted(sample_cache, key=lambda x: x[0]["dark_pct"], reverse=True)
    zhigh_cands = sorted(sample_cache, key=lambda x: x[0]["zero_depth_pct"], reverse=True)
    normal_cands = [x for x in sample_cache if x[0]["dark_pct"] < 5.0 and x[0]["zero_depth_pct"] < 8.0]

    picked = []
    used = set()
    for tag, cand_list in [
        ("Bayangan Tajam", shadow_cands),
        ("Zero-Depth Tinggi (Derau Air/Stereo)", zhigh_cands),
        ("Kering / Tekstur Jelas", normal_cands or sample_cache),
    ]:
        for item in cand_list:
            k = item[0]["key"]
            if k not in used:
                used.add(k)
                picked.append((tag, item))
                break

    def overlay_mask(rgb_img, mask_bin, color=(201, 81, 39)):
        out = rgb_img.copy()
        if mask_bin.any():
            tint = np.zeros_like(out)
            tint[:, :] = color
            idx = mask_bin > 0
            out[idx] = (0.52 * out[idx] + 0.48 * tint[idx]).astype(np.uint8)
            contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 2)
        return out

    fig, axes = plt.subplots(len(picked), 7, figsize=(16.0, 2.55 * len(picked)), dpi=260)
    col_titles = [
        "Input RGB", "Depth (0 = Hitam)", "Ground Truth",
        "RGB-Only", "Early Fusion", "VG-SA-Gate (Usulan)", "Bobot Gate A_D (P3)"
    ]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for r_idx, (tag, (rec, bgr, rgbd, gt, preds, t_rgb, t_rgbd)) in enumerate(picked):
        rgb = bgr[:, :, ::-1]
        depth_vis = rgbd[:, :, 3]

        # Jalankan M4 untuk mengambil heatmap gate_p3 A_D
        with torch.no_grad():
            _ = models["M4"](t_rgbd)
        a_r, a_d, m_p3 = models["M4"].gate_p3.last_weights
        ad_map = F.interpolate(a_d, size=(480, 640), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        panels = [
            rgb,
            depth_vis,
            overlay_mask(rgb, gt, (22, 163, 74)),
            overlay_mask(rgb, preds["M0"], (100, 116, 139)),
            overlay_mask(rgb, preds["M1"], (194, 65, 12)),
            overlay_mask(rgb, preds["M4"], (107, 29, 20)),
            ad_map,
        ]
        for c_idx, img_p in enumerate(panels):
            ax = axes[r_idx, c_idx]
            if c_idx == 1:
                ax.imshow(img_p, cmap="inferno", vmin=0, vmax=255)
            elif c_idx == 6:
                imh = ax.imshow(img_p, cmap="magma", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img_p)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold", color="#18181B", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"{tag}\n({rec['key']})", fontsize=8, fontweight="bold", color="#6B1D14")
            if c_idx in (3, 4, 5):
                mkey = ("M0", "M1", "M4")[c_idx - 3]
                p = preds[mkey]
                inter = float((p & gt).sum())
                union = float((p | gt).sum())
                iou_val = inter / union if union > 0 else 1.0
                ax.set_xlabel(f"IoU: {iou_val*100:.1f}%", fontsize=8, fontweight="bold", color="#18181B")
            elif c_idx == 1:
                ax.set_xlabel(f"Zero: {rec['zero_depth_pct']:.1f}%", fontsize=7.8, color="#3F3F46")
            elif c_idx == 6:
                ax.set_xlabel(f"Mean A_D: {ad_map.mean():.2f}", fontsize=7.8, color="#3F3F46")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(FIG_DIR / "pilot_fig3_qualitative.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--reuse-m0", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    ckpts = train_models(epochs=args.epochs, batch=args.batch, skip_train=args.skip_train, reuse_m0=args.reuse_m0)

    print("\n=== Evaluasi Resmi Ultralytics di Split Test (n=147) ===")
    val_metrics = {
        "M0": run_ultralytics_val(ckpts["M0"], RGB_YAML, "M0_test"),
        "M1": run_ultralytics_val(ckpts["M1"], RGBD_YAML, "M1_test"),
        "M4": run_ultralytics_val(ckpts["M4"], RGBD_YAML, "M4_test"),
    }

    print("\n=== Evaluasi Efisiensi (Params & FPS GPU) ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eff = {}
    for mkey, ch in [("M0", 3), ("M1", 4), ("M4", 4)]:
        params, fps = benchmark_fps_and_params(ckpts[mkey], ch, device)
        eff[mkey] = {"params": params, "params_m": round(params / 1e6, 3), "fps": round(fps, 1)}

    print("\n=== Evaluasi Pixel, Strata, & Depth-Dropout Stress Test ===")
    ev = evaluate_pixel_and_stress(ckpts, meta)

    make_figures(val_metrics, ev["pixel_summary"], ev["stress_results"], ev["sample_cache"], ev["models"])

    summary_out = {
        "epochs": args.epochs,
        "dataset_summary": meta["summary"],
        "val_metrics_test": val_metrics,
        "pixel_summary_test": ev["pixel_summary"],
        "stress_test": ev["stress_results"],
        "stress_wilcoxon": ev["stress_wilcoxon"],
        "efficiency": eff,
    }
    (METRICS_DIR / "pilot_metrics.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("\n=== RINGKASAN HASIL PILOT ===")
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
