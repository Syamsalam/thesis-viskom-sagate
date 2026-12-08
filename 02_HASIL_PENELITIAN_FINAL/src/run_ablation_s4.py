"""Studi Ablasi Lengkap, Pembanding Lintas Generasi YOLO, & Uji Augmentasi Random Depth-Dropout.

Menggunakan dataset PothRGBD yang sudah ada (684 train / 146 val / 147 test) dengan protokol identik
(30 epoch, batch=16, imgsz=640, rect=True, seed=42).

Kelompok Eksperimen (10 Model):
1. Pembanding Lintas Generasi YOLO (RGB-Only, RQ1):
   - B1: YOLOv8n-seg (RGB-Only) [replikasi pendahulu Davoh et al., 2026]
   - B2: YOLO11n-seg (RGB-Only)
   - M0: YOLO26n-seg (RGB-Only) [reuse checkpoint pilot]
2. Pembanding Strategi Fusi RGB-D pada YOLO26n-seg (RQ2):
   - M1: Early Fusion 4-kanal [reuse checkpoint pilot]
   - M2: Dual-Branch Late Fusion (Concat+Conv1x1 P3-P5, tanpa SA-Gate & M_valid)
3. Studi Ablasi Komponen & Skala VG-SA-Gate (RQ3):
   - M3a: SA-Gate (P3-P5) Tanpa Depth Validity Mask (M_valid)
   - M3b: VG-SA-Gate (P3-P5) Tanpa Tahap Feature Separation
   - M3c: VG-SA-Gate 1 Skala (P3 saja vs P3-P5)
   - M4 : VG-SA-Gate Penuh (P3-P5, tanpa Random Depth-Dropout) [reuse checkpoint pilot]
4. Solusi Ketahanan Permukaan Basah (Random Depth-Dropout Augmentation):
   - M4_dd: VG-SA-Gate Penuh (P3-P5) + Random Depth-Dropout (p=0.35 saat pelatihan)

Kanal depth (--depth-encoding):
   - plane_residual_u8 (default): pothrgbd_rgbd_plane, depth diregistrasi + selisih bidang jalan 1 mm/level.
     Semua model RGB-D (M1-M4_dd) dilatih ulang dengan akhiran run "_plane"; metrik ke ablation_metrics_plane.json.
   - abs_u8: data lama pothrgbd_rgbd; mereproduksi ablasi pra-penelitian (M1 & M4 memakai ulang checkpoint pilot).
   Model RGB-only (B1, B2, M0) sama untuk kedua encoding.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import subprocess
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
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer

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
    EarlyFusionSegTrainer,
    benchmark_fps_and_params,
    boundary_f1,
    common_train_args,
    infer_binary_mask,
    rasterize_gt_mask,
    run_ultralytics_val,
)
from vg_sa_gate_model import DEPTH_ENCODINGS, DualBranchYOLO26Seg

WEIGHTS_DIR = DATA_DIR / "weights"


def make_dual_branch_trainer(fusion_mode: str, depth_dropout_p: float = 0.0, depth_encoding: str = DEFAULT_DEPTH_ENCODING):
    """Factory trainer Ultralytics untuk varian DualBranchYOLO26Seg."""

    class CustomDualBranchTrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            pre = YOLO(WEIGHTS_PT).model
            m_cfg = copy(pre.yaml)
            m_cfg["nc"] = self.data["nc"]
            model = self.set_model_names_for_load(
                DualBranchYOLO26Seg(
                    cfg=m_cfg,
                    nc=self.data["nc"],
                    ch=self.data["channels"],
                    verbose=verbose,
                    fusion_mode=fusion_mode,
                    depth_dropout_p=depth_dropout_p,
                    depth_encoding=depth_encoding,
                )
            )
            model.load(pre)
            return model

    return CustomDualBranchTrainer


def make_early_fusion_trainer(depth_encoding: str):
    """Trainer M1 (Early Fusion 4-kanal) yang mencatat encoding depth di checkpoint untuk evaluasi."""

    class EncodedEarlyFusionTrainer(EarlyFusionSegTrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            model.depth_encoding = depth_encoding
            return model

    return EncodedEarlyFusionTrainer


MODEL_SPECS = [
    # (key, run_name, label, channels, kind, extra)
    ("B1", "B1_yolov8n_rgb", "YOLOv8n-seg (RGB)", 3, "rgb_yolo", {"weights": (WEIGHTS_DIR / "yolov8n-seg.pt").as_posix()}),
    ("B2", "B2_yolo11n_rgb", "YOLO11n-seg (RGB)", 3, "rgb_yolo", {"weights": (WEIGHTS_DIR / "yolo11n-seg.pt").as_posix()}),
    ("M0", "M0_rgb_only", "YOLO26n-seg (RGB)", 3, "reuse", {}),
    ("M1", "M1_early_fusion", "YOLO26n Early Fusion", 4, "reuse", {}),
    ("M2", "M2_late_fusion", "YOLO26n Late Fusion", 4, "dual_branch", {"fusion_mode": "late_fusion", "depth_dropout_p": 0.0}),
    ("M3a", "M3a_no_mvalid", "SA-Gate (Tanpa M_valid)", 4, "dual_branch", {"fusion_mode": "sa_gate_no_mvalid", "depth_dropout_p": 0.0}),
    ("M3b", "M3b_no_sep", "VG-SA-Gate (Tanpa Sep)", 4, "dual_branch", {"fusion_mode": "vg_no_sep", "depth_dropout_p": 0.0}),
    ("M3c", "M3c_p3_only", "VG-SA-Gate (P3 Saja)", 4, "dual_branch", {"fusion_mode": "vg_p3_only", "depth_dropout_p": 0.0}),
    ("M4", "M4_vg_sa_gate", "VG-SA-Gate (P3-P5)", 4, "reuse", {}),
    ("M4_dd", "M4_dd_vg_sa_gate", "VG-SA-Gate + DepthDrop", 4, "dual_branch", {"fusion_mode": "vg_sa_gate", "depth_dropout_p": 0.35}),
]


def model_specs(depth_encoding: str) -> list[tuple]:
    """MODEL_SPECS untuk encoding tertentu: run RGB-D non-abs_u8 diberi akhiran & dilatih ulang (tanpa reuse pilot)."""
    suffix = RUN_SUFFIX[depth_encoding]
    specs = []
    for key, run_name, label, ch, kind, extra in MODEL_SPECS:
        if ch == 4 and suffix:
            run_name += suffix
            if key == "M1":
                kind, extra = "early_fusion", {}
            elif key == "M4":
                kind, extra = "dual_branch", {"fusion_mode": "vg_sa_gate", "depth_dropout_p": 0.0}
        specs.append((key, run_name, label, ch, kind, extra))
    return specs


def is_run_complete(run_dir: pathlib.Path, epochs: int) -> bool:
    ckpt = run_dir / "weights/best.pt"
    csv_p = run_dir / "results.csv"
    if not (ckpt.exists() and csv_p.exists()):
        return False
    lines = [ln for ln in csv_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return (len(lines) - 1) >= epochs


def train_single(key: str, run_name: str, label: str, kind: str, extra: dict, epochs: int, batch: int,
                 depth_encoding: str = DEFAULT_DEPTH_ENCODING):
    t0 = time.perf_counter()
    print(f"\n================ MELATIH {key}: {label} ({epochs} epoch, depth={depth_encoding}) ================", flush=True)
    if kind == "rgb_yolo":
        w_path = extra["weights"]
        m = YOLO(w_path)
        args = common_train_args(RGB_YAML, run_name, epochs, batch)
        args["cache"] = False
        args["plots"] = False
        args.pop("model")
        m.train(**args)
    elif kind in ("dual_branch", "early_fusion"):
        if kind == "dual_branch":
            trainer_cls = make_dual_branch_trainer(
                fusion_mode=extra["fusion_mode"],
                depth_dropout_p=extra["depth_dropout_p"],
                depth_encoding=depth_encoding,
            )
        else:
            trainer_cls = make_early_fusion_trainer(depth_encoding)
        args = common_train_args(RGBD_YAMLS[depth_encoding], run_name, epochs, batch)
        args["cache"] = False
        args["plots"] = False
        trainer = trainer_cls(overrides=args)
        trainer.train()
    else:
        raise ValueError(f"Kind tidak dikenal: {kind}")
    dt = time.perf_counter() - t0
    print(f"[SELESAI] {key} ({label}) dalam {dt/60:.1f} menit.", flush=True)


def train_all(epochs: int, batch: int, only_keys: set[str] | None = None, skip_train: bool = False,
              depth_encoding: str = DEFAULT_DEPTH_ENCODING) -> dict[str, pathlib.Path]:
    ckpts: dict[str, pathlib.Path] = {}
    for key, run_name, label, ch, kind, extra in model_specs(depth_encoding):
        run_dir = RUNS_DIR / run_name
        ckpt = run_dir / "weights/best.pt"
        ckpts[key] = ckpt
        if skip_train:
            continue
        if only_keys is not None and key not in only_keys:
            continue
        if kind == "reuse":
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint wajib tidak ditemukan: {ckpt}")
            print(f"[REUSE] {key} ({label}): {ckpt.name}")
            continue
        if is_run_complete(run_dir, epochs):
            print(f"[SKIP] {key} ({label}) sudah selesai {epochs} epoch.")
            continue

        # Jika dipanggil untuk 1 model spesifik (--only K), latih langsung;
        # jika dipanggil multi-model, jalankan subprocess bersih per model agar RAM/VRAM 100% bebas OOM.
        if only_keys is not None and len(only_keys) == 1:
            train_single(key, run_name, label, kind, extra, epochs, batch, depth_encoding)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            cmd = [
                sys.executable,
                str(pathlib.Path(__file__).resolve()),
                "--epochs", str(epochs),
                "--batch", str(batch),
                "--only", key,
                "--depth-encoding", depth_encoding,
                "--no-eval",
            ]
            subprocess.run(cmd, check=True)

    return ckpts


def evaluate_all(ckpts: dict[str, pathlib.Path], meta: dict, specs: list[tuple]) -> dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    records = [r for r in meta["records"] if r["split"] == "test"]

    active_specs = [s for s in specs if ckpts[s[0]].exists()]
    active_keys = [s[0] for s in active_specs]

    # 1. Evaluasi Resmi Ultralytics + Efisiensi (dataset RGB-D dipilih dari encoding yang tersimpan di checkpoint)
    val_metrics = {}
    eff = {}
    models = {}
    encodings = {}
    for key, run_name, label, ch, kind, extra in active_specs:
        raw = torch.load(ckpts[key], map_location=device, weights_only=False)
        models[key] = raw["model"].float().to(device).eval()
        encodings[key] = getattr(models[key], "depth_encoding", "abs_u8") if ch == 4 else None

        yaml_p = RGB_YAML if ch == 3 else RGBD_YAMLS[encodings[key]]
        print(f"[VAL] {key}: {label} (depth={encodings[key]}) ...", flush=True)
        val_metrics[key] = run_ultralytics_val(ckpts[key], yaml_p, f"{key}_test")

        params, fps = benchmark_fps_and_params(ckpts[key], ch, device)
        eff[key] = {"params": params, "params_m": round(params / 1e6, 3), "fps": round(fps, 1)}

    # 2. Evaluasi Pixel-Level & Strata pada test set bersih
    rgb_img_dir = DATA_DIR / "pothrgbd_rgb/images/test"
    lbl_dir = DATA_DIR / "pothrgbd_rgb/labels/test"
    used_encodings = sorted({enc for enc in encodings.values() if enc})

    strata_scores = {k: {"all": [], "shadow": [], "high_zero": []} for k in active_keys}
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
        for key, _, _, ch, _, _ in active_specs:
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

    # Hitung IoU per juta parameter (IoU/MParams) sesuai RQ4 & Shahin et al. (2026)
    for k in active_keys:
        eff[k]["iou_per_mparams"] = round((pixel_summary[k]["all"]["iou"] * 100.0) / eff[k]["params_m"], 2)

    # 3. Controlled Wet-Surface Stress Test (identik dengan run_pilot_s4.py: seed=123)
    rng = np.random.default_rng(123)
    drop_rates = [0.0, 0.30, 0.60, 0.90]
    rgbd_keys = [s[0] for s in active_specs if s[3] == 4]
    rgb_keys = [s[0] for s in active_specs if s[3] == 3]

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
                    scores_m[k].append({
                        "iou": inter / union if union > 0 else 1.0,
                        "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                    })
                continue

            for k in rgb_keys:
                p = preds_clean[k]
                inter = float((p & gt).sum())
                union = float((p | gt).sum())
                scores_m[k].append({
                    "iou": inter / union if union > 0 else 1.0,
                    "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                })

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
                zero_mask[max(0, cy - bh // 2):min(480, cy + bh // 2), max(0, cx - bw // 2):min(640, cx + bw // 2)] = 0.0
            for enc, t_clean in t_rgbd.items():
                t_corr[enc] = t_clean.clone()
                d_new = t_corr[enc][0, 3] * (1.0 - spike_mask) + spike_vals * spike_mask
                t_corr[enc][0, 3] = d_new * zero_mask

            for k in rgbd_keys:
                pm = infer_binary_mask(models[k], t_corr[encodings[k]], conf=0.25)
                inter = float((pm & gt).sum())
                union = float((pm | gt).sum())
                scores_m[k].append({
                    "iou": inter / union if union > 0 else 1.0,
                    "recall_px": inter / gt_sum if gt_sum > 0 else 1.0,
                })

        r_key = str(int(rate * 100))
        for k in active_keys:
            stress_results[k][r_key] = {
                "iou": round(float(np.mean([s["iou"] for s in scores_m[k]])), 4),
                "recall_px": round(float(np.mean([s["recall_px"] for s in scores_m[k]])), 4),
            }

        if rate > 0 and "M4_dd" in scores_m:
            w_dict = {}
            for base_k in ("M1", "M2", "M3a", "M3b", "M3c", "M4"):
                if base_k not in scores_m:
                    continue
                d_iou = np.array([a["iou"] - b["iou"] for a, b in zip(scores_m["M4_dd"], scores_m[base_k])])
                d_rec = np.array([a["recall_px"] - b["recall_px"] for a, b in zip(scores_m["M4_dd"], scores_m[base_k])])
                p_iou = float(st.wilcoxon(d_iou, alternative="greater").pvalue) if np.any(d_iou != 0) else 1.0
                p_rec = float(st.wilcoxon(d_rec, alternative="greater").pvalue) if np.any(d_rec != 0) else 1.0
                w_dict[f"M4_dd_gt_{base_k}"] = {"p_iou": p_iou, "p_recall": p_rec}
            stress_wilcoxon[r_key] = w_dict

    return {
        "models_order": active_keys,
        "labels": {s[0]: s[2] for s in active_specs},
        "val_metrics_test": val_metrics,
        "pixel_summary_test": pixel_summary,
        "stress_test": stress_results,
        "stress_wilcoxon": stress_wilcoxon,
        "efficiency": eff,
        "depth_encodings": encodings,
    }


def make_ablation_figures(res: dict, suffix: str = ""):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Segoe UI"
    plt.rcParams["axes.edgecolor"] = "#D4D4D8"
    plt.rcParams["axes.linewidth"] = 0.8

    val = res["val_metrics_test"]
    pix = res["pixel_summary_test"]
    str_res = res["stress_test"]
    eff = res["efficiency"]

    # ---------------- FIG A1: Lintas Generasi YOLO (RQ1 & RQ4) ----------------
    yolo_keys = [k for k in ("B1", "B2", "M0", "M4", "M4_dd") if k in val]
    yolo_names = {
        "B1": "YOLOv8n-seg\n(RGB)",
        "B2": "YOLO11n-seg\n(RGB)",
        "M0": "YOLO26n-seg\n(RGB)",
        "M4": "YOLO26n +\nVG-SA-Gate",
        "M4_dd": "VG-SA-Gate +\nDepthDrop",
    }
    colors_y = ["#A1A1AA", "#71717A", "#3F3F46", "#C2410C", "#6B1D14"][:len(yolo_keys)]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    x = np.arange(len(yolo_keys))
    w = 0.26
    m_map = [val[k]["mask_mAP50_95"] * 100 for k in yolo_keys]
    m_iou = [pix[k]["all"]["iou"] * 100 for k in yolo_keys]
    m_rec = [pix[k]["all"]["recall_px"] * 100 for k in yolo_keys]

    b1 = axes[0].bar(x - w, m_map, w, label="Mask mAP50-95", color="#A1A1AA")
    b2 = axes[0].bar(x, m_iou, w, label="Pixel IoU", color="#C2410C")
    b3 = axes[0].bar(x + w, m_rec, w, label="Pixel Recall", color="#6B1D14")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#18181B")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([yolo_names[k] for k in yolo_keys], fontsize=8.5)
    axes[0].set_ylim(50, 102)
    axes[0].set_ylabel("Skor (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("A. Pembanding Lintas Generasi YOLO (Test n=147)", fontsize=10.5, fontweight="bold", pad=10)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Trade-off Akurasi (IoU pada 60% basah) vs Kecepatan (FPS)
    for k, col in zip(yolo_keys, colors_y):
        fps_v = eff[k]["fps"]
        iou_clean = pix[k]["all"]["iou"] * 100
        sz = eff[k]["params_m"] * 55
        axes[1].scatter(fps_v, iou_clean, s=sz, color=col, alpha=0.9, edgecolors="#18181B", linewidth=0.8)
        axes[1].annotate(
            f"{yolo_names[k].replace(chr(10), ' ')}\n({eff[k]['params_m']:.2f}M, {fps_v:.1f} FPS)",
            (fps_v, iou_clean), textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=7.5, fontweight="bold", color=col
        )
    axes[1].set_xlabel("Kecepatan Inferensi GPU PyTorch (FPS, batch=1)", fontsize=9.2, fontweight="bold")
    axes[1].set_ylabel("Pixel IoU Test Set (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Profil Efisiensi: IoU vs. FPS & Ukuran Parameter", fontsize=10.5, fontweight="bold", pad=10)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].margins(0.18)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / f"ablation_fig1_yolo_comparison{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIG A2: Tangga Ablasi Komponen (Bersih vs 60% Basah) ----------------
    ab_keys = [k for k in ("M0", "M1", "M2", "M3a", "M3b", "M3c", "M4", "M4_dd") if k in pix]
    ab_names = {
        "M0": "M0\nRGB-Only",
        "M1": "M1\nEarly 4ch",
        "M2": "M2\nLate Fuse",
        "M3a": "M3a\nNo M_valid",
        "M3b": "M3b\nNo Sep",
        "M3c": "M3c\nP3 Only",
        "M4": "M4\nVG-SA",
        "M4_dd": "M4+DD\nDepthDrop",
    }
    fig, ax = plt.subplots(figsize=(12.2, 4.7), dpi=300)
    x = np.arange(len(ab_keys))
    w = 0.34
    clean_iou = [str_res[k]["0"]["iou"] * 100 for k in ab_keys]
    wet60_iou = [str_res[k]["60"]["iou"] * 100 for k in ab_keys]

    bc = ax.bar(x - w / 2, clean_iou, w, label="Test Bersih (0% Korupsi)", color="#71717A")
    bw = ax.bar(x + w / 2, wet60_iou, w, label="Stress Test Basah (60% Zero-Depth + Spikes)", color="#6B1D14")
    for bars in (bc, bw):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#18181B")

    ax.set_xticks(x)
    ax.set_xticklabels([ab_names[k] for k in ab_keys], fontsize=8.8)
    ymin = max(60, min(clean_iou + wet60_iou) - 4.0)
    ax.set_ylim(ymin, max(clean_iou + wet60_iou) + 3.5)
    ax.set_ylabel("Pixel IoU (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Studi Ablasi Komponen Fusi & Efek Augmentasi Random Depth-Dropout (PothRGBD Test n=147)",
                 fontsize=11, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=9.2, loc="upper left", ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"ablation_fig2_component_ablation{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIG A3: Kurva Ketahanan Stress Test (M0, M1, M2, M3a, M4, M4_dd) ----------------
    curve_specs = [
        ("M0", "M0: RGB-Only (Ref)", "--o", "#71717A", 1.8),
        ("M1", "M1: Early Fusion", "-s", "#DC2626", 2.0),
        ("M2", "M2: Late Fusion", ":d", "#D97706", 1.9),
        ("M3a", "M3a: SA-Gate (No M_valid)", "-.v", "#2563EB", 1.9),
        ("M4", "M4: VG-SA-Gate (No DD)", "-^", "#C2410C", 2.2),
        ("M4_dd", "M4+DD: VG-SA-Gate + DepthDrop", "-*", "#6B1D14", 2.8),
    ]
    rates_x = [0, 30, 60, 90]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)
    for ax, metric, ylabel, title in [
        (axes[0], "iou", "Pixel IoU (%)", "A. Ketahanan IoU terhadap Korupsi Permukaan Basah"),
        (axes[1], "recall_px", "Pixel Recall (%)", "B. Ketahanan Recall terhadap Korupsi Permukaan Basah"),
    ]:
        all_vals = []
        for k, lbl, fmt, col, lw in curve_specs:
            if k not in str_res:
                continue
            ys = [str_res[k][str(r)][metric] * 100 for r in rates_x]
            all_vals.extend(ys)
            ms = 9 if k == "M4_dd" else 5.5
            ax.plot(rates_x, ys, fmt, color=col, linewidth=lw, markersize=ms, label=lbl)
            if k in ("M4_dd", "M1", "M4"):
                off = 8 if k == "M4_dd" else (-13 if k == "M1" else -11)
                ax.annotate(f"{ys[-1]:.1f}%", (90, ys[-1]), textcoords="offset points",
                            xytext=(6, off), ha="left", fontsize=7.8, fontweight="bold", color=col)

        ax.set_xticks(rates_x)
        ax.set_xticklabels([f"{r}%" for r in rates_x])
        ax.set_xlim(-4, 102)
        ax.set_ylim(max(50, min(all_vals) - 2.5), min(100, max(all_vals) + 2.5))
        ax.set_xlabel("Intensitas Korupsi Basah: Zero-Depth + Flying Pixels (%)", fontsize=9.2, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(FIG_DIR / f"ablation_fig3_depth_dropout_stress{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--only", type=str, default="", help="Daftar key dipisah koma, mis. B1,B2,M4_dd")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--depth-encoding", choices=DEPTH_ENCODINGS, default=DEFAULT_DEPTH_ENCODING,
                        help="plane_residual_u8 (default, pothrgbd_rgbd_plane) atau abs_u8 (reproduksi ablasi lama)")
    args = parser.parse_args()

    only_keys = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    suffix = RUN_SUFFIX[args.depth_encoding]

    ckpts = train_all(epochs=args.epochs, batch=args.batch, only_keys=only_keys, skip_train=args.skip_train,
                      depth_encoding=args.depth_encoding)
    if args.no_eval:
        return
    res = evaluate_all(ckpts, meta, model_specs(args.depth_encoding))
    make_ablation_figures(res, suffix)

    out_json = METRICS_DIR / f"ablation_metrics{suffix}.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== RINGKASAN ABLASI TERSIMPAN DI: {out_json} ===", flush=True)
    for k in res["models_order"]:
        v = res["val_metrics_test"][k]
        p = res["pixel_summary_test"][k]["all"]
        s60 = res["stress_test"][k]["60"]
        s90 = res["stress_test"][k]["90"]
        e = res["efficiency"][k]
        print(
            f"{k:6s} | {res['labels'][k]:25s} | mAP50={v['mask_mAP50']*100:5.1f} "
            f"| mAP50-95={v['mask_mAP50_95']*100:5.1f} | IoU={p['iou']*100:5.1f} "
            f"| Rec={p['recall_px']*100:5.1f} | Wet60_IoU={s60['iou']*100:5.1f} "
            f"| Wet90_IoU={s90['iou']*100:5.1f} | Params={e['params_m']:.2f}M | FPS={e['fps']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
