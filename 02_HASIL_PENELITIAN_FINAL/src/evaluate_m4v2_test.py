"""Bandingkan checkpoint M4_v2 plane dengan baseline M0 RGB seri e100 pada ID uji PothRGBD yang sama."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics

from analisis_penilaian_adil import photo_bootstrap, sessions
from evaluate_target_s4 import (
    CONDITIONS, MANIFEST, OUT as PILOT, PIXEL_METRICS, instance_scores, load_conditions,
    mask_scores, write_json, write_rows,
)
from prepare_anotasi_v2 import DECISIONS, REVISION_FILE, label_hash, split_hash
from run_pilot_s4 import DATA_DIR, ROOT, RUNS_DIR, infer_binary_mask, rasterize_gt_mask

BASELINE = "M0_rgb_v2_e100"
MODELS = ("M0", "M4_v2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed_conditions(keys):
    if MANIFEST.is_file():
        return load_conditions(MANIFEST, keys), MANIFEST
    archive = PILOT / "per_image.csv"
    copies = defaultdict(dict)
    with archive.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key, label, model = row["key"], row["condition"], row["model"]
            if key in copies[model] or label not in CONDITIONS:
                raise ValueError(f"Label kondisi ganda atau tidak valid: {key}, {model}")
            copies[model][key] = label
    if (set(copies) != {"M0", "M1", "M4"} or set(copies["M0"]) != keys or
            not copies["M0"] == copies["M1"] == copies["M4"]):
        raise ValueError("Salinan label kondisi pilot tidak identik untuk seluruh ID test")
    print("Manifest asli tidak tersedia; hanya label kondisi diambil dari arsip per_image.csv, bukan skornya.")
    return copies["M0"], archive


def png_view(base, target, keys):
    # Pakai hanya PNG dan poligon yang diaudit, tanpa membaca/mengganti cache dari run sebelumnya.
    for folder, ext in (("images", ".png"), ("labels", ".txt")):
        dest = target / folder / "test"
        dest.mkdir(parents=True)
        for key in keys:
            (dest / (key + ext)).symlink_to(base / folder / "test" / (key + ext))
    for split in ("train", "val"):
        (target / "images" / split).symlink_to(base / "images" / split, target_is_directory=True)
    shutil.copyfile(base / "data.yaml", target / "data.yaml")


@torch.inference_mode()
def evaluate(m4_run, out):
    meta = json.loads((DATA_DIR / "pothrgbd_meta.json").read_text())["records"]
    keys = {r["key"] for r in meta if r["split"] == "test"}
    if len(keys) != 147 or len(meta) != len({r["key"] for r in meta}):
        raise ValueError("Diperlukan tepat 147 ID test unik dan tidak tumpang tindih antar split")
    condition, source = reviewed_conditions(keys)
    with (PILOT / "pairs.csv").open(newline="") as stream:
        audit = {r["key"]: r for r in csv.DictReader(stream) if r["split"] == "test"}
    if set(audit) != keys:
        raise ValueError("ID audit visual berbeda dari split test saat ini")
    base = {"M0": DATA_DIR / "pothrgbd_rgb", "M4_v2": DATA_DIR / "pothrgbd_rgbd_plane"}
    expected_instances = {key: int(audit[key]["instances_gt"]) for key in keys}
    revision_info = {}
    revision_path = DATA_DIR / REVISION_FILE
    if revision_path.is_file():
        if digest(revision_path) != digest(DECISIONS):
            raise ValueError("Revisi anotasi tidak identik dengan keputusan yang disetujui")
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Evaluasi revisi memerlukan folder keluaran baru: {out}")
        rev = json.loads(revision_path.read_text())
        test_hash = split_hash({k: label_hash((base["M0"] / f"labels/test/{k}.txt").read_text()) for k in keys})
        if test_hash != rev["split_sha256_after"]["test"]:
            raise ValueError("Label test berbeda dari versi yang disetujui")
        changed = {k: v for k, v in rev["changes"].items() if v["split"] == "test"}
        for key, change in changed.items():
            if expected_instances.get(key) != change["before"]:
                raise ValueError(f"{key}: jumlah instance awal berbeda dari audit asli")
            expected_instances[key] = change["after"]
        revision_info["annotation_revision"] = {"id": rev["revision"], "decisions_sha256": digest(revision_path),
                                                "test_labels_sha256": test_hash, "changed_test_ids": sorted(changed),
                                                "reviewed_after_v1_evaluation": True}
    for folder in base.values():
        for sub, ext in (("images", "*.png"), ("labels", "*.txt")):
            if {p.stem for p in (folder / sub / "test").glob(ext)} != keys:
                raise ValueError(f"ID {folder.name}/{sub}/test berbeda dari metadata")
    plane = json.loads((base["M4_v2"] / "plane_meta.json").read_text())
    if plane["encoding"]["name"] != "plane_residual_u8" or plane["registration"]["fit_split"] != "train":
        raise ValueError("Input M4_v2 bukan depth plane terdaftar dari split train")
    device = torch.device("cpu")
    models, paths, info = {}, {}, {}
    for name, run in zip(MODELS, (BASELINE, m4_run)):
        paths[name] = RUNS_DIR / run / "weights/best.pt"
        ck = torch.load(paths[name], map_location=device, weights_only=False)
        net, args = ck["model"].float().eval(), ck["train_args"]
        if args["name"] != run or net.names != {0: "pothole"}:
            raise ValueError(f"Asal atau kelas checkpoint salah: {run}")
        if name == "M4_v2" and (net.fusion_mode != "vg_sa_gate_v2" or net.depth_encoding != "plane_residual_u8"):
            raise ValueError("Checkpoint M4_v2 tidak cocok dengan encoding dataset")
        models[name] = net
        info[name] = {"run": run, "checkpoint": paths[name].relative_to(ROOT).as_posix(), "sha256": digest(paths[name]),
                      "seed": args["seed"], "epochs_last_stage": args["epochs"],
                      "init_weights": Path(str(args["model"]).replace("\\", "/")).as_posix().split("/")[-3:]}

    clusters = sessions(keys)
    rows = []
    for key in sorted(keys):
        bgr, rgbd = (cv2.imread(str(base[m] / "images/test" / f"{key}.png"), cv2.IMREAD_UNCHANGED) for m in MODELS)
        if (bgr is None or rgbd is None or bgr.shape != (480, 640, 3) or rgbd.shape != (480, 640, 4)
                or bgr.dtype != np.uint8 or rgbd.dtype != np.uint8 or not np.array_equal(bgr[:, :, ::-1], rgbd[:, :, :3])
                or hashlib.sha256(bgr.tobytes()).hexdigest() != audit[key]["rgb_sha256"]):
            raise ValueError(f"RGB masukan kedua model tidak identik dengan foto yang ditinjau: {key}")
        labels = [base[m] / "labels/test" / f"{key}.txt" for m in MODELS]
        text = labels[0].read_text().strip()
        if not text or text != labels[1].read_text().strip() or len(text.splitlines()) != expected_instances[key]:
            raise ValueError(f"Poligon test tidak cocok: {key}")
        gt = rasterize_gt_mask(labels[0], *bgr.shape[:2])
        row = {"key": key, "condition": condition[key], "session": clusters[key], "instances": len(text.splitlines()),
               "gt_px": int(gt.sum())}
        if not row["gt_px"]:
            raise ValueError(f"Poligon kosong setelah rasterisasi: {key}")
        for name, image in zip(MODELS, (bgr[:, :, ::-1], rgbd)):
            tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float() / 255
            score = mask_scores(gt, infer_binary_mask(models[name], tensor, conf=0.25))
            row.update({f"{name}_{k}": v for k, v in score.items() if k != "gt_px"})
        row.update({f"delta_{k}": row[f"M4_v2_{k}"] - row[f"M0_{k}"] for k in PIXEL_METRICS})
        rows.append(row)

    with TemporaryDirectory() as tmp:
        aps = {}
        for name in MODELS:
            view = Path(tmp) / name
            png_view(base[name], view, keys)
            aps[name] = instance_scores(paths[name], view, condition, device, Path(tmp), name)

    rng = np.random.default_rng(2026)
    groups, session_deltas = [], []
    for group in ("all", *CONDITIONS):
        subset = [r for r in rows if group == "all" or r["condition"] == group]
        ids = sorted({r["session"] for r in subset})
        total = {"condition": group, "n": len(subset), "instances": sum(r["instances"] for r in subset), "sessions": len(ids)}
        if subset:
            for name in MODELS:
                for field in PIXEL_METRICS:
                    total[f"{name}_{field}"] = float(np.mean([r[f"{name}_{field}"] for r in subset]))
                total.update({f"{name}_{k}": v for k, v in aps[name][group].items()})
            for field in (*PIXEL_METRICS, *aps["M0"][group]):
                total[f"delta_{field}"] = total[f"M4_v2_{field}"] - total[f"M0_{field}"]
            diffs = np.array([r["delta_iou"] for r in subset])
            total["iou_wins"], total["iou_losses"] = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
            total["iou_ties"] = len(subset) - total["iou_wins"] - total["iou_losses"]
            lo, hi = photo_bootstrap(diffs, rng, 10000) if len(ids) >= 2 else (None, None)
            total["delta_iou_ci95_photo_low"], total["delta_iou_ci95_photo_high"] = lo, hi
            for sid in ids:
                frame_diffs = [r["delta_iou"] for r in subset if r["session"] == sid]
                session_deltas.append({"condition": group, "session": sid, "n": len(frame_diffs),
                                       "delta_iou": float(np.mean(frame_diffs))})
        groups.append(total)
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "per_citra.csv", rows)
    write_rows(out / "per_kondisi.csv", groups)
    write_json(out / "evaluasi.json", {
        **revision_info, "checkpoints": info, "conditions_source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "conditions_source_sha256": digest(source), "ids_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest(),
        "protocol": {"split": "test", "n": len(keys), "pixel_conf": 0.25, "boundary_tolerance_px": 3,
                     "AP_conf": 0.001, "AP_iou": 0.7, "AP_imgsz": 640, "AP_batch": 16, "augmentation": False,
                     "depth_corruption": False, "registered_depth_fit_split": "train", "device": str(device),
                     "torch": str(torch.__version__), "ultralytics": ultralytics.__version__,
                     "delta": "M4_v2 - M0; fractions", "ci": "paired photo bootstrap, 10000, seed 2026; suppressed for single session",
                     "session_gap_minutes": 10}, "conditions": groups, "session_deltas": session_deltas})
    print("Hasil uji:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4-run", required=True, help="Nama run M4_v2 plane di folder runs")
    parser.add_argument("--out", required=True, type=Path, help="Folder hasil khusus perbandingan ini")
    args = parser.parse_args()
    evaluate(args.m4_run, args.out)
