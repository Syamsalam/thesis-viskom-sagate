"""Bangun dataset pothrgbd_rgbd_plane: PNG 4-kanal [R, G, B, D_plane] dengan ID, split, dan label
identik dengan pothrgbd_rgbd, tetapi kanal depth berisi selisih terhadap bidang jalan (1 mm per level).

Metadata per frame ditulis ke plane_meta.json di folder keluaran: kualitas pemasangan bidang, fraksi nilai
terpotong, dan AUC pemisahan piksel lubang vs cincin jalan di sekitarnya untuk encoding lama (abs_u8),
encoding lama setelah pemasangan bidang (efek kuantisasi), dan encoding baru. Label hanya dipakai
untuk AUC pelaporan, tidak untuk membentuk input.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from depth_plane import (
    ABS_MM_PER_LEVEL,
    D_MIN_MM,
    PLANE_RES_MAX_MM,
    PLANE_RES_MIN_MM,
    PLANE_STEP_MM,
    PLANE_ZERO_CODE,
    encode_plane_residual_u8,
    fit_road_plane,
    plane_residual_mm,
)
from prepare_pothrgbd import DATA_DIR, ROOT, encode_depth_u8

OUT_NAME = "pothrgbd_rgbd_plane"
REGISTRATION = ROOT / "02_HASIL_PENELITIAN_FINAL/metrics/alignment_rgbd/sebelum_registrasi/registration_affine.json"
SOURCES = {"image": ("images/images", "*.jpg", "_color_"), "depth": ("depths/depths", "*.npy", "_depth"),
           "label": ("labels/labels", "*.txt", "_color_")}


def polygon_mask(label_text: str, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) >= 7:
            xy = np.array(parts[1:], dtype=np.float64).reshape(-1, 2) * (w, h)
            cv2.fillPoly(mask, [np.round(xy).astype(np.int32)], 1)
    return mask.astype(bool)


def ring_around(mask: np.ndarray, inner: int = 7, outer: int = 31) -> np.ndarray:
    def grow(size):
        return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0

    return grow(outer) & ~grow(inner)


def auc(pos: np.ndarray, neg: np.ndarray, rng: np.random.Generator, cap: int = 20000) -> float | None:
    """P(lubang > sekitar) + 0.5 P(seri); 0.5 = tidak terpisah, 1.0 = terpisah sempurna."""
    if pos.size < 20 or neg.size < 20:
        return None
    pos = rng.choice(pos, cap, replace=False) if pos.size > cap else pos
    neg = np.sort(rng.choice(neg, cap, replace=False) if neg.size > cap else neg)
    lower = np.searchsorted(neg, pos, "left")
    upper = np.searchsorted(neg, pos, "right")
    return float((lower + 0.5 * (upper - lower)).mean() / neg.size)


def warp_depth(depth_mm: np.ndarray, registration: dict | None) -> np.ndarray:
    """Ambil depth pada (x + dx, y + dy) untuk setiap piksel RGB (model affine verify_alignment_rgbd.py)."""
    if not registration:
        return depth_mm
    h, w = depth_mm.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = registration["centre"]
    offset = {axis: c0 + c1 * (xx - cx) + c2 * (yy - cy) for axis, (c0, c1, c2) in
              ((axis, registration[axis]) for axis in ("dx", "dy"))}
    return cv2.remap(depth_mm, (xx + offset["dx"]).astype(np.float32), (yy + offset["dy"]).astype(np.float32),
                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def process(task: tuple) -> dict:
    key, split, paths, out_root, registration = task
    bgr = cv2.imread(str(paths["image"]), cv2.IMREAD_COLOR)
    raw_depth = np.load(paths["depth"])
    label = paths["label"].read_text(encoding="utf-8").strip()
    if bgr is None or bgr.shape[:2] != raw_depth.shape:
        raise ValueError(f"{key}: RGB/depth tidak terbaca atau berbeda ukuran")
    depth = warp_depth(raw_depth, registration)

    plane = fit_road_plane(depth)
    residual, valid = plane_residual_mm(depth, plane)
    code = encode_plane_residual_u8(residual, valid)
    cv2.imwrite(str(out_root / "images" / split / f"{key}.png"), np.dstack([bgr[:, :, ::-1], code]))
    (out_root / "labels" / split / f"{key}.txt").write_text(label + "\n", encoding="utf-8")

    n_valid = max(int(valid.sum()), 1)
    record = {
        "key": key,
        "split": split,
        "plane": plane,
        "valid_pct": round(100.0 * valid.mean(), 3),
        "clip_low_pct": round(100.0 * (valid & (residual < PLANE_RES_MIN_MM)).sum() / n_valid, 3),
        "clip_high_pct": round(100.0 * (valid & (residual > PLANE_RES_MAX_MM)).sum() / n_valid, 3),
    }

    # AUC: abs_u8 = input lama (tanpa registrasi); plane_unregistered = efek pengurangan bidang saja;
    # abs_u8_plane = input baru tetapi dikuantisasi 11 mm (efek resolusi); plane_u8 = input baru.
    pothole = polygon_mask(label, *depth.shape)
    ring = ring_around(pothole)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    old_code = encode_depth_u8(raw_depth)
    old_valid = old_code > 0
    unreg_residual, unreg_valid = plane_residual_mm(raw_depth, fit_road_plane(raw_depth))
    quant_code = encode_depth_u8(depth)
    quant_valid = quant_code > 0
    quantised_mm = np.where(quant_valid, D_MIN_MM + (quant_code.astype(np.float64) - 1.0) * ABS_MM_PER_LEVEL, 0.0)
    quant_residual, quant_res_valid = plane_residual_mm(quantised_mm, fit_road_plane(quantised_mm))
    inside = pothole & valid
    record.update({
        "pothole_residual_median_mm": round(float(np.median(residual[inside])), 2) if inside.any() else None,
        "auc_abs_u8": auc(old_code[pothole & old_valid].astype(float), old_code[ring & old_valid].astype(float), rng),
        "auc_plane_unregistered": auc(unreg_residual[pothole & unreg_valid], unreg_residual[ring & unreg_valid], rng),
        "auc_abs_u8_plane": auc(quant_residual[pothole & quant_res_valid], quant_residual[ring & quant_res_valid], rng),
        "auc_plane_u8": auc(code[inside].astype(float), code[ring & valid].astype(float), rng),
    })
    return record


def index_sources(raw_root: pathlib.Path) -> dict[str, dict[str, list[pathlib.Path]]]:
    index: dict[str, dict[str, list[pathlib.Path]]] = {}
    for kind, (folder, pattern, separator) in SOURCES.items():
        for path in sorted((raw_root / folder).glob(pattern)):
            index.setdefault(path.stem.split(separator, 1)[0], {}).setdefault(kind, []).append(path)
    return index


def summarise(records: list[dict]) -> dict:
    def stats(values):
        arr = np.array([v for v in values if v is not None], dtype=np.float64)
        if not arr.size:
            return None
        return {"n": int(arr.size), "q05": round(float(np.percentile(arr, 5)), 4),
                "median": round(float(np.median(arr)), 4), "q95": round(float(np.percentile(arr, 95)), 4)}

    fitted = [r for r in records if r["plane"]]
    columns = ("auc_plane_u8", "auc_abs_u8_plane", "auc_plane_unregistered", "auc_abs_u8")
    paired = [tuple(r[c] for c in columns) for r in records if None not in (r[c] for c in columns)]
    new, quant, unreg, old_abs = (np.array(col) for col in zip(*paired)) if paired else (np.array([]),) * 4
    return {
        "frames": len(records),
        "plane_fit_failed": len(records) - len(fitted),
        "plane_sigma_mm": stats(r["plane"]["sigma_mm"] for r in fitted),
        "plane_inlier_frac": stats(r["plane"]["inlier_frac"] for r in fitted),
        "valid_pct": stats(r["valid_pct"] for r in records),
        "clip_low_pct": stats(r["clip_low_pct"] for r in records),
        "clip_high_pct": stats(r["clip_high_pct"] for r in records),
        "pothole_residual_median_mm": stats(r["pothole_residual_median_mm"] for r in records),
        "auc_abs_u8": stats(old_abs),
        "auc_plane_unregistered": stats(unreg),
        "auc_abs_u8_plane": stats(quant),
        "auc_plane_u8": stats(new),
        "auc_gain_plane_removal": stats(unreg - old_abs),
        "auc_gain_registration": stats(new - unreg),
        "auc_gain_resolution": stats(new - quant),
        "frac_plane_gt_abs_u8": round(float((new > old_abs).mean()), 4) if paired else None,
        "frac_registered_gt_unregistered": round(float((new > unreg).mean()), 4) if paired else None,
    }


def main(data_dir: pathlib.Path, out_root: pathlib.Path | None, workers: int, limit: int, registration_path: str):
    records = json.loads((data_dir / "pothrgbd_meta.json").read_text(encoding="utf-8"))["records"]
    records = records[:limit] if limit else records
    index = index_sources(data_dir / "PothRGBD_raw")
    out_root = out_root or data_dir / OUT_NAME
    registration = None
    if registration_path.lower() != "none":
        registration = json.loads(pathlib.Path(registration_path).read_text(encoding="utf-8"))
    tasks = []
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            folder = out_root / sub / split
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*.png" if sub == "images" else "*.txt"):
                old.unlink()
    for rec in records:
        paths = index.get(rec["key"], {})
        if any(len(paths.get(kind, [])) != 1 for kind in SOURCES):
            raise ValueError(f"{rec['key']}: sumber foto/depth/label tidak unik")
        tasks.append((rec["key"], rec["split"], {k: v[0] for k, v in paths.items()}, out_root, registration))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = sorted(pool.map(process, tasks, chunksize=4), key=lambda r: r["key"])

    reg_note = (f"affine dari {registration.get('fit_split', '?')} (dx={registration['dx']}, dy={registration['dy']})"
                if registration else "tidak ada")
    (out_root / "data.yaml").write_text(
        "# Kanal ke-4: selisih depth terhadap bidang jalan per frame (depth_plane.py)\n"
        f"# kode 0 = tidak valid; kode k -> (k - {PLANE_ZERO_CODE}) * {PLANE_STEP_MM:g} mm, "
        f"rentang {PLANE_RES_MIN_MM:g}..{PLANE_RES_MAX_MM:g} mm; positif = lebih dalam dari jalan\n"
        f"# Registrasi depth->RGB: {reg_note}\n"
        "train: images/train\nval: images/val\ntest: images/test\nchannels: 4\nnames:\n  0: pothole\n",
        encoding="utf-8",
    )
    summary = summarise(results)
    meta = {
        "encoding": {"name": "plane_residual_u8", "step_mm": PLANE_STEP_MM, "zero_code": PLANE_ZERO_CODE,
                     "range_mm": [PLANE_RES_MIN_MM, PLANE_RES_MAX_MM], "abs_u8_mm_per_level": ABS_MM_PER_LEVEL},
        "registration": registration,
        "summary": summary,
        "records": results,
    }
    (out_root / "plane_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=pathlib.Path, default=None, help=f"Default: <data-dir>/{OUT_NAME}")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Hanya proses N rekaman pertama (uji cepat)")
    parser.add_argument("--registration", default=str(REGISTRATION),
                        help="JSON registrasi affine dari verify_alignment_rgbd.py, atau 'none' tanpa registrasi")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, args.workers, args.limit, args.registration)
