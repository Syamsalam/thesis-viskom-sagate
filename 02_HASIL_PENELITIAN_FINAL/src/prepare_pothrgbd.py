"""Siapkan dataset PothRGBD menjadi split bebas kebocoran (contiguous timestamp blocks)
untuk pilot experiment:
- M0: YOLO26n-seg RGB-Only (datasets/pothrgbd_rgb)
- M1 & M4: YOLO26n-seg RGB-D 4-kanal [B, G, R, D_u8] (datasets/pothrgbd_rgbd)
  dimana kanal depth D_u8 menyimpan nilai 0 khusus untuk zero-depth / out-of-range
  [d_min=200 mm, d_max=3000 mm], dan 1..255 untuk kedalaman valid ternormalisasi.
"""

import collections
import json
import shutil
import cv2
import numpy as np

from dataset_paths import DATA_DIR, ROOT
from depth_plane import D_MAX_MM, D_MIN_MM

RAW_ROOT = DATA_DIR / "PothRGBD_raw"
RGB_ROOT = DATA_DIR / "pothrgbd_rgb"
RGBD_ROOT = DATA_DIR / "pothrgbd_rgbd"
META_PATH = DATA_DIR / "pothrgbd_meta.json"


def encode_depth_u8(depth_mm: np.ndarray) -> np.ndarray:
    """Encode uint16 depth (mm) ke uint8: 0 = invalid/zero-depth, 1..255 = valid [D_MIN, D_MAX]."""
    valid = (depth_mm >= D_MIN_MM) & (depth_mm <= D_MAX_MM)
    out = np.zeros(depth_mm.shape, dtype=np.uint8)
    if valid.any():
        norm = (depth_mm[valid].astype(np.float32) - D_MIN_MM) / (D_MAX_MM - D_MIN_MM)
        out[valid] = np.clip(np.round(1.0 + norm * 254.0), 1, 255).astype(np.uint8)
    return out


def main():
    imgs = sorted((RAW_ROOT / "images" / "images").glob("*.jpg"))
    deps = sorted((RAW_ROOT / "depths" / "depths").glob("*.npy"))
    lbls = sorted((RAW_ROOT / "labels" / "labels").glob("*.txt"))

    ci = collections.Counter(p.name.split("_color_")[0] for p in imgs)
    cd = collections.Counter(p.name.split("_depth")[0] for p in deps)
    cl = collections.Counter(p.name.split("_color_")[0] for p in lbls)

    unique_keys = sorted(k for k in ci if ci[k] == 1 and cd[k] == 1 and cl[k] == 1)
    img_map = {p.name.split("_color_")[0]: p for p in imgs if p.name.split("_color_")[0] in unique_keys}
    dep_map = {p.name.split("_depth")[0]: p for p in deps if p.name.split("_depth")[0] in unique_keys}
    lbl_map = {p.name.split("_color_")[0]: p for p in lbls if p.name.split("_color_")[0] in unique_keys}

    # Filter hanya yang punya label non-kosong DAN pasangan RGB (480, 640) sejajar piksel dengan depth
    valid_keys = []
    skipped_unaligned = 0
    for k in unique_keys:
        if not lbl_map[k].read_text(encoding="utf-8").strip():
            continue
        im_tmp = cv2.imread(str(img_map[k]), cv2.IMREAD_COLOR)
        dp_tmp = np.load(dep_map[k])
        if im_tmp is None or im_tmp.shape[:2] != dp_tmp.shape[:2]:
            skipped_unaligned += 1
            continue
        valid_keys.append(k)
    print(f"Aligned triplets: {len(valid_keys)}, skipped unaligned/cropped RGB: {skipped_unaligned}")

    # Split berdasarkan blok waktu berurutan (contiguous time blocks) per tanggal sesi
    # agar frame berurutan tidak bocor antar split, sekaligus memastikan shadow & zero-depth terwakili.
    d227 = [k for k in valid_keys if k.startswith("20250227")]
    d305 = [k for k in valid_keys if k.startswith("20250305")]

    def split_session(arr):
        n = len(arr)
        # Susunan blok berurutan:
        # 0..15% -> val, 15..55% -> train, 55..70% -> test (banyak shadow & zero-depth di 20250305!), 70..100% -> train
        i1 = int(0.15 * n)
        i2 = int(0.55 * n)
        i3 = int(0.70 * n)
        val_k = arr[:i1]
        test_k = arr[i2:i3]
        train_k = arr[i1:i2] + arr[i3:]
        return train_k, val_k, test_k

    tr1, va1, te1 = split_session(d227)
    tr2, va2, te2 = split_session(d305)
    splits = {
        "train": tr1 + tr2,
        "val": va1 + va2,
        "test": te1 + te2,
    }

    for base in (RGB_ROOT, RGBD_ROOT):
        for sp in splits:
            (base / "images" / sp).mkdir(parents=True, exist_ok=True)
            (base / "labels" / sp).mkdir(parents=True, exist_ok=True)
            for old_f in (base / "images" / sp).glob("*.png"):
                old_f.unlink()
            for old_f in (base / "labels" / sp).glob("*.txt"):
                old_f.unlink()

    meta_records = []
    summary = {}
    for sp, keys in splits.items():
        n_dark = 0
        n_zhigh = 0
        for k in keys:
            bgr = cv2.imread(str(img_map[k]), cv2.IMREAD_COLOR)
            depth_mm = np.load(dep_map[k])
            lbl_txt = lbl_map[k].read_text(encoding="utf-8").strip()

            # Hitung statistik kondisi citra untuk evaluasi terstratifikasi
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            dark_pct = float((gray < 55).mean() * 100.0)
            z_pct = float((depth_mm == 0).mean() * 100.0)
            if dark_pct >= 10.0:
                n_dark += 1
            if z_pct >= 12.0:
                n_zhigh += 1

            d_u8 = encode_depth_u8(depth_mm)
            # Simpan urutan [R, G, B, D_u8] karena Format._format_img Ultralytics hanya membalik BGR->RGB jika ch==3
            rgbd = np.dstack([bgr[:, :, ::-1], d_u8])

            cv2.imwrite(str(RGB_ROOT / "images" / sp / f"{k}.png"), bgr)
            cv2.imwrite(str(RGBD_ROOT / "images" / sp / f"{k}.png"), rgbd)
            (RGB_ROOT / "labels" / sp / f"{k}.txt").write_text(lbl_txt + "\n", encoding="utf-8")
            (RGBD_ROOT / "labels" / sp / f"{k}.txt").write_text(lbl_txt + "\n", encoding="utf-8")

            meta_records.append({
                "key": k,
                "split": sp,
                "session": k.split("_")[0],
                "dark_pct": round(dark_pct, 2),
                "zero_depth_pct": round(z_pct, 2),
                "is_shadow": dark_pct >= 10.0,
                "is_high_zero": z_pct >= 12.0,
            })
        summary[sp] = {"total": len(keys), "shadow_cand": n_dark, "high_zero_depth": n_zhigh}

    # Tulis YAML dataset (tanpa path absolut agar portabel lintas laptop/OneDrive)
    (RGB_ROOT / "data.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "channels: 3\n"
        "names:\n"
        "  0: pothole\n",
        encoding="utf-8",
    )
    (RGBD_ROOT / "data.yaml").write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "channels: 4\n"
        "names:\n"
        "  0: pothole\n",
        encoding="utf-8",
    )

    META_PATH.write_text(json.dumps({"summary": summary, "records": meta_records}, indent=2), encoding="utf-8")
    print("Dataset prepared successfully!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
