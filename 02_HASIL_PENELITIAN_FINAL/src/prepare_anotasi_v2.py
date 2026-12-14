"""Bangun view PothRGBD dengan label instance hasil review, tanpa mengganti label asli atau memakai cache lama."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dataset_paths import DATA_DIR, ROOT
from evaluate_target_s4 import write_rows
from prepare_pothrgbd_plane import index_sources, polygon_mask

DECISIONS = ROOT / "02_HASIL_PENELITIAN_FINAL/metrics/review_anotasi_v2/keputusan.json"
REVISION_FILE = "revisi_anotasi.json"
DATASETS = ("pothrgbd_rgb", "pothrgbd_rgbd", "pothrgbd_rgbd_plane")
SPLITS = ("train", "val", "test")


def label_hash(text):
    return hashlib.sha256((text.strip() + "\n").encode("utf-8")).hexdigest()


def split_hash(hashes):
    return hashlib.sha256("".join(f"{key} {hashes[key]}\n" for key in sorted(hashes)).encode("ascii")).hexdigest()


def check_yolo(text, key):
    if not text.strip():
        raise ValueError(f"{key}: label kosong pada split anotasi positif")
    for line in text.splitlines():
        cls, *coords = line.split()
        if cls != "0" or len(coords) < 6 or len(coords) % 2:
            raise ValueError(f"{key}: baris YOLO-seg tidak valid")
        xy = np.array(coords, dtype=np.float32).reshape(-1, 2)
        if not ((xy >= 0) & (xy <= 1)).all() or cv2.contourArea(xy) == 0:
            raise ValueError(f"{key}: koordinat tidak valid atau area poligon nol")


def link(src, dst):
    if not src.exists():
        raise FileNotFoundError(src)
    dst.symlink_to(os.path.relpath(src, dst.parent), target_is_directory=src.is_dir())


def build(source, out):
    source, out = source.resolve(), out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Folder keluaran harus baru: {out}")
    rev = json.loads(DECISIONS.read_text())
    records = json.loads((source / "pothrgbd_meta.json").read_text())["records"]
    keys = {r["key"]: r["split"] for r in records}
    if len(keys) != len(records) or set(keys.values()) != set(SPLITS) or not rev["changes"].keys() <= keys.keys():
        raise ValueError("ID/split metadata tidak cocok dengan revisi")
    raw = index_sources(source / "PothRGBD_raw")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".build-anotasi-") as tmp:
        stage = Path(tmp)
        for split in SPLITS:
            (stage / "labels" / split).mkdir(parents=True)
        for name in DATASETS:
            view = stage / name
            (view / "labels").mkdir(parents=True)
            shutil.copyfile(source / name / "data.yaml", view / "data.yaml")
            for split in SPLITS:
                # Direktori images nyata agar resolver YAML tidak kembali ke label v1.
                (view / "images" / split).mkdir(parents=True)
                link(stage / "labels" / split, view / "labels" / split)
        for rel in ("pothrgbd_meta.json", "weights", "pothrgbd_rgbd_plane/plane_meta.json"):
            link(source / rel, stage / rel)
        if (source / "pothrgbd_test_conditions.csv").is_file():
            link(source / "pothrgbd_test_conditions.csv", stage / "pothrgbd_test_conditions.csv")

        audit, missing = [], []
        for key, split in sorted(keys.items()):
            paths = raw.get(key, {}).get("label", [])
            if len(paths) != 1:
                raise ValueError(f"{key}: butuh satu label sumber, ditemukan {len(paths)}")
            old = paths[0].read_text(encoding="utf-8").strip()
            check_yolo(old, key)
            rel = Path("labels") / split / f"{key}.txt"
            img = Path("images") / split / f"{key}.png"
            for name in DATASETS:
                p = source / name / rel
                if not p.exists() and not p.is_symlink():
                    missing.append({"key": key, "split": split, "modalitas": name, "label_sumber": paths[0].name})
                elif p.read_text(encoding="utf-8").strip() != old:
                    raise ValueError(f"Salinan label berbeda dari raw: {p}")
                link(source / name / img, stage / name / img)
            new = old
            n_old = len(old.splitlines())
            status = "perlu_review_multi" if n_old > 1 else "tidak_diubah_belum_direview_visual"
            if key in rev["changes"]:
                fix = rev["changes"][key]
                new = (DECISIONS.parent / rel).read_text(encoding="utf-8").strip()
                check_yolo(new, key)
                if (split, n_old, len(new.splitlines()), label_hash(old), label_hash(new)) != (
                    fix["split"], fix["before"], fix["after"], fix["before_sha256"], fix["after_sha256"]
                ):
                    raise ValueError(f"{key}: label tidak cocok dengan keputusan")
                rgb = cv2.imread(str(source / DATASETS[0] / img), cv2.IMREAD_COLOR)
                if rgb is None or hashlib.sha256(rgb.tobytes()).hexdigest() != fix["rgb_bgr_sha256"]:
                    raise ValueError(f"{key}: foto berbeda dari yang ditinjau")
                for text, count in ((old, fix["mask_before_px"]), (new, fix["mask_after_px"])):
                    if int(polygon_mask(text, *rgb.shape[:2]).sum()) != count:
                        raise ValueError(f"{key}: luas raster berbeda dari pratinjau")
                status = "kontur_disetujui_peneliti"
            (stage / rel).write_text(new + "\n", encoding="utf-8")
            audit.append({"key": key, "split": split, "before": n_old, "after": len(new.splitlines()),
                          "status": status, "before_sha256": label_hash(old), "after_sha256": label_hash(new)})
        for split in SPLITS:
            for ver in ("before", "after"):
                hashes = {r["key"]: r[f"{ver}_sha256"] for r in audit if r["split"] == split}
                if split_hash(hashes) != rev[f"split_sha256_{ver}"][split]:
                    raise ValueError(f"Sidik jari kumpulan label tidak cocok: {split}/{ver}")
        write_rows(stage / "audit_per_id.csv", audit)
        if missing:
            write_rows(stage / "salinan_v1_hilang.csv", missing)
        shutil.copyfile(DECISIONS, stage / REVISION_FILE)
        stage.rename(out)
    if missing:
        print(f"{len(missing)} salinan label tidak ada pada v1; dipulihkan dari raw di view. Lihat {out / 'salinan_v1_hilang.csv'}")
    print(f"{rev['revision']}: {len(audit)} label kanonis, {len(rev['changes'])} ID direvisi. Hasil: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Dataset v1 lengkap termasuk PothRGBD_raw")
    parser.add_argument("--out", type=Path, help="Folder baru (default: <data-dir>/anotasi_v2)")
    args = parser.parse_args()
    build(args.data_dir, args.out or args.data_dir / "anotasi_v2")
