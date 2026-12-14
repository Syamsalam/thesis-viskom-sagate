"""Audit pasangan PothRGBD dan evaluasi kondisi pada split test pilot yang tetap."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from prepare_pothrgbd import (
    D_MAX_MM, D_MIN_MM, META_PATH, RAW_ROOT, RGBD_ROOT, RGB_ROOT, ROOT, encode_depth_u8,
)


OUT = ROOT / "02_HASIL_PENELITIAN_FINAL/metrics/m4_target"
MANIFEST = META_PATH.with_name("pothrgbd_test_conditions.csv")
CONDITIONS = ("dry_lit", "shadow", "wet", "shadow_wet", "uncertain")
RUNS = {"M0": "M0_rgb_only", "M1": "M1_early_fusion", "M4": "M4_vg_sa_gate"}
PIXEL_METRICS = ("iou", "dice", "recall_px", "bf1")
SOURCES = (("images/images", "*.jpg", "_color_"), ("depths/depths", "*.npy", "_depth"),
           ("labels/labels", "*.txt", "_color_"))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(field for row in rows for field in row))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inventory():
    sources = []
    for folder, pattern, separator in SOURCES:
        index = defaultdict(list)
        for path in sorted((RAW_ROOT / folder).glob(pattern)):
            index[path.stem.split(separator, 1)[0]].append(path)
        sources.append(index)
    records = json.loads(META_PATH.read_text(encoding="utf-8"))["records"]
    splits = {record["key"]: record["split"] for record in records}
    if not splits or len(splits) != len(records) or set(splits.values()) != {"train", "val", "test"}:
        raise ValueError("Metadata split kosong, memiliki ID ganda, atau split tidak dikenal")
    return sources, splits


def pixel_issues(bgr, depth_mm, prepared_bgr, prepared_rgbd):
    if bgr is None or depth_mm is None or prepared_bgr is None or prepared_rgbd is None:
        return ["unreadable_image_or_depth"]
    if depth_mm.ndim != 2 or bgr.shape != (*depth_mm.shape, 3):
        return ["source_shape_mismatch"]
    issues = []
    if not np.array_equal(prepared_bgr, bgr):
        issues.append("prepared_rgb_mismatch")
    if prepared_rgbd.shape != (*depth_mm.shape, 4) or prepared_rgbd.dtype != np.uint8:
        issues.append("prepared_rgbd_format")
    else:
        if not np.array_equal(prepared_rgbd[:, :, :3], bgr[:, :, ::-1]):
            issues.append("rgbd_colour_mismatch")
        if not np.array_equal(prepared_rgbd[:, :, 3], encode_depth_u8(depth_mm)):
            issues.append("rgbd_depth_mismatch")
    return issues


def depth_edges(depth_mm, valid):
    depth = depth_mm.astype(np.int32)
    edges = np.zeros_like(valid)
    for axis, kernel_shape in ((1, (1, 9)), (0, (9, 1))):
        interior = cv2.erode(valid.astype(np.uint8), np.ones(kernel_shape, dtype=np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        change = np.roll(depth, 4, axis) - np.roll(depth, -4, axis)
        edges |= interior & (np.abs(change) >= 10)
    return edges


def edge_check(bgr, edges):
    radius = 12
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    nearby = cv2.dilate(cv2.Canny(gray, 50, 150), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    rows, cols = np.nonzero(edges[radius:-radius, radius:-radius])
    if len(rows) < 50:
        return {"edge_n": len(rows)}
    rows, cols = rows + radius, cols + radius
    aligned = nearby[rows, cols].mean()
    control = np.mean([nearby[rows + dy, cols + dx].mean() for dy, dx in
                       ((0, radius), (0, -radius), (radius, 0), (-radius, 0))])
    return {"edge_n": len(rows), "edge_hit": round(float(aligned), 5),
            "edge_hit_minus_shift": round(float(aligned - control), 5)}


def inspect_pair(key, split, sources):
    groups = [index.get(key, []) for index in sources]
    row = {"key": key, "split": split, **{name: len(paths) for name, paths in
           zip(("n_photo", "n_depth", "n_label"), groups)}}
    issues = [f"{name}_count_{len(paths)}" for name, paths in zip(("photo", "depth", "label"), groups)
              if len(paths) != 1]
    if issues:
        return row, issues
    photo_path, depth_path, label_path = [paths[0] for paths in groups]
    bgr = cv2.imread(str(photo_path), cv2.IMREAD_COLOR)
    try:
        depth_mm = np.load(depth_path, allow_pickle=False)
        text = label_path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError, EOFError) as exc:
        return row, [f"unreadable_source_{type(exc).__name__}"]
    row["instances_gt"] = len(text.splitlines())
    row["photo_hw"] = "x".join(map(str, bgr.shape[:2])) if bgr is not None else ""
    row["depth_hw"] = "x".join(map(str, depth_mm.shape))
    row["depth_dtype"] = str(depth_mm.dtype)
    if not text and split == "excluded":
        issues.append("empty_source_label")
    if bgr is None or depth_mm.ndim != 2 or bgr.shape[:2] != depth_mm.shape:
        return row, issues + ["source_shape_mismatch"]
    if depth_mm.dtype != np.uint16:
        return row, issues + ["not_uint16_mm"]
    row["rgb_sha256"] = hashlib.sha256(bgr.tobytes()).hexdigest()
    row["depth_sha256"] = hashlib.sha256(depth_mm.tobytes()).hexdigest()
    valid = (depth_mm >= D_MIN_MM) & (depth_mm <= D_MAX_MM)
    roi = np.zeros(depth_mm.shape, dtype=np.uint8)
    for line in text.splitlines():
        try:
            label, *coords = line.split()
            points = np.array(coords, dtype=np.float32).reshape(-1, 2)
            if label != "0" or len(points) < 3 or not ((points >= 0) & (points <= 1)).all():
                raise ValueError("invalid polygon")
        except ValueError:
            return row, issues + ["invalid_source_polygon"]
        contour = np.rint(points * depth_mm.shape[::-1]).astype(np.int32)
        cv2.fillPoly(roi, [contour], 1)
    row["zero_pct"] = round(100 * float((depth_mm == 0).mean()), 3)
    row["valid_pct"] = round(100 * float(valid.mean()), 3)
    row["nonzero_out_of_range_pct"] = round(100 * float(((depth_mm != 0) & ~valid).mean()), 3)
    if roi.any():
        row["pothole_valid_pct"] = round(100 * float(valid[roi != 0].mean()), 3)
    elif text:
        return row, issues + ["empty_rasterized_polygon"]
    row.update(edge_check(bgr, depth_edges(depth_mm, valid)))
    if split != "excluded":
        rgb = cv2.imread(str(RGB_ROOT / "images" / split / f"{key}.png"), cv2.IMREAD_UNCHANGED)
        rgbd = cv2.imread(str(RGBD_ROOT / "images" / split / f"{key}.png"), cv2.IMREAD_UNCHANGED)
        issues.extend(pixel_issues(bgr, depth_mm, rgb, rgbd))
        for base in (RGB_ROOT, RGBD_ROOT):
            target = base / "labels" / split / f"{key}.txt"
            if not target.is_file() or target.read_text(encoding="utf-8").strip() != text:
                issues.append(f"{base.name}_label_mismatch")
    return row, issues


def distribution(rows, field):
    values = [row[field] for row in rows if field in row]
    return {"n": len(values), **{name: round(float(np.percentile(values, q)), 4) for name, q in
            (("min", 0), ("q25", 25), ("median", 50), ("q75", 75), ("max", 100))}} if values else {"n": 0}


def save_sheet(path, tiles, cols):
    tiles = list(tiles)
    tiles.extend(np.zeros_like(tiles[0]) for _ in range(-len(tiles) % cols))
    sheet = np.vstack([np.hstack(tiles[start:start + cols]) for start in range(0, len(tiles), cols)])
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Gagal menulis {path}")


def tile(image, label):
    thumb = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
    thumb = cv2.copyMakeBorder(thumb, 0, 23, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(thumb, label, (4, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return thumb


def review_sheets(out, test, sources):
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(test), 25):
        tiles = []
        for number, row in enumerate(test[start:start + 25], start + 1):
            key = row["key"]
            frame = cv2.imread(str(sources[0][key][0]))
            tiles.append(tile(frame, f"{number:03d}  {key}"))
        save_sheet(out / f"rgb_{start // 25 + 1:02d}.jpg", tiles, 5)
    ranked = sorted((row for row in test if "edge_hit_minus_shift" in row),
                    key=lambda row: row["edge_hit_minus_shift"])
    if not ranked:
        return
    tiles = []
    for row in ranked[:3] + ranked[-3:]:
        key = row["key"]
        frame = cv2.imread(str(sources[0][key][0]))
        depth = np.load(sources[1][key][0], allow_pickle=False)
        encoded = encode_depth_u8(depth)
        edges = depth_edges(depth, encoded > 0)
        low, high = np.percentile(depth[encoded > 0], [2, 98])
        contrast = np.clip((depth.astype(float) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
        colour = cv2.applyColorMap(contrast, cv2.COLORMAP_TURBO)
        colour[encoded == 0] = 0
        overlay = frame.copy()
        overlay[edges] = (255, 0, 255)
        tiles.extend((tile(frame, key), tile(colour, "Depth: invalid = black"),
                      tile(overlay, f"Depth edges; delta={row['edge_hit_minus_shift']:+.3f}")))
    save_sheet(out / "alignment.jpg", tiles, 3)


def audit(out):
    sources, splits = inventory()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in sorted(set(splits).union(*sources)):
        row, issues = inspect_pair(key, splits.get(key, "excluded"), sources)
        row["issues"] = ";".join(issues)
        rows.append(row)
    write_rows(out / "pairs.csv", rows)
    extra = {}
    for split in ("train", "val", "test"):
        expected = {key for key, group in splits.items() if group == split}
        for base in (RGB_ROOT, RGBD_ROOT):
            for folder, pattern in (("images", "*.png"), ("labels", "*.txt")):
                paths = (base / folder / split).glob(pattern)
                unexpected = sorted({path.stem for path in paths} - expected)
                if unexpected:
                    extra[f"{base.name}/{folder}/{split}"] = unexpected
    by_split = {}
    for split in ("train", "val", "test", "excluded"):
        group = [row for row in rows if row["split"] == split]
        by_split[split] = {"n": len(group), "issues": dict(Counter(row["issues"] for row in group if row["issues"])),
                           "clean": sum(not row["issues"] for row in group),
                           **{field: distribution(group, field) for field in
                              ("zero_pct", "nonzero_out_of_range_pct", "valid_pct", "pothole_valid_pct", "edge_hit_minus_shift")}}
    repeated = {}
    for field in ("rgb_sha256", "depth_sha256"):
        by_hash = defaultdict(list)
        for row in rows:
            if row["split"] != "excluded" and field in row:
                by_hash[row[field]].append(row["key"])
        repeated[field] = [keys for keys in by_hash.values() if len(keys) > 1]
    summary = {"raw_counts": [sum(map(len, index.values())) for index in sources], "unique_keys": len(rows),
               "split": by_split, "unexpected_prepared_keys": extra, "repeated_pixel_content": repeated}
    write_json(out / "audit.json", summary)
    print("Audit:", {name: (value["n"], value["issues"]) for name, value in by_split.items()}, flush=True)
    if extra or any(row["issues"] for row in rows if row["split"] != "excluded"):
        raise ValueError(f"Pasangan split pilot tidak lolos audit. Lihat {out / 'pairs.csv'}")
    review_sheets(out / "review", [row for row in rows if row["split"] == "test"], sources)
    return summary


def load_conditions(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    conditions = {row["key"]: row["condition"] for row in rows}
    if (len(rows) != len(conditions) or set(conditions) != set(keys) or
            any(row["condition"] not in CONDITIONS or not row["rgb_evidence"].strip() for row in rows)):
        raise ValueError("Manifest harus memuat tepat satu kondisi dan alasan untuk setiap ID test")
    return conditions


def load_model(name, checkpoint, device):
    import torch
    from vg_sa_gate_model import DualBranchYOLO26Seg, VGSAGate

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = saved["model"].float().to(device).eval()
    args = saved["train_args"]
    if args["name"] != RUNS[name]:
        raise ValueError(f"Asal checkpoint salah untuk {name}: {args['name']}")
    info = {"path": checkpoint.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "run": args["name"], "seed": args["seed"], "class": type(model).__name__}
    if name == "M4":
        gates = [getattr(model, f"gate_p{level}", None) for level in (3, 4, 5)]
        mode = getattr(model, "fusion_mode", "vg_sa_gate")
        dropout = float(getattr(model, "depth_dropout_p", 0.0))
        if (not isinstance(model, DualBranchYOLO26Seg) or mode != "vg_sa_gate" or dropout != 0.0 or
                not all(isinstance(gate, VGSAGate) and getattr(gate, "use_sep", True) and
                        getattr(gate, "use_mvalid_bias", True) for gate in gates)):
            raise ValueError("Checkpoint bukan M4 penuh tanpa random depth-dropout")
        info.update(fusion_mode=mode, gates=[type(gate).__name__ for gate in gates],
                    depth_dropout_p=dropout, legacy_dropout_default=not hasattr(model, "depth_dropout_p"))
    return model, info


def predict_test_frame(model, name, key, device):
    import torch
    from run_pilot_s4 import infer_binary_mask, rasterize_gt_mask

    base = RGB_ROOT if name == "M0" else RGBD_ROOT
    image = cv2.imread(str(base / "images/test" / f"{key}.png"), cv2.IMREAD_UNCHANGED)
    if name == "M0":
        image = image[:, :, ::-1]
    height, width = image.shape[:2]
    truth = rasterize_gt_mask(base / "labels/test" / f"{key}.txt", height, width)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
    with torch.inference_mode():
        pred = infer_binary_mask(model, tensor, conf=0.25)
    return image, truth, pred


def pixel_score(model, name, key, device):
    _, truth, pred = predict_test_frame(model, name, key, device)
    return mask_scores(truth, pred)


def mask_scores(truth, pred):
    from run_pilot_s4 import boundary_f1

    inter = int((pred & truth).sum())
    gt_px, pred_px = int(truth.sum()), int(pred.sum())
    union = gt_px + pred_px - inter
    return {"gt_px": gt_px, "pred_px": pred_px, "inter_px": inter,
            "iou": inter / union if union else 1.0, "dice": 2 * inter / (pred_px + gt_px) if union else 1.0,
            "recall_px": inter / gt_px if gt_px else None, "bf1": boundary_f1(pred, truth, tol_px=3)}


def instance_scores(checkpoint, base, conditions, device, out, name):
    from ultralytics import YOLO
    from ultralytics.models.yolo.segment import SegmentationValidator
    from ultralytics.utils.metrics import ap_per_class

    grouped = {}

    class ConditionValidator(SegmentationValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.frame_keys = []

        def update_metrics(self, preds, batch):
            self.frame_keys.extend(Path(path).stem for path in batch["im_file"])
            super().update_metrics(preds, batch)

        def get_stats(self):
            if len(self.frame_keys) != len(conditions) or set(self.frame_keys) != set(conditions):
                raise ValueError("ID yang dilihat validator tidak cocok dengan manifest test")
            stats = self.metrics.stats
            for group in ("all", *CONDITIONS):
                indices = [index for index, key in enumerate(self.frame_keys) if group == "all" or conditions[key] == group]
                if not indices:
                    grouped[group] = {field: None for field in ("mask_mAP50", "mask_mAP50_95", "mask_R")}
                    continue
                matched, conf, pred_cls, true_cls = [np.concatenate([stats[field][index] for index in indices])
                                                      for field in ("tp_m", "conf", "pred_cls", "target_cls")]
                if not len(true_cls):
                    grouped[group] = {field: None for field in ("mask_mAP50", "mask_mAP50_95", "mask_R")}
                    continue
                result = ap_per_class(matched, conf, pred_cls, true_cls, names=self.names)
                ap = result[5]
                grouped[group] = {"mask_mAP50": float(ap[:, 0].mean()), "mask_mAP50_95": float(ap.mean()),
                                  "mask_R": float(result[3].mean())}
            return super().get_stats()

    if any((base / "images/test").glob("*.npy")):
        raise ValueError(f"Cache NPY tidak diaudit pada {base}; validator harus membaca PNG asli")
    result = YOLO(str(checkpoint)).val(validator=ConditionValidator, data=(base / "data.yaml").as_posix(),
                                       split="test", imgsz=640, rect=True, batch=16, workers=0, device=str(device),
                                       conf=0.001, iou=0.7, half=False, augment=False, cache=False, plots=False,
                                       save_json=False, save_txt=False, project=(out / "val").as_posix(),
                                       name=name, exist_ok=True, verbose=False)
    if not np.allclose([grouped["all"]["mask_mAP50"], grouped["all"]["mask_mAP50_95"]],
                       [result.seg.map50, result.seg.map], rtol=0, atol=1e-8):
        raise ValueError("Agregasi per ID tidak mereproduksi AP resmi pada keseluruhan test")
    return grouped


def mean_field(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


def evaluate(out, manifest):
    import torch
    import ultralytics

    audit(out)
    with (out / "pairs.csv").open(encoding="utf-8", newline="") as stream:
        pairs = {row["key"]: row for row in csv.DictReader(stream) if row["split"] == "test"}
    conditions = load_conditions(manifest, pairs)
    meta = {row["key"]: row for row in json.loads(META_PATH.read_text(encoding="utf-8"))["records"]}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "device": str(device),
              "torch": str(torch.__version__), "ultralytics": ultralytics.__version__, "test_depth_corruption": False,
              "pixel_conf": 0.25, "boundary_tol_px": 3, "val_conf": 0.001, "val_imgsz": 640,
              "checkpoints": {}, "conditions": {}}
    results = {}
    all_rows = []
    for name, run in RUNS.items():
        print(f"Inferensi {name}: {len(conditions)} frame asli pada {device}", flush=True)
        checkpoint = ROOT / "02_HASIL_PENELITIAN_FINAL/runs" / run / "weights/best.pt"
        model, report["checkpoints"][name] = load_model(name, checkpoint, device)
        scores = {key: pixel_score(model, name, key, device) for key in sorted(conditions)}
        all_rows.extend({"key": key, "condition": conditions[key], "model": name, **score} for key, score in scores.items())
        del model
        base = RGB_ROOT if name == "M0" else RGBD_ROOT
        results[name] = scores, instance_scores(checkpoint, base, conditions, device, out, name)
    for group in ("all", *CONDITIONS):
        keys = [key for key, condition in conditions.items() if group == "all" or condition == group]
        summary = {"n": len(keys), "instances": sum(int(pairs[key]["instances_gt"]) for key in keys),
                   "negative_frames": sum(not int(pairs[key]["instances_gt"]) for key in keys),
                   "dark_proxy_n": sum(meta[key]["is_shadow"] for key in keys),
                   "high_zero_proxy_n": sum(meta[key]["is_high_zero"] for key in keys), "models": {}, "paired": {}}
        for name, (scores, aps) in results.items():
            rows = [scores[key] for key in keys]
            summary["models"][name] = {**{field: mean_field(rows, field) for field in PIXEL_METRICS}, **aps[group]}
        for baseline in ("M0", "M1"):
            differences = []
            for key in keys:
                proposed, reference = results["M4"][0][key], results[baseline][0][key]
                differences.append({field: proposed[field] - reference[field] if proposed[field] is not None else None
                                    for field in PIXEL_METRICS})
            summary["paired"][f"M4_minus_{baseline}"] = {field: mean_field(differences, field) for field in PIXEL_METRICS}
        report["conditions"][group] = summary
    write_rows(out / "per_image.csv", all_rows)
    write_json(out / "evaluation.json", report)
    print("Hasil:", out / "evaluation.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "evaluate"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.action == "audit":
        audit(args.out)
    else:
        evaluate(args.out, args.manifest)