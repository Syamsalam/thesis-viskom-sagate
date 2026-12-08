"""Verifikasi kesejajaran RGB-depth pada dataset pothrgbd_rgbd_plane dengan dua metode independen.

1. Scene (tanpa anotasi): korelasi silang ternormalisasi antara magnitudo gradien citra RGB dan
   magnitudo gradien selisih depth, untuk setiap pergeseran d = (dx, dy) dalam +-S piksel (depth diambil
   di posisi RGB + d). Dihitung untuk seluruh frame dan per petak 3x3; pergeseran yang berbeda antar-petak
   menandakan galat skala/rotasi, bukan sekadar translasi.
2. Area lubang (berbasis anotasi): rata-rata selisih depth di dalam poligon lubang dikurangi cincin jalan
   di sekitarnya. Lubang PothRGBD umumnya berbentuk mangkuk landai, sehingga metode ini hanya dipakai
   sebagai pembanding agregat, bukan estimasi per frame.

Peta skor dirata-ratakan lintas frame; puncaknya (sub-piksel) adalah estimasi pergeseran global.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from depth_plane import decode_plane_residual_u8
from prepare_pothrgbd import DATA_DIR, ROOT
from prepare_pothrgbd_plane import OUT_NAME, polygon_mask, ring_around

OUT = ROOT / "02_HASIL_PENELITIAN_FINAL/metrics/alignment_rgbd/sesudah_registrasi"
SEARCH = 24
TILES = 4


def _shrink(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0


def rgb_gradient(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    return cv2.GaussianBlur(mag, (0, 0), 2.0)


def depth_gradient(residual: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """|gradien| selisih depth (mm/px); nol di sekitar piksel tidak valid agar batas zero-depth tidak jadi tepi."""
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 1.5)
    smooth = cv2.GaussianBlur(residual * valid, (0, 0), 1.5) / np.maximum(weight, 1e-6)
    mag = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    ok = _shrink(valid, 5) & (weight > 0.9)
    return cv2.GaussianBlur(np.where(ok, mag, 0.0).astype(np.float32), (0, 0), 2.0)


def tile_slices(h: int, w: int) -> list[tuple[slice, slice, float, float]]:
    """Petak TILES x TILES di dalam batas SEARCH; kembalikan (rows, cols, pusat_x, pusat_y)."""
    ys = np.linspace(SEARCH, h - SEARCH, TILES + 1).astype(int)
    xs = np.linspace(SEARCH, w - SEARCH, TILES + 1).astype(int)
    return [(slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]), (xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2)
            for i in range(TILES) for j in range(TILES)]


def ncc_map(template_src: np.ndarray, image_src: np.ndarray, rows: slice, cols: slice) -> np.ndarray:
    template = template_src[rows, cols]
    image = image_src[rows.start - SEARCH:rows.stop + SEARCH, cols.start - SEARCH:cols.stop + SEARCH]
    if template.std() < 1e-6 or image.std() < 1e-6:
        return np.full((2 * SEARCH + 1, 2 * SEARCH + 1), np.nan, np.float32)
    return cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)


def area_contrast_map(residual: np.ndarray, valid: np.ndarray, pothole: np.ndarray) -> np.ndarray:
    ring = ring_around(pothole)
    ys, xs = np.nonzero(pothole | ring)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    window = (slice(y0, y1 + 2 * SEARCH), slice(x0, x1 + 2 * SEARCH))
    values = np.pad((residual * valid).astype(np.float32), SEARCH)[window]
    weights = np.pad(valid.astype(np.float32), SEARCH)[window]

    def mean_under(mask):
        t = mask[y0:y1, x0:x1].astype(np.float32)
        num = cv2.matchTemplate(values, t, cv2.TM_CCORR)
        den = cv2.matchTemplate(weights, t, cv2.TM_CCORR)
        return np.where(den >= 0.5 * t.sum(), num / np.maximum(den, 1e-6), np.nan)

    return mean_under(pothole) - mean_under(ring)


def peak(score: np.ndarray) -> dict:
    """Puncak peta skor dengan interpolasi parabola sub-piksel; z = (puncak - median) / MAD."""
    finite = score[np.isfinite(score)]
    if finite.size < 0.8 * score.size:
        return {"dx": None, "dy": None, "z": None, "value": None}
    filled = np.where(np.isfinite(score), score, finite.min())
    iy, ix = np.unravel_index(int(np.argmax(filled)), filled.shape)

    def refine(line, i):
        if 0 < i < len(line) - 1:
            denom = line[i - 1] - 2 * line[i] + line[i + 1]
            if denom < 0:
                return float(i - SEARCH + 0.5 * (line[i - 1] - line[i + 1]) / denom)
        return float(i - SEARCH)

    scale = 1.4826 * float(np.median(np.abs(finite - np.median(finite)))) + 1e-9
    return {"dx": refine(filled[iy, :], ix), "dy": refine(filled[:, ix], iy),
            "z": float((filled[iy, ix] - np.median(finite)) / scale), "value": float(filled[iy, ix]),
            "on_border": bool(ix in (0, 2 * SEARCH) or iy in (0, 2 * SEARCH))}


def analyse(task: tuple) -> dict:
    key, split, dataset = task
    image = cv2.imread(str(dataset / "images" / split / f"{key}.png"), cv2.IMREAD_UNCHANGED)
    residual, valid = decode_plane_residual_u8(image[:, :, 3])
    g_rgb = rgb_gradient(np.ascontiguousarray(image[:, :, 2::-1]))
    g_depth = depth_gradient(residual, valid)
    h, w = valid.shape
    whole = ncc_map(g_rgb, g_depth, slice(SEARCH, h - SEARCH), slice(SEARCH, w - SEARCH))
    tiles = [ncc_map(g_rgb, g_depth, rows, cols) for rows, cols, _, _ in tile_slices(h, w)]
    pothole = polygon_mask((dataset / "labels" / split / f"{key}.txt").read_text(encoding="utf-8"), h, w)
    area = area_contrast_map(residual, valid, pothole) if pothole.sum() >= 200 else None
    p = peak(whole)
    return {
        "key": key, "split": split,
        "scene_dx": p["dx"], "scene_dy": p["dy"], "scene_z": p["z"], "scene_ncc_peak": p["value"],
        "scene_ncc_zero": float(whole[SEARCH, SEARCH]) if np.isfinite(whole[SEARCH, SEARCH]) else None,
        "scene_on_border": p.get("on_border"),
        "_whole": whole, "_tiles": tiles, "_area": area,
    }


def nanmean_maps(maps: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(maps)
    count = np.isfinite(stack).sum(axis=0)
    return np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)


def tile_offsets(rows: list[dict]) -> list[dict]:
    tiles = []
    for t, (_, _, cx, cy) in enumerate(tile_slices(480, 640)):
        mean_map = nanmean_maps([r["_tiles"][t] for r in rows])
        p = peak(mean_map)
        tiles.append({"centre_x": cx, "centre_y": cy, "dx": p["dx"], "dy": p["dy"], "ncc_peak": p["value"],
                      "ncc_zero": float(mean_map[SEARCH, SEARCH]), "on_border": p.get("on_border")})
    return tiles


def fit_affine(tiles: list[dict], centre: tuple[float, float] = (320.0, 240.0)) -> dict:
    """Pasangkan dx, dy = c0 + c1*(x - cx) + c2*(y - cy) pada pusat petak (kuadrat terkecil)."""
    used = [t for t in tiles if t["dx"] is not None and not t["on_border"]]
    design = np.array([[1.0, t["centre_x"] - centre[0], t["centre_y"] - centre[1]] for t in used])
    fit = {"centre": list(centre), "tiles_used": len(used)}
    residuals = []
    for axis in ("dx", "dy"):
        target = np.array([t[axis] for t in used])
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        fit[axis] = [float(c) for c in coef]
        residuals.append(target - design @ coef)
    fit["tile_residual_rms_px"] = float(np.sqrt(np.mean(np.square(np.hypot(*residuals)))))
    return fit


def heatmap(score: np.ndarray, title: str, size: int = 250) -> np.ndarray:
    filled = np.nan_to_num(score, nan=float(np.nanmin(score)))
    norm = cv2.normalize(filled.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(norm, (size, size), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
    cell = size / score.shape[0]
    centre = int((SEARCH + 0.5) * cell)
    cv2.line(img, (centre, 0), (centre, size), (255, 255, 255), 1)
    cv2.line(img, (0, centre), (size, centre), (255, 255, 255), 1)
    iy, ix = np.unravel_index(int(np.argmax(filled)), filled.shape)
    cv2.circle(img, (int((ix + 0.5) * cell), int((iy + 0.5) * cell)), 6, (0, 0, 255), 2)
    canvas = np.full((size + 26, size, 3), 255, np.uint8)
    canvas[26:] = img
    cv2.putText(canvas, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def overlay(dataset: pathlib.Path, key: str, split: str) -> np.ndarray:
    """RGB + kontur poligon lubang (hijau) + kontur selisih depth > 15 mm (magenta), tanpa pergeseran."""
    image = cv2.imread(str(dataset / "images" / split / f"{key}.png"), cv2.IMREAD_UNCHANGED)
    residual, valid = decode_plane_residual_u8(image[:, :, 3])
    bgr = np.ascontiguousarray(image[:, :, 2::-1])
    pothole = polygon_mask((dataset / "labels" / split / f"{key}.txt").read_text(encoding="utf-8"), *valid.shape)
    deep = (cv2.GaussianBlur(residual * valid, (0, 0), 2.0) > 15.0) & valid
    for mask, colour in ((pothole, (0, 255, 0)), (deep, (255, 0, 255))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(bgr, contours, -1, colour, 2)
    cv2.putText(bgr, key, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)


def main(dataset: pathlib.Path, out: pathlib.Path, workers: int, limit: int):
    meta = json.loads((dataset / "plane_meta.json").read_text(encoding="utf-8"))
    records = meta["records"][:limit] if limit else meta["records"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(analyse, [(r["key"], r["split"], dataset) for r in records], chunksize=4))
    out.mkdir(parents=True, exist_ok=True)

    whole = nanmean_maps([r["_whole"] for r in rows])
    p_whole = peak(whole)
    tiles = tile_offsets(rows)
    train_tiles = tile_offsets([r for r in rows if r["split"] == "train"])
    registration = {
        "model": "affine_offset",
        "description": "Depth pada piksel RGB (x, y) diambil dari (x + dx, y + dy); dx/dy = c0 + c1*(x - cx) + c2*(y - cy)",
        "fit_split": "train",
        "fit_frames": sum(r["split"] == "train" for r in rows),
        "dataset": str(dataset),
        **fit_affine(train_tiles),
    }
    areas = [r["_area"] for r in rows if r["_area"] is not None and np.isfinite(r["_area"]).mean() >= 0.8]
    area_total = nanmean_maps([(a - np.nanmedian(a)) / (1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a))) + 1e-6)
                               for a in areas])
    p_area = peak(area_total)

    per_frame = [r for r in rows if r["scene_dx"] is not None]
    confident = [r for r in per_frame if r["scene_z"] >= 4.0 and not r["scene_on_border"]]
    dist = np.array([np.hypot(r["scene_dx"] - p_whole["dx"], r["scene_dy"] - p_whole["dy"]) for r in confident])
    magnitude = [np.hypot(t["dx"], t["dy"]) for t in tiles if t["dx"] is not None]
    summary = {
        "frames": len(rows),
        "search_px": SEARCH,
        "dataset_registration": meta.get("registration"),
        "scene_global": {"dx": p_whole["dx"], "dy": p_whole["dy"], "mean_ncc_peak": p_whole["value"],
                         "mean_ncc_zero": float(whole[SEARCH, SEARCH])},
        "scene_tile_offset_px": {"rms": float(np.sqrt(np.mean(np.square(magnitude)))), "max": float(np.max(magnitude))},
        "scene_tiles": tiles,
        "scene_affine_all": fit_affine(tiles),
        "scene_per_frame": {
            "confident_frames": len(confident),
            "median_dx": float(np.median([r["scene_dx"] for r in confident])) if confident else None,
            "median_dy": float(np.median([r["scene_dy"] for r in confident])) if confident else None,
            "pct_within_2px_of_global": round(100 * float((dist <= 2.0).mean()), 1) if confident else None,
        },
        "area_global": {"dx": p_area["dx"], "dy": p_area["dy"], "frames": len(areas)},
    }
    for split in ("train", "val", "test"):
        subset = [r["_whole"] for r in rows if r["split"] == split]
        if subset:
            p = peak(nanmean_maps(subset))
            summary.setdefault("scene_by_split", {})[split] = {"n": len(subset), "dx": p["dx"], "dy": p["dy"]}
    for session in sorted({r["key"][:8] for r in rows}):
        subset = [r["_whole"] for r in rows if r["key"].startswith(session)]
        p = peak(nanmean_maps(subset))
        summary.setdefault("scene_by_date", {})[session] = {"n": len(subset), "dx": p["dx"], "dy": p["dy"]}

    fields = [k for k in rows[0] if not k.startswith("_")]
    with (out / "per_frame.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out / "alignment.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "registration_affine.json").write_text(json.dumps(registration, indent=2) + "\n", encoding="utf-8")
    maps = [heatmap(whole, "scene NCC (rata-rata)"), heatmap(area_total, "area lubang (z rata-rata)")]
    cv2.imwrite(str(out / "global_score.png"), np.hstack(maps))
    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: r["key"])
    picks = [test[i] for i in np.linspace(0, len(test) - 1, 6).astype(int)] if len(test) >= 6 else test
    if picks:
        tiles_img = [overlay(dataset, r["key"], r["split"]) for r in picks]
        tiles_img += [np.zeros_like(tiles_img[0])] * (-len(tiles_img) % 3)
        grid = np.vstack([np.hstack(tiles_img[i:i + 3]) for i in range(0, len(tiles_img), 3)])
        cv2.imwrite(str(out / "overlay_test.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, default=DATA_DIR / OUT_NAME,
                        help="Folder hasil prepare_pothrgbd_plane.py (berisi plane_meta.json)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    main(args.dataset, args.out, args.workers, args.limit)
