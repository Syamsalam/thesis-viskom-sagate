"""Analisis statistik berpasangan atas skor per foto yang sudah tersimpan (tanpa inferensi ulang).

Membaca metrics/m4_target/per_image.csv (M0, M1, M4 pilot 30 epoch) dan pairs.csv, lalu menghitung:
- selisih rata-rata berpasangan dengan CI 95% bootstrap per foto dan arah selisih per sesi akuisisi,
- uji kesetaraan (non-inferiority) terhadap margin yang ditetapkan,
- hubungan selisih M4-M0 dengan fraksi zero-depth (menguji mekanisme validity gate),
- ukuran efek minimum yang dapat dideteksi dan jumlah foto yang dibutuhkan.
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

METRICS = Path(__file__).resolve().parents[1] / "metrics"
SRC = METRICS / "m4_target"
OUT = METRICS / "penilaian_adil"
FIELDS = ("iou", "dice", "recall_px", "bf1")
COMPARISONS = (("M4", "M0"), ("M4", "M1"), ("M1", "M0"))
GROUPS = ("all", "dry_lit", "uncertain", "wet", "shadow", "shadow_wet")
SESSION_GAP_MIN = 10
NONINF_MARGIN = -0.01
Z_ALPHA, Z_POWER = 1.959964, 0.841621


def load_scores():
    scores, condition = defaultdict(dict), {}
    with (SRC / "per_image.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            scores[row["model"]][row["key"]] = {field: float(row[field]) for field in FIELDS}
            condition[row["key"]] = row["condition"]
    with (SRC / "pairs.csv").open(encoding="utf-8") as stream:
        depth = {row["key"]: row for row in csv.DictReader(stream) if row["key"] in condition}
    return scores, condition, depth


def sessions(keys):
    stamps = sorted((datetime.strptime(key, "%Y%m%d_%H%M%S"), key) for key in keys)
    labels, current, previous = {}, 0, None
    for stamp, key in stamps:
        if previous is not None and (stamp - previous).total_seconds() > SESSION_GAP_MIN * 60:
            current += 1
        labels[key], previous = current, stamp
    return labels


def photo_bootstrap(diffs, rng, iterations):
    # Bootstrap per foto mengasumsikan foto independen; dengan frame berurutan CI sebenarnya lebih lebar.
    if len(diffs) < 2:
        return None, None
    means = diffs[rng.integers(0, len(diffs), (iterations, len(diffs)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def session_direction(diffs, clusters):
    means = [float(diffs[clusters == cid].mean()) for cid in np.unique(clusters)]
    return {"positive": sum(m > 0 for m in means), "negative": sum(m < 0 for m in means),
            "sizes": [int((clusters == cid).sum()) for cid in np.unique(clusters)]}


def sign_flip_p(diffs, rng, iterations):
    observed = abs(diffs.mean())
    flips = rng.choice((-1.0, 1.0), size=(iterations, len(diffs)))
    return float((np.abs((flips * diffs).mean(axis=1)) >= observed - 1e-12).mean())


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarise(diffs, clusters, rng, iterations):
    lo, hi = photo_bootstrap(diffs, rng, iterations)
    sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else None
    return {
        "n": int(len(diffs)),
        "sessions": int(len(np.unique(clusters))),
        "mean_diff": float(diffs.mean()),
        "ci95_photo_bootstrap": [lo, hi],
        "session_mean_direction": session_direction(diffs, clusters),
        "wins": int((diffs > 1e-9).sum()),
        "ties": int((np.abs(diffs) <= 1e-9).sum()),
        "losses": int((diffs < -1e-9).sum()),
        "p_sign_flip_per_photo": sign_flip_p(diffs, rng, iterations) if len(diffs) > 1 else None,
        "sd_diff": sd,
        "noninferior_at_margin": bool(lo is not None and lo > NONINF_MARGIN),
    }


def main(iterations, seed):
    rng = np.random.default_rng(seed)
    scores, condition, depth = load_scores()
    keys = sorted(condition)
    session_of = sessions(keys)
    report = {
        "source": "metrics/m4_target/per_image.csv (M0/M1/M4 pilot 30 epoch, 1 seed)",
        "session_gap_minutes": SESSION_GAP_MIN,
        "n_sessions_test": len(set(session_of.values())),
        "noninferiority_margin": NONINF_MARGIN,
        "bootstrap_iterations": iterations,
        "comparisons": {},
        "mechanism": {},
        "sample_size": {},
    }
    for proposed, reference in COMPARISONS:
        name = f"{proposed}_minus_{reference}"
        report["comparisons"][name] = {}
        for group in GROUPS:
            subset = [key for key in keys if group == "all" or condition[key] == group]
            clusters = np.array([session_of[key] for key in subset])
            report["comparisons"][name][group] = {
                field: summarise(np.array([scores[proposed][k][field] - scores[reference][k][field] for k in subset]),
                                 clusters, rng, iterations)
                for field in FIELDS
            }

    diff_iou = np.array([scores["M4"][k]["iou"] - scores["M0"][k]["iou"] for k in keys])
    frame_zero = np.array([float(depth[k]["zero_pct"]) for k in keys])
    pothole_invalid = np.array([100.0 - float(depth[k]["pothole_valid_pct"]) for k in keys])
    high = frame_zero >= 12.0
    report["mechanism"] = {
        "spearman_frame_zero_vs_M4_minus_M0_iou": spearman(frame_zero, diff_iou),
        "spearman_pothole_invalid_vs_M4_minus_M0_iou": spearman(pothole_invalid, diff_iou),
        "pothole_invalid_pct_median": float(np.median(pothole_invalid)),
        "photos_with_pothole_invalid_ge_5pct": int((pothole_invalid >= 5.0).sum()),
        "high_zero_ge_12pct": {"n": int(high.sum()), "mean_M4_minus_M0_iou": float(diff_iou[high].mean())},
        "low_zero_lt_12pct": {"n": int((~high).sum()), "mean_M4_minus_M0_iou": float(diff_iou[~high].mean())},
    }

    for group in ("all", "wet", "dry_lit"):
        sd = report["comparisons"]["M4_minus_M0"][group]["iou"]["sd_diff"]
        n = report["comparisons"]["M4_minus_M0"][group]["iou"]["n"]
        report["sample_size"][group] = {
            "sd_paired_iou_diff": sd,
            "n_current": n,
            "mde_iou_80pct_power_current_n": (Z_ALPHA + Z_POWER) * sd / np.sqrt(n),
            "n_needed_for_delta": {
                str(delta): int(np.ceil(((Z_ALPHA + Z_POWER) * sd / delta) ** 2)) for delta in (0.01, 0.02, 0.03)
            },
        }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "statistik_berpasangan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Hasil:", OUT / "statistik_berpasangan.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    main(args.iterations, args.seed)
