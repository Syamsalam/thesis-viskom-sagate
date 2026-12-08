"""Encoding kanal depth PothRGBD sebagai selisih terhadap bidang jalan (mm) dalam uint8.

Bidang jalan dipaskan per frame secara robust (IRLS Tukey) pada kedalaman terbalik 1/Z, yang linear
terhadap koordinat piksel untuk bidang datar di depan kamera pinhole, sehingga intrinsik kamera tidak
diperlukan. Selisih r = Z - Z_bidang (mm) bernilai positif bila permukaan lebih jauh dari bidang jalan
(cekungan/lubang). Label anotasi tidak dipakai saat pemasangan bidang agar tidak bocor ke input model.
"""

from __future__ import annotations

import numpy as np

D_MIN_MM = 200.0
D_MAX_MM = 3000.0
# Encoding lama (abs_u8): 1..255 memetakan D_MIN..D_MAX, yaitu ~11 mm per level.
ABS_MM_PER_LEVEL = (D_MAX_MM - D_MIN_MM) / 254.0

# Encoding baru (plane_residual_u8): 0 = tidak valid, kode 1..255 = selisih -64..+190 mm, 1 mm per level.
PLANE_STEP_MM = 1.0
PLANE_ZERO_CODE = 65
PLANE_RES_MIN_MM = (1 - PLANE_ZERO_CODE) * PLANE_STEP_MM
PLANE_RES_MAX_MM = (255 - PLANE_ZERO_CODE) * PLANE_STEP_MM

FIT_STRIDE = 4
FIT_MIN_POINTS = 300
FIT_SIGMA_FLOOR_MM = 3.0


def valid_depth(depth_mm: np.ndarray) -> np.ndarray:
    return (depth_mm >= D_MIN_MM) & (depth_mm <= D_MAX_MM)


def _normalised_grid(h: int, w: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    return uu * (2.0 / (w - 1)) - 1.0, vv * (2.0 / (h - 1)) - 1.0


def fit_road_plane(depth_mm: np.ndarray, iterations: int = 12) -> dict | None:
    """Pasangkan 1/Z = a*u + b*v + c (u, v ternormalisasi ke [-1, 1], Z dalam meter) secara robust."""
    h, w = depth_mm.shape
    z = depth_mm[::FIT_STRIDE, ::FIT_STRIDE].astype(np.float64)
    ok = valid_depth(z)
    if int(ok.sum()) < FIT_MIN_POINTS:
        return None
    u, v = _normalised_grid(h, w, FIT_STRIDE)
    design = np.stack([u[ok], v[ok], np.ones(int(ok.sum()))], axis=1)
    z_m = z[ok] / 1000.0
    target = 1.0 / z_m
    weights = np.ones_like(target)
    for _ in range(iterations):
        sw = np.sqrt(weights)
        coef = np.linalg.lstsq(design * sw[:, None], target * sw, rcond=None)[0]
        inv_fit = design @ coef
        residual = np.where(inv_fit > 0, (z_m - 1.0 / np.maximum(inv_fit, 1e-9)) * 1000.0, np.inf)
        finite = np.isfinite(residual)
        centred = residual[finite] - np.median(residual[finite])
        sigma = max(1.4826 * float(np.median(np.abs(centred))), FIT_SIGMA_FLOOR_MM)
        scaled = np.clip(np.where(finite, residual, 0.0) / (4.685 * sigma), -1.0, 1.0)
        weights = np.where(finite & (np.abs(scaled) < 1.0), (1.0 - scaled**2) ** 2, 0.0)
        if weights.sum() < 3:
            return None
    return {
        "coef": [float(c) for c in coef],
        "sigma_mm": sigma,
        "inlier_frac": float((np.abs(residual) < 3.0 * sigma).mean()),
        "n_points": int(ok.sum()),
    }


def plane_residual_mm(depth_mm: np.ndarray, plane: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (selisih mm float32, mask valid). Piksel tidak valid bernilai 0 pada selisih."""
    valid = valid_depth(depth_mm)
    if plane is None:
        return np.zeros(depth_mm.shape, np.float32), np.zeros(depth_mm.shape, bool)
    u, v = _normalised_grid(*depth_mm.shape)
    a, b, c = plane["coef"]
    inv_plane = a * u + b * v + c
    valid &= inv_plane > 1.0 / 10.0  # bidang harus berada di depan kamera dan < 10 m
    plane_mm = 1000.0 / np.maximum(inv_plane, 1e-9)
    residual = np.where(valid, depth_mm.astype(np.float64) - plane_mm, 0.0).astype(np.float32)
    return residual, valid


def encode_plane_residual_u8(residual_mm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    code = np.clip(np.round(residual_mm / PLANE_STEP_MM) + PLANE_ZERO_CODE, 1, 255)
    return np.where(valid, code, 0).astype(np.uint8)


def decode_plane_residual_u8(code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = code > 0
    residual = (code.astype(np.float32) - PLANE_ZERO_CODE) * PLANE_STEP_MM
    return np.where(valid, residual, 0.0).astype(np.float32), valid
