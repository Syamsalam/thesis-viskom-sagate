"""Lokasi folder dataset PothRGBD.

Urutan pencarian:
1. Variabel lingkungan POTHRGBD_DATA_DIR (wajib berisi pothrgbd_meta.json),
2. <root proyek>/03_DATASET_UTAMA (struktur yang dijelaskan README),
3. <folder induk proyek>/04_data (lokasi data di Google Drive saat ini).
Bila tidak ada yang cocok, kembali ke kandidat ke-2 agar pesan galat menunjuk lokasi standar.
"""

from __future__ import annotations

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENV_VAR = "POTHRGBD_DATA_DIR"
MARKER = "pothrgbd_meta.json"
CANDIDATES = (ROOT / "03_DATASET_UTAMA", ROOT.parent / "04_data")


def find_data_dir() -> pathlib.Path:
    override = os.environ.get(ENV_VAR)
    if override:
        path = pathlib.Path(override).expanduser().resolve()
        if not (path / MARKER).is_file():
            raise FileNotFoundError(f"{ENV_VAR}={override} tidak berisi {MARKER}")
        return path
    for candidate in CANDIDATES:
        if (candidate / MARKER).is_file():
            return candidate
    return CANDIDATES[0]


DATA_DIR = find_data_dir()
