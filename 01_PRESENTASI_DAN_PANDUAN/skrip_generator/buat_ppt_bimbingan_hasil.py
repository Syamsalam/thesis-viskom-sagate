"""PowerPoint bimbingan: hasil PothRGBD, checkpoint plane dan anotasi instance v2."""

import argparse
import csv
import json
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image
from pptx import Presentation
from pptx.chart.data import XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import ap_per_class

from buat_ppt_minimalis_s4 import add_rect, add_text, set_bg, style_cell

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "02_HASIL_PENELITIAN_FINAL"
sys.path.insert(0, str(RESEARCH / "src"))
from depth_plane import decode_plane_residual_u8
from evaluate_m4v2_test import digest, png_view
from plot_target_s4 import mask_overlay
from run_pilot_s4 import infer_binary_mask, rasterize_gt_mask

METRICS = RESEARCH / "metrics"
V1 = METRICS / "uji_m4v2_plane_vs_m0v2_e100"
V2 = METRICS / "uji_m4v2_plane_vs_m0v2_e100_anotasi_v2"
REVIEW = METRICS / "review_anotasi_v2"
OUTPUT = Path(__file__).resolve().parents[1] / "Bimbingan_Tesis_Hasil_PothRGBD_2026-12-08.pptx"

FONT = "Arial"
WHITE, NAVY, INK, SLATE, TEAL, BLUE, LINE, PALE, STRIPE = (
    RGBColor.from_string(x) for x in
    ("FFFFFF", "173249", "202C36", "4C6270", "086F69", "35678B", "CBD7DD", "EAF4F2", "F2F5F7")
)


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def num(v, digits=2):
    return f"{v:.{digits}f}".replace(".", ",")


def pct(v, digits=2):
    return num(v * 100, digits)


def pp(v):
    return ("+" if v >= 0 else "−") + pct(abs(v))


def txt(s, x, y, w, h, value, size=19, *, bold=False, color=INK, align=PP_ALIGN.LEFT):
    return add_text(s, x, y, w, h, value, size, bold=bold, color=color, align=align,
                    font_name=FONT, line_spacing=1.04)


def rect(s, x, y, w, h, fill):
    return add_rect(s, x, y, w, h, fill, rounded=False)


def notes(s, comment, source):
    s.notes_slide.notes_text_frame.text = f"{comment}\n\nSumber: {source}"


def heading(s, x, y, w, h, value, size):
    shape = s.shapes.title
    shape.left, shape.top, shape.width, shape.height = (Inches(v) for v in (x, y, w, h))
    frame = shape.text_frame
    frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Inches(.02)
    p = frame.paragraphs[0]
    p.alignment, p.line_spacing = PP_ALIGN.LEFT, 1.04
    p.space_before = p.space_after = Pt(0)
    run = p.add_run()
    run.text = value
    run.font.name, run.font.size, run.font.bold, run.font.color.rgb = FONT, Pt(size), True, NAVY


def slide(prs, section, title, lead, source, comment):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    set_bg(s, WHITE)
    txt(s, .65, .25, 10.7, .27, section.upper(), 12, bold=True, color=TEAL)
    heading(s, .65, .58, 12.02, .62, title, 30)
    txt(s, .66, 1.24, 12.00, .4, lead, 16, color=SLATE)
    rect(s, .66, 1.77, 12.01, .018, LINE)
    rect(s, .66, 6.98, 12.01, .014, LINE)
    txt(s, .66, 7.07, 11.0, .23, "Bimbingan tesis   |   PothRGBD   |   8 Desember 2026", 10, color=SLATE)
    txt(s, 11.73, 7.04, .94, .28, f"{len(prs.slides):02d}", 12, bold=True, color=TEAL, align=PP_ALIGN.RIGHT)
    notes(s, comment, source)
    return s


def point(s, x, y, w, heading, body, body_h=.69):
    txt(s, x, y, w, .4, heading, 21, bold=True, color=NAVY)
    txt(s, x, y+.48, w, body_h, body, 18)


def takeaway(s, y, message, h=.66):
    rect(s, .66, y, 12.01, h, PALE)
    frame = txt(s, .87, y+.01, 11.58, h-.02, message, 17, bold=True, color=NAVY)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_top = frame.margin_bottom = 0


def table(s, x, y, widths, heads, rows, *, row_h=.52, head_h=.56, size=17, left=(0,), highlight=()):
    tb = s.shapes.add_table(len(rows)+1, len(heads), Inches(x), Inches(y), Inches(sum(widths)),
                            Inches(head_h+row_h*len(rows))).table
    for j, width in enumerate(widths):
        tb.columns[j].width = Inches(width)
    for i, values in enumerate([heads, *rows]):
        tb.rows[i].height = Inches(head_h if i == 0 else row_h)
        fill = NAVY if i == 0 else PALE if i in highlight else STRIPE if i % 2 == 0 else WHITE
        for j, value in enumerate(values):
            style = {"font": FONT, "size": size - 1 if i == 0 else size, "bold": i == 0 or i in highlight,
                     "color": WHITE if i == 0 else INK}
            style_cell(tb.cell(i, j), [[(str(value), style)]], fill_color=fill,
                       align=PP_ALIGN.LEFT if j in left else PP_ALIGN.CENTER, border_hex="CBD7DD",
                       pad_lr=.10, pad_tb=.035, line_spacing=1.0)
    return tb


def picture(s, arr, name, x, y, w):
    buf = BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format="PNG")
    buf.seek(0)
    shp = s.shapes.add_picture(buf, Inches(x), Inches(y), width=Inches(w))
    shp.name = name
    shp._element.nvPicPr.cNvPr.set("descr", name)
    return shp


def panels(s, imgs, names, y=2.49):
    for j, (image, label) in enumerate(zip(imgs, names)):
        x = .66 + j*4.06
        txt(s, x, y-.41, 3.89, .35, label, 17, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        picture(s, image, label, x, y, 3.89)


def box(s, x, y, w, h, value, fill, fg):
    shape = rect(s, x, y, w, h, fill)
    frame = shape.text_frame
    frame.text = value
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = Inches(.10)
    frame.margin_top = frame.margin_bottom = Inches(.025)
    for p in frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = FONT, Pt(17), True, fg


def train_chart(s, rows):
    data = XyChartData()
    for label, field in (("Mask mAP50", "metrics/mAP50(M)"), ("Mask mAP50–95", "metrics/mAP50-95(M)")):
        series = data.add_series(label)
        for r in rows:
            series.add_data_point(int(r["epoch"]), float(r[field])*100)
    chart = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(.70), Inches(2.12),
                               Inches(7.46), Inches(3.88), data).chart
    chart.has_title = False
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.name, chart.legend.font.size = FONT, Pt(13)
    for axis in (chart.category_axis, chart.value_axis):
        axis.minimum_scale, axis.maximum_scale, axis.major_unit = 0, 100, 20
        axis.tick_labels.font.name, axis.tick_labels.font.size = FONT, Pt(12)
        axis.tick_labels.number_format = "0"
        axis.format.line.color.rgb = LINE
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = LINE
    for series, c in zip(chart.series, (BLUE, TEAL)):
        series.format.line.color.rgb, series.format.line.width = c, Pt(2.3)


def source_frame(data, key):
    img = cv2.imread(str(data / f"pothrgbd_rgbd_plane/images/test/{key}.png"), cv2.IMREAD_UNCHANGED)
    bgr = cv2.imread(str(data / f"pothrgbd_rgb/images/test/{key}.png"))
    if img is None or img.shape != (480, 640, 4) or bgr is None or not np.array_equal(img[:, :, :3], bgr[:, :, ::-1]):
        raise ValueError(f"{key}: pasangan RGB/plane tidak cocok")
    return img


def depth_image(code):
    residual, valid = decode_plane_residual_u8(code)
    levels = [-64, -18, 0, 20, 65, 190]
    colours = np.array([[27,79,132], [143,197,225], [247,247,241], [245,191,131], [212,109,64], [118,27,50]])
    rgb = np.stack([np.interp(residual, levels, col) for col in colours.T], axis=-1).round().astype(np.uint8)
    rgb[~valid] = (22, 25, 28)
    return rgb


def contours(rgb, path):
    result = np.ascontiguousarray(rgb.copy())
    colours = ((15, 186, 152), (254, 185, 71))
    for i, line in enumerate(path.read_text().splitlines()):
        xy = np.rint(np.array(line.split()[1:], float).reshape(-1, 2) * rgb.shape[:2][::-1]).astype(np.int32)
        cv2.polylines(result, [xy], True, (32, 38, 42), 5, cv2.LINE_AA)
        cv2.polylines(result, [xy], True, colours[i % len(colours)], 3, cv2.LINE_AA)
    return result


@torch.inference_mode()
def examples_and_diagnostic(data, report, rows):
    """Reproduksi contoh mask dan kontrol gamma=0 dengan label yang sama seperti tabel utama."""
    groups = {r["condition"]: r for r in report["conditions"]}
    wet = min(k for k, r in rows.items() if r["condition"] == "wet")
    image = source_frame(data, wet)
    rgb = image[:, :, :3]
    gt = rasterize_gt_mask(data / f"pothrgbd_rgb/labels/test/{wet}.txt", *rgb.shape[:2])
    photos = [mask_overlay(rgb, gt, "#168259")]
    stats = {}
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ref, folder in (("M0", "pothrgbd_rgb"), ("M4_v2", "pothrgbd_rgbd_plane")):
            png_view(data / folder, tmp / ref, rows)
        for mode in ("M0", "M4_v2", "gate_off"):
            ref = "M0" if mode == "M0" else "M4_v2"
            cp = report["checkpoints"][ref]
            weight = ROOT / cp["checkpoint"]
            if digest(weight) != cp["sha256"]:
                raise ValueError(f"Checkpoint {ref} tidak cocok dengan evaluasi")
            model = YOLO(str(weight))
            if mode != "gate_off":
                inp = rgb if mode == "M0" else image
                tensor = torch.from_numpy(np.ascontiguousarray(inp)).permute(2, 0, 1)[None].float() / 255
                pred = infer_binary_mask(model.model.float().eval(), tensor, conf=report["protocol"]["pixel_conf"])
                if (int(pred.sum()), int((pred & gt).sum())) != tuple(int(rows[wet][f"{mode}_{k}"]) for k in ("pred_px", "inter_px")):
                    raise ValueError(f"Contoh {mode}/{wet} tidak mereproduksi mask uji")
                photos.append(mask_overlay(rgb, pred, "#35678B" if mode == "M0" else "#A74C24"))
            else:
                for level in (3, 4, 5):
                    getattr(model.model, f"gate_p{level}").gamma.zero_()
            keys, grouped = [], {}

            class Validator(SegmentationValidator):
                def update_metrics(self, preds, batch):
                    keys.extend(Path(p).stem for p in batch["im_file"])
                    super().update_metrics(preds, batch)

                def get_stats(self):
                    if len(keys) != len(rows) or set(keys) != rows.keys():
                        raise ValueError("ID diagnostik berbeda dari evaluasi utama")
                    for name in ("all", "wet", "shadow"):
                        idx = [i for i, k in enumerate(keys) if name == "all" or rows[k]["condition"] == name]
                        args = [np.concatenate([self.metrics.stats[f][i] for i in idx])
                                for f in ("tp_m", "conf", "pred_cls", "target_cls")]
                        ap = float(ap_per_class(*args, names=self.names)[5].mean())
                        if mode != "gate_off" and not np.isclose(ap, groups[name][mode+"_mask_mAP50_95"], rtol=0, atol=1e-8):
                            raise ValueError(f"AP tidak mereproduksi arsip: {mode}/{name}")
                        grouped[name] = (ap, int(args[0][:, 0].sum()), int(args[0][:, 7].sum()))
                    return super().get_stats()

            result = model.val(validator=Validator, data=str(tmp / ref / "data.yaml"), split="test", imgsz=640,
                               rect=True, batch=16, workers=0, device="cpu", conf=.001, iou=.7, half=False,
                               augment=False, cache=False, plots=False, save_json=False, save_txt=False,
                               project=str(tmp / "val"), name=mode, verbose=False)
            if not np.isclose(result.seg.map, grouped["all"][0], rtol=0, atol=1e-8):
                raise ValueError("Agregasi diagnostik tidak mereproduksi AP Ultralytics")
            stats[mode] = grouped
    return wet, image, photos, stats


def build(data, out):
    data = data.resolve()
    if not (data / "revisi_anotasi.json").is_file():
        raise ValueError("--data-dir harus menunjuk view PothRGBD dengan anotasi v2")
    report, original_report = (load_json(p / "evaluasi.json") for p in (V2, V1))
    if digest(data / "revisi_anotasi.json") != report["annotation_revision"]["decisions_sha256"]:
        raise ValueError("Versi anotasi berbeda dari hasil uji")
    g = {r["condition"]: r for r in report["conditions"]}
    g1 = {r["condition"]: r for r in original_report["conditions"]}
    rows = {r["key"]: r for r in read_csv(V2 / "per_citra.csv")}
    if len(rows) != g["all"]["n"] or sum(int(r["instances"]) for r in rows.values()) != g["all"]["instances"]:
        raise ValueError("Jumlah foto/instance tidak cocok")
    wet, wet_img, wet_panels, diag = examples_and_diagnostic(data, report, rows)
    raw = (data / "pothrgbd_meta.json").resolve().parent
    rev = load_json(REVIEW / "keputusan.json")
    key, = report["annotation_revision"]["changed_test_ids"]
    before_path = raw / f"pothrgbd_rgb/labels/test/{key}.txt"
    after_path = data / f"pothrgbd_rgb/labels/test/{key}.txt"
    shadow_rgb = source_frame(data, key)[:, :, :3]
    old, ab = (load_json(METRICS / n) for n in ("m4_v2_tuning_e100.json", "ablation_metrics.json"))
    run = RESEARCH / "runs" / report["checkpoints"]["M4_v2"]["run"]
    ep = read_csv(run / "results.csv")
    if [int(r["epoch"]) for r in ep] != list(range(1, 101)):
        raise ValueError("Log training tidak lengkap")
    peak = max(ep, key=lambda r: float(r["metrics/mAP50-95(M)"]))
    last = ep[-1]
    log = (run / "train.log").read_text(errors="replace").rsplit("Validating ", 1)[1]
    best_val, = [l.split() for l in log.splitlines() if re.match(r"^\s*all\s+\d+\s+\d+\s+", l)]
    if best_val[1:3] != ["146", "150"]:
        raise ValueError("Revalidasi checkpoint yang dibaca bukan split validasi")
    audit = read_csv(data / "audit_per_id.csv")
    counts = {s: [r for r in audit if r["split"] == s] for s in ("train", "val", "test")}
    remaining = sum(r["status"] == "perlu_review_multi" for r in audit)
    restored = len(read_csv(REVIEW / "pemulihan_label_rgb.csv"))
    align = [load_json(METRICS / f"alignment_rgbd/{p}/alignment.json")["scene_tile_offset_px"]["rms"]
             for p in ("sebelum_registrasi", "sesudah_registrasi")]
    depth_summary = load_json(data / "pothrgbd_rgbd_plane/plane_meta.json")["summary"]
    val_iou = [float(r["iou"]) for r in read_csv(run / "visualisasi_validasi/iou_per_citra_val.csv")]
    meta = load_json(raw / "pothrgbd_meta.json")["records"]
    wet_high_zero = sum(r["is_high_zero"] for r in meta if r["key"] in rows and rows[r["key"]]["condition"] == "wet")
    ag, w, sh = g["all"], g["wet"], g["shadow"]
    v2_source = "metrics/uji_m4v2_plane_vs_m0v2_e100_anotasi_v2/evaluasi.json dan per_citra.csv"
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.33333), Inches(7.5)
    prs.core_properties.title = "Hasil penelitian: segmentasi lubang jalan RGB-D dengan VG-SA-Gate"
    prs.core_properties.subject = "Bimbingan tesis • PothRGBD • anotasi instance v2"
    prs.core_properties.author = "Syamsul Alam"
    prs.core_properties.keywords = "PothRGBD; YOLO26-seg; VG-SA-Gate; segmentasi instance; bimbingan tesis"

    s = prs.slides.add_slide(prs.slide_layouts[5])
    set_bg(s, WHITE)
    rect(s, .70, .83, 1.18, .07, TEAL)
    txt(s, .70, 1.04, 7.2, .40, "BIMBINGAN TESIS  /  HASIL PENELITIAN", 15, bold=True, color=TEAL)
    heading(s, .69, 1.76, 7.55, 2.85, "Penambahan Separation-and-Aggregation Gate pada YOLO26-seg untuk Segmentasi Lubang Jalan RGB-D pada Kondisi Bayangan dan Permukaan Basah", 31)
    cover_key = sorted(k for k, r in rows.items() if r["condition"] == "wet")[1]
    picture(s, source_frame(data, cover_key)[:, :, :3], "Citra uji basah PothRGBD", 8.67, 1.78, 3.96)
    txt(s, 8.68, 4.93, 3.97, .44, f"PothRGBD  /  {cover_key}", 13, color=SLATE)
    txt(s, .70, 5.02, 7.72, .43, "Syamsul Alam   |   D082261032", 21, bold=True)
    txt(s, .70, 5.57, 8.32, .43, "Magister Teknik Informatika, Universitas Hasanuddin", 17)
    txt(s, .70, 6.13, 9.4, .45, "Pembimbing: Prof. Dr. Ir. Indrabayu   •   8 Desember 2026", 16, color=SLATE)
    notes(s, "Paparan hasil pra-penelitian, bukan klaim final keunggulan. Hasil utama memakai M4_v2 plane dan anotasi instance v2.", "Draft_Proposal_Tesis_S4.md; " + v2_source)

    s = slide(prs, "Pertanyaan dan jawaban sementara", "Apakah depth membantu ketika tampilan RGB ambigu?",
              "Perbandingan utama: M0 RGB vs M4_v2 RGB-D dengan gerbang berbasis validitas depth.", v2_source,
              "Bayangan dapat menyerupai cekungan, sedangkan genangan menyamarkan batas visual. Hipotesis yang belum terjawab adalah manfaat pada kondisi sasaran, bukan sekadar angka keseluruhan.")
    point(s, .77, 2.03, 11.8, "Hasil keseluruhan",
          f"Pada {ag['n']} foto uji, mask mAP50–95 naik dari {pct(ag['M0_mask_mAP50_95'])}% menjadi {pct(ag['M4_v2_mask_mAP50_95'])}%.")
    point(s, .77, 3.36, 11.8, "Hasil pada kondisi sasaran",
          f"Pada {w['n']} foto basah, recall piksel justru turun {pct(-w['delta_recall_px'])} poin. Bayangan tajam hanya diwakili {sh['n']} foto dari satu sesi.")
    point(s, .77, 4.74, 11.8, "Prioritas berikutnya",
          "Pastikan satu anotasi mewakili satu lubang fisik, lalu uji lubang yang sama pada kondisi berbeda dan di ruas baru.")
    takeaway(s, 6.13, "Keunggulan pada bayangan dan jalan basah belum terbukti.")

    s = slide(prs, "Data", "PothRGBD memuat 977 pasangan yang digunakan",
              "Split tetap berbasis blok waktu. Seluruh foto uji memiliki anotasi lubang.", "04_data/pothrgbd_meta.json; audit_per_id.csv; metrics/m4_target/audit.json; " + v2_source,
              "Sumber mentah memuat 1.000 foto, depth, dan label pada 998 timestamp; 977 ID dipakai. Split saat ini tidak memverifikasi pemisahan ruas atau lubang fisik.")
    data_rows = [(label, len(counts[k]), sum(int(r["after"]) for r in counts[k])) for k,label in
                 (("train","Latih"),("val","Validasi"),("test","Uji"))]
    table(s, .72, 2.27, [2.28, 1.86, 2.24], ["Split", "Foto", "Instance v2"], data_rows, row_h=.67, head_h=.64, size=20, highlight=(3,))
    point(s, 7.58, 2.28, 4.85, "Batas independensi sampel",
          "Data uji berasal dari dua tanggal dan enam sesi waktu. Foto berurutan dapat memperlihatkan kerusakan yang sama.", body_h=1.6)
    txt(s, .74, 5.16, 11.75, .85, "Kondisi uji: 73 kering-terang, 20 basah, 3 bayangan tajam, 1 kombinasi, dan 50 tidak pasti.", 19)
    takeaway(s, 6.14, "Tidak ada foto uji negatif. Salah deteksi pada bayangan atau genangan tanpa lubang belum terukur.")

    s = slide(prs, "Input RGB-D", "Depth diukur relatif terhadap bidang jalan",
              "Dua panel dari PNG empat kanal yang sama. Kanal 1–3 adalah RGB; kanal 4 berisi residual depth terdaftar.",
              "04_data/pothrgbd_rgbd_plane/{data.yaml,plane_meta.json}; metrics/alignment_rgbd/{sebelum_registrasi,sesudah_registrasi}/alignment.json; contoh " + wet,
              "Registrasi affine dipelajari dari split train. AUC adalah median pemisahan piksel lubang vs cincin di sekitarnya pada 977 frame (label asli), bukan mAP model. Positif berarti lebih jauh daripada perkiraan bidang jalan; bukan pengukuran kedalaman air. Nol mm berbeda dari kode invalid.")
    for x, img, label in ((.73, wet_img[:, :, :3], "Citra RGB"), (6.86, depth_image(wet_img[:, :, 3]), "Residual depth (mm)")):
        txt(s, x, 1.90, 5.74, .39, label, 18, bold=True, align=PP_ALIGN.CENTER)
        picture(s, img, label, x+.43, 2.36, 4.89)
    txt(s, .75, 6.13, 5.83, .72, f"Galat RMS: {num(align[0],1)} → {num(align[1],1)} piksel.\nAUC lubang vs sekitar: {num(depth_summary['auc_abs_u8']['median'],3)} → {num(depth_summary['auc_plane_u8']['median'],3)}.", 15.5, bold=True, color=NAVY)
    txt(s, 6.83, 6.11, 5.77, .77, "Biru: lebih dekat dari bidang; jingga: lebih jauh; hitam: tidak valid. Rentang −64 hingga +190 mm.", 15, color=INK)

    s = slide(prs, "Metode", "Bagaimana model menentukan sebuah lubang",
              "Objek dipelajari dari poligon anotasi. Tidak ada aturan “kedalaman di atas X mm berarti lubang”.",
              "src/vg_sa_gate_model.py: DepthEncoderV2, VGSAGateV2 dan DualBranchYOLO26Seg; src/run_pilot_s4.py: infer_binary_mask",
              "Cabang depth mengolah nilai valid, residual lokal dan gradien. Gerbang residual P3/P4/P5 mengatur pengaruh geometri tanpa menghapus lintasan RGB. Separation adalah rekalibrasi fitur, bukan pemisahan lubang fisik.")
    txt(s, .74, 2.02, 11.8, .38, "Baseline M0: RGB saja", 21, bold=True, color=NAVY)
    for x, width, val in ((.75,2.1,"Citra RGB"), (3.25,4.40,"Fitur visual YOLO26n"), (8.08,4.42,"Kepala segmentasi: skor + mask")):
        box(s,x,2.56,width,.78,val,STRIPE,INK)
    for x in (2.86,7.66): txt(s,x,2.65,.39,.39,"→",20,color=SLATE,align=PP_ALIGN.CENTER)
    txt(s, .74, 3.73, 11.8, .38, "M4_v2: RGB + informasi geometri", 21, bold=True, color=NAVY)
    for x,width,val in ((.75,2.05,"RGB + depth"),(3.12,2.79,"Dua cabang\nRGB dan depth"),(6.23,2.83,"VG-SA-Gate\nP3, P4, P5"),(9.42,3.08,"Skor dan mask\nper kandidat")):
        box(s,x,4.26,width,1.00,val,PALE,NAVY)
    for x in (2.80,5.91,9.07): txt(s,x,4.53,.32,.38,"→",17,color=TEAL,align=PP_ALIGN.CENTER)
    takeaway(s, 6.02, "Saat depth tidak dapat diandalkan, kontribusinya diredam. Informasi RGB tetap tersedia.")

    s = slide(prs, "Riwayat eksperimen • bukan hasil utama v2", "Pilot membandingkan sepuluh varian model",
              "Ringkasan empat varian, 30 epoch, anotasi asli; model RGB-D memakai depth absolut sebelum registrasi.",
              "metrics/ablation_metrics.json; metrics/pilot_metrics.json; metrics/m4_v2_tuning_e100.json",
              "Angka korupsi berasal dari stress test sintetis, bukan foto basah berlabel. Sepuluh varian lengkap ada di lampiran. Seri e100 historis juga berbeda dari run CPU plane yang dibahas berikutnya.")
    sel = [("M0","RGB saja"),("M1","Fusi awal"),("M4","VG-SA-Gate"),("M4_dd","VG-SA-Gate + depth-drop")]
    table(s,.73,2.14,[1.45,3.55,2.37,2.27,2.22],["Model","Pendekatan","Mask mAP50–95 (%)","IoU bersih (%)","IoU stres 90% (%)"],
          [(k,n,pct(ab["val_metrics_test"][k]["mask_mAP50_95"]),pct(ab["pixel_summary_test"][k]["all"]["iou"]),
            pct(ab["stress_test"][k]["90"]["iou"])) for k,n in sel],row_h=.59,head_h=.72,size=17,left=(0,1))
    txt(s,.75,5.54,11.86,.62, f"Seri e100 lama dengan depth absolut: mask mAP50–95 M0 {pct(old['val_metrics_test']['M0_v2']['mask_mAP50_95'])}% dan M4_v2 {pct(old['val_metrics_test']['M4_v2']['mask_mAP50_95'])}%.",17)
    takeaway(s,6.20,"Korupsi depth buatan menguji ketahanan input; hasilnya tidak mewakili jalan basah yang sebenarnya.")

    s = slide(prs,"Training dan validasi",f"Validasi M4_v2 mencapai puncak pada epoch {peak['epoch']}",
              "Run plane dimulai dari bobot YOLO26n-seg pra-latih: 100 epoch di CPU, batch 16, seed 42, sekitar 4 jam 18 menit.",
              f"runs/{run.name}/results.csv, train.log (validasi ulang best.pt) dan visualisasi_validasi/iou_per_citra_val.csv",
              "RGB backbone dibekukan selama 8 epoch; pelatihan penuh dimulai pada epoch 9. Probabilitas depth-drop mencapai 0,16 pada epoch 46. Titik kurva berasal dari log per epoch; ringkasan best.pt adalah validasi ulang terpisah, bukan skor test.")
    txt(s,.83,1.95,7.2,.30,"Mask mAP validasi (%) terhadap epoch",15,bold=True,color=NAVY)
    train_chart(s,ep)
    point(s,8.48,2.22,4.05,"Epoch 65 vs 100",
          f"Mask mAP50–95: {pct(float(peak['metrics/mAP50-95(M)']))}% → {pct(float(last['metrics/mAP50-95(M)']))}%.",.95)
    point(s,8.48,3.70,4.05,"Loss segmentasi",
          f"Latih: {num(float(peak['train/seg_loss']))} → {num(float(last['train/seg_loss']))}.\nValidasi: {num(float(peak['val/seg_loss']))} → {num(float(last['val/seg_loss']))}.",1.08)
    txt(s,8.48,5.25,4.05,.68,f"Median IoU: {pct(np.median(val_iou),1)}%; {sum(v < .5 for v in val_iou)}/{len(val_iou)} foto di bawah 50%.",15,color=SLATE)
    takeaway(s,6.12,f"Gunakan best.pt, bukan epoch terakhir. Saat validasi ulang pada 146 citra, mask mAP50–95 = {pct(float(best_val[-1]),1)}%.")

    s = slide(prs,"Protokol pengujian","Area yang benar dan objek yang benar dinilai berbeda",
              "Kedua checkpoint memakai ID, piksel RGB dan label yang sama. Uji tanpa augmentasi dan tanpa korupsi depth.",
              "src/evaluate_m4v2_test.py; src/evaluate_target_s4.py; " + v2_source,
              "Untuk AP, ambang kandidat awal 0,001 berbeda dari ambang kecocokan IoU. AP dihitung per instance dalam kelompok, bukan dirata-ratakan per foto. BF1 memakai toleransi 3 piksel. Label kondisi adalah tinjauan RGB tunggal yang diarsipkan, belum kesepakatan dua penilai.")
    point(s,.76,2.18,5.72,"IoU dan recall piksel",
          "Mask prediksi dengan confidence ≥ 0,25 digabung per foto. IoU = luas irisan dibagi luas gabungan dengan anotasi.",1.70)
    txt(s,.76,4.27,5.72,1.04,"Recall piksel mengukur bagian area lubang beranotasi yang berhasil dicakup.",18)
    point(s,6.91,2.18,5.68,"Mask mAP50–95",
          "Setiap prediksi dicocokkan dengan satu objek. AP dihitung dari presisi dan recall pada 10 ambang IoU, dari 0,50 hingga 0,95.",1.72)
    txt(s,6.91,4.27,5.64,1.08,"Jumlah instance, ketepatan batas, dan urutan confidence bisa memengaruhi AP.",18)
    takeaway(s,6.08,f"Kondisi ditinjau dari RGB. Hanya {wet_high_zero} dari {w['n']} foto basah memenuhi proksi zero-depth ≥ 12%.")

    s = slide(prs,"Temuan anotasi","Satu lubang dengan gundukan: dua poligon menjadi satu",
              f"Foto {key}. Kontur v2 disetujui peneliti berdasarkan batas fisik, bukan mengikuti prediksi model.",
              "metrics/review_anotasi_v2/keputusan.json, pemulihan_label_rgb.csv; anotasi_v2/audit_per_id.csv",
              "Kontur yang disetujui menyertakan jalur penghubung sambil mempertahankan seluruh area lama. Kasus ini ditemukan setelah uji v1; kedua model diuji ulang, tanpa melatih ulang atau mengubah split.")
    panels(s,[shadow_rgb,contours(shadow_rgb,before_path),contours(shadow_rgb,after_path)],
           ["RGB asli","Anotasi v1: dua instance","Anotasi v2: satu instance"])
    txt(s,.74,5.61,11.90,.47,f"Jumlah instance uji: {g1['all']['instances']} → {ag['instances']}. Hanya satu kontur uji yang direvisi.",18,bold=True,color=NAVY)
    txt(s,.74,6.15,11.90,.61,f"{restored} label latih RGB yang hilang disalin dari sumber, bukan dianotasi baru. {remaining} foto multipoligon lain menunggu tinjauan.",16)

    s = slide(prs,"Hasil utama • anotasi v2","M4_v2 unggul pada mAP dan IoU, bukan pada recall piksel",
              f"Split uji yang sama: {ag['n']} foto, {ag['instances']} instance. Selisih = M4_v2 dikurangi M0, dalam poin persentase.",
              v2_source,"Interval bootstrap per foto tidak memperhitungkan seluruh korelasi antarframe. Interval IoU melewati nol; ini bukan bukti superioritas umum.")
    metrics=(("Mask mAP50–95","mask_mAP50_95"),("Mask mAP50","mask_mAP50"),("IoU piksel","iou"),("Dice piksel","dice"),
             ("Recall piksel","recall_px"),("Boundary F1","bf1"))
    table(s,.72,2.15,[2.67,1.75,1.91,1.62],["Metrik","M0 (%)","M4_v2 (%)","Selisih"],
          [(n,pct(ag["M0_"+f]),pct(ag["M4_v2_"+f]),pp(ag["delta_"+f])) for n,f in metrics],
          row_h=.55,head_h=.58,size=17,highlight=(1,))
    point(s,9.00,2.30,3.55,"IoU per foto",
          f"M4_v2 lebih tinggi pada {ag['iou_wins']} foto dan lebih rendah pada {ag['iou_losses']} foto.",1.24)
    point(s,9.00,4.01,3.65,"Ketidakpastian",
          f"CI 95% selisih IoU:\n{pp(ag['delta_iou_ci95_photo_low'])} sampai {pp(ag['delta_iou_ci95_photo_high'])} poin.",1.05)
    takeaway(s,6.27,f"IoU naik {pct(ag['delta_iou'])} poin, tetapi interval 95% masih mencakup nol.",.57)

    s = slide(prs,"Hasil per kondisi • anotasi v2","Keuntungan tidak merata pada kondisi jalan",
              "Nilai dalam persen. Kondisi saling terpisah; foto tidak pasti tetap masuk hasil keseluruhan.",
              v2_source + "; metrics/m4_target/LAPORAN.md (definisi strata).",
              "Bayangan hanya 3 foto/1 sesi dan kombinasi hanya 1 foto. Pada label lama, mAP bayangan M0/M4_v2 adalah 52,75/47,00; pada v2 urutannya berbalik tanpa perubahan bobot. Ini sensitivitas terhadap anotasi dan jumlah sampel kecil.")
    order=(("dry_lit","Kering-terang"),("wet","Basah / genangan"),("shadow","Bayangan tajam"),("shadow_wet","Bayangan + basah"),("uncertain","Tidak pasti"))
    table(s,.70,2.09,[2.61,.91,1.85,2.0,2.19,2.34],["Kondisi","Foto","IoU M0","IoU M4_v2","mAP* M0","mAP* M4_v2"],
          [(label,g[k]["n"],pct(g[k]["M0_iou"]),pct(g[k]["M4_v2_iou"]),pct(g[k]["M0_mask_mAP50_95"]),
            pct(g[k]["M4_v2_mask_mAP50_95"])) for k,label in order],row_h=.58,head_h=.59,size=17,highlight=(2,))
    txt(s,.73,5.73,11.9,.37,"* Mask mAP50–95 per instance. Pada bayangan tajam, ketiga foto berasal dari satu sesi.",15,color=SLATE)
    takeaway(s,6.20,"Revisi satu anotasi membalik peringkat mAP pada tiga foto bayangan. Hasil ini bersifat deskriptif.")

    s = slide(prs,"Temuan basah • anotasi v2","Pada genangan, cakupan mask masih menjadi masalah",
              f"Contoh pertama menurut waktu, {wet}; bukan foto yang dipilih karena satu model menang.",
              v2_source + "; PNG RGB-D dan label asli ID contoh; pencocokan mask validator pada 27 instance basah.",
              "Overlay dibangun dari kedua checkpoint dan diperiksa terhadap jumlah piksel prediksi serta irisan di per_citra.csv. Untuk angka per kelompok, pencocokan validator memakai seluruh prediksi dan ambang IoU; ini bukan batas kedalaman.")
    panels(s,wet_panels,["Anotasi v2",f"M0  /  IoU {pct(float(rows[wet]['M0_iou']))}%",
                        f"M4_v2  /  IoU {pct(float(rows[wet]['M4_v2_iou']))}%"])
    n=w["instances"]
    txt(s,.75,5.62,11.85,.44,f"Pada 20 foto basah, recall piksel turun dari {pct(w['M0_recall_px'])}% menjadi {pct(w['M4_v2_recall_px'])}%.",18,bold=True,color=NAVY)
    txt(s,.75,6.15,11.90,.61,f"IoU ≥ 0,50: {diag['M0']['wet'][1]}/{n} cocok untuk M0 dan {diag['M4_v2']['wet'][1]}/{n} untuk M4_v2. IoU ≥ 0,85: {diag['M0']['wet'][2]}/{n} vs {diag['M4_v2']['wet'][2]}/{n}.",17)

    s = slide(prs,"Diagnostik inferensi • anotasi v2","Apa yang berubah jika kontribusi gate dimatikan?",
              "Checkpoint M4_v2 sama. Pada kontrol, skala residual gamma di P3, P4, dan P5 diset nol hanya saat inferensi.",
              v2_source + "; kontrol gamma=0 dihitung ulang oleh generator dengan SegmentationValidator, ID dan label v2 yang sama.",
              "Kontrol ini menghilangkan tambahan fitur dari jalur gate saat inferensi. Cabang RGB-nya tetap hasil training M4_v2: kontrol bukan M0 dan bukan pengganti studi ablasi dengan pelatihan ulang.")
    table(s,.76,2.25,[3.55,2.56,2.77,2.94],["Kelompok","M0 RGB (%)","M4_v2 aktif (%)","M4_v2 gate mati (%)"],
          [(label,*[pct(diag[m][k][0]) for m in ("M0","M4_v2","gate_off")])
           for k,label in (("all","Seluruh uji (147)"),("wet","Basah (20)"),("shadow","Bayangan tajam (3)"))],
          row_h=.67,head_h=.72,size=18,highlight=(1,))
    txt(s,.78,5.35,11.75,.6,"Metrik: mask mAP50–95. Gate mati bukan M0: bobot cabang RGB tetap berasal dari training M4_v2.",17)
    takeaway(s,6.15,f"Pada 147 foto, mematikan gate menurunkan mask mAP50–95 dari {pct(diag['M4_v2']['all'][0])}% ke {pct(diag['gate_off']['all'][0])}%.")

    s = slide(prs,"Interpretasi","Apa yang sudah dan belum dapat disimpulkan",
              "Hipotesis utama menyangkut jalan berbayang dan basah, bukan hanya skor rata-rata keseluruhan.",
              v2_source + "; Draft_Proposal_Tesis_S4.md (H1–H4); Penilaian_Adil_dan_Dataset_Pelengkap.md.",
              "Run saat ini memakai satu seed. M0 seri e100 adalah tahap 20 epoch dari best e80b; M4_v2 plane berlatih 100 epoch dari COCO. Test PothRGBD pernah digunakan selama tuning, dan satu label test direvisi setelah evaluasi awal.")
    point(s,.76,2.06,11.8,"Yang didukung data","Pipeline RGB-D bekerja; pada split ini, IoU dan mask mAP50–95 agregat lebih tinggi daripada M0.")
    point(s,.76,3.40,11.8,"Yang belum terbukti","Keunggulan konsisten pada kondisi sasaran. Ada 20 foto basah dari dua sesi, tiga foto bayangan dari satu sesi, dan tidak ada foto negatif.")
    point(s,.76,4.73,11.8,"Batas perbandingan","Satu seed. M0 melanjutkan bobot seri e80b; M4_v2 mulai dari COCO. Uji ini bukan validasi eksternal baru.")
    takeaway(s,6.18,"Posisi hasil: bukti awal untuk melanjutkan penelitian, bukan klaim bahwa RGB-D selalu lebih baik.")

    s = slide(prs,"Agenda bimbingan","Rencana eksperimen berikutnya",
              "Targetnya menguji manfaat depth pada lubang fisik yang sama ketika kondisi permukaan berubah.",
              "README.md (protokol anotasi v2); metrics/review_anotasi_v2/lembar_review_51.csv; Draft_Proposal_Tesis_S4.md.",
              "Mintakan arahan untuk definisi satu instance, rancangan pengambilan data primer, dan metrik utama. Ukur kedalaman referensi pada subset saat kering; residual permukaan air bukan kedalaman dasar lubang.")
    point(s,.76,2.00,11.84,"1  Sepakati pedoman anotasi",
          f"Dua penilai meninjau {remaining} foto multipoligon tanpa prediksi. Bedakan bibir kerusakan, gundukan, dan batas air.")
    point(s,.76,3.29,11.84,"2  Tambah lubang independen, bukan sekadar frame",
          "Dengan D435i, rekam lokasi yang sama saat kering, berbayang, dan basah. Tambahkan jalan utuh dengan bayangan atau genangan.",.87)
    point(s,.76,4.74,11.84,"3  Kunci pembandingan sebelum uji",
          "Pisahkan ruas dan ID lubang; latih M0, fusi sederhana, dan M4_v2 dengan anggaran setara serta minimal tiga seed.",.83)
    takeaway(s,6.18,"Mohon arahan: definisi instance, ruas pengambilan data, dan metrik utama.")

    s = slide(prs,"Lampiran 1 • arsip sebelum anotasi v2","Rincian sepuluh model ablasi historis",
              "30 epoch, split uji lama. FPS adalah benchmark arsip ablasi di RTX 2060 SUPER, bukan kecepatan run CPU terbaru.",
              "metrics/ablation_metrics.json: val_metrics_test, pixel_summary_test, efficiency.",
              "Jangan menyetarakan angka absolut antar-run dengan perangkat/protokol berbeda. Pada benchmark terpisah seri e100 lama, M0_v2/M4_v2 memiliki 3,083/3,699 juta parameter dan 32,5/26,5 FPS.")
    labels={"B1":"YOLOv8n-seg RGB","B2":"YOLO11n-seg RGB","M0":"YOLO26n-seg RGB","M1":"Fusi awal RGB-D","M2":"Fusi akhir RGB-D",
            "M3a":"Tanpa panduan validitas","M3b":"Tanpa separasi fitur","M3c":"Gate P3 saja","M4":"Gate P3–P5 penuh","M4_dd":"Gate + depth-drop"}
    abrows=[(k,labels[k],pct(ab["val_metrics_test"][k]["mask_mAP50_95"]),pct(ab["pixel_summary_test"][k]["all"]["iou"]),
             num(ab["efficiency"][k]["params_m"],2),num(ab["efficiency"][k]["fps"],1))
            for k in ab["models_order"]]
    table(s,.72,2.01,[1.40,3.17,2.36,1.80,1.82,1.32],["ID","Varian","Mask mAP50–95 (%)","IoU piksel (%)","Param. (juta)","FPS"],
          abrows,row_h=.392,head_h=.58,size=15,left=(0,1),highlight=(3,9))
    txt(s,.74,6.59,11.85,.27,"Stress test sintetis dan pengujian basah yang ditinjau dari RGB adalah dua eksperimen berbeda.",13,color=SLATE)

    s = slide(prs,"Lampiran 2 • jejak bukti","Rujukan dan sumber angka",
              "Tabel dan grafik dapat diedit. Jalur berkas eksperimen lengkap disertakan dalam catatan pembicara.",
              "02_HASIL_PENELITIAN_FINAL/metrics/{ablation_metrics.json,m4_v2_tuning_e100.json,alignment_rgbd/,review_anotasi_v2/keputusan.json}; "
              "02_HASIL_PENELITIAN_FINAL/metrics/uji_m4v2_plane_vs_m0v2_e100_anotasi_v2/{evaluasi.json,per_citra.csv,per_kondisi.csv}; "
              f"02_HASIL_PENELITIAN_FINAL/runs/{run.name}/{{results.csv,train.log}}.",
              "Gunakan tabel anotasi v2 untuk hasil utama. Snapshot lama dipertahankan untuk transparansi dan tidak diperlakukan sebagai perbaikan performa model akibat training baru.")
    point(s,.76,2.04,11.75,"Dataset dan dasar metode",
          "Yurdakul & Taşdemir (2025), PothRGBD. DOI: 10.21227/z8eq-sf60.\nChen dkk. (ECCV 2020), Separation-and-Aggregation Gate. DOI: 10.1007/978-3-030-58621-8_33.",1.13)
    point(s,.76,3.83,11.75,"Hasil training dan uji",
          "Kurva: results.csv dan train.log run M4_v2 CPU. Uji utama: per_kondisi.csv dan per_citra.csv pada evaluasi anotasi v2.",.87)
    point(s,.76,5.34,11.75,"Keputusan anotasi dan arsip",
          "Kontur yang disetujui: keputusan.json. Ablasi 30 epoch dan pembanding e100 lama tersimpan sebagai eksperimen historis.",.86)
    if len(prs.slides) != 17:
        raise ValueError("Susunan presentasi tidak lengkap")
    prs.save(out)
    print(f"{len(prs.slides)} slide disimpan di {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(os.environ.get("POTHRGBD_DATA_DIR", ROOT / "04_data"))
    parser.add_argument("--data-dir", type=Path, default=default_data if (default_data / "revisi_anotasi.json").is_file() else default_data / "anotasi_v2")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.data_dir, args.out)
