"""Implementasi Dual-Branch YOLO26n-seg + Validity-Guided Separation-and-Aggregation Gate (VG-SA-Gate)
beserta varian ablasi (Late Fusion, tanpa M_valid, tanpa Separation, 1-skala P3) dan
augmentasi Random Depth-Dropout saat pelatihan.

Kompatibel mundur (backward-compatible) dengan checkpoint M4_vg_sa_gate/weights/best.pt sebelumnya.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import SegmentationModel

from depth_plane import ABS_MM_PER_LEVEL, PLANE_STEP_MM

DEPTH_ENCODINGS = ("abs_u8", "plane_residual_u8")


class GNConv(nn.Module):
    """Blok Konvolusi ringan dengan GroupNorm + SiLU (tahan missing-modality dropout)."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=k // 2, groups=groups, bias=False)
        gn_groups = min(8, c2) if c2 % 8 == 0 else (4 if c2 % 4 == 0 else 1)
        self.norm = nn.GroupNorm(gn_groups, c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ValidityMaskExtractor(nn.Module):
    """Mengekstrak Depth Validity Mask M_valid(x, y) dari kanal kedalaman ternormalisasi."""

    def __init__(self, lam: float = 6.0, kernel_size: int = 5):
        super().__init__()
        self.lam = lam
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2

    def forward(self, d: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        valid = (d > 1e-3).to(d.dtype)

        valid_sum = F.avg_pool2d(valid, self.kernel_size, stride=1, padding=self.pad) + 1e-6
        mean_d = F.avg_pool2d(d * valid, self.kernel_size, stride=1, padding=self.pad) / valid_sum
        mean_d2 = F.avg_pool2d((d * d) * valid, self.kernel_size, stride=1, padding=self.pad) / valid_sum
        var_loc = torch.clamp(mean_d2 - mean_d * mean_d, min=0.0)
        sigma_loc = torch.sqrt(var_loc + 1e-6)

        m_valid = valid * torch.exp(-self.lam * sigma_loc)

        m_p3 = F.avg_pool2d(m_valid, kernel_size=8, stride=8)
        m_p4 = F.avg_pool2d(m_p3, kernel_size=2, stride=2)
        m_p5 = F.avg_pool2d(m_p4, kernel_size=2, stride=2)
        return m_valid, [m_p3, m_p4, m_p5]


class ValidityMaskExtractorV2(nn.Module):
    """Depth Validity Mask v2 yang menjaga tepi dinding lubang jalan asli.

    Peredaman berbasis sigma_loc hanya aktif pada:
    1) Sekitar piksel zero-depth (zona dilasi 5x5 area invalid), dan
    2) Lonjakan kedalaman ekstrem / flying-pixel spikes melampaui ambang fisik dinding lubang.
    Dihitung dalam float32 agar bebas cancellation error saat AMP FP16.
    """

    def __init__(
        self,
        lam: float = 10.0,
        kernel_size: int = 5,
        tau_sigma: float = 0.035,
        tau_spike: float = 0.055,
    ):
        super().__init__()
        self.lam = lam
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.tau_sigma = tau_sigma
        self.tau_spike = tau_spike

    def forward(self, d: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        orig_dtype = d.dtype
        with torch.amp.autocast(device_type=d.device.type, enabled=False):
            d32 = d.float()
            valid = (d32 > 1e-3).float()
            invalid = 1.0 - valid

            valid_sum = F.avg_pool2d(valid, self.kernel_size, stride=1, padding=self.pad) + 1e-6
            mean_d = F.avg_pool2d(d32 * valid, self.kernel_size, stride=1, padding=self.pad) / valid_sum
            mean_d2 = F.avg_pool2d((d32 * d32) * valid, self.kernel_size, stride=1, padding=self.pad) / valid_sum
            var_loc = torch.clamp(mean_d2 - mean_d * mean_d, min=0.0)
            sigma_loc = torch.sqrt(var_loc + 1e-8)

            # Zona batas zero-depth (dilasi area invalid)
            near_zero = F.max_pool2d(invalid, kernel_size=self.kernel_size, stride=1, padding=self.pad)
            # Lonjakan ekstrem (flying-pixel spikes) melebihi ambang fisik dinding lubang alami
            dev_loc = (d32 - mean_d).abs()
            spike_excess = F.relu(sigma_loc - self.tau_sigma) + F.relu(dev_loc - self.tau_spike)

            eff_noise = near_zero * sigma_loc + spike_excess
            m_valid = valid * torch.exp(-self.lam * eff_noise)

            m_p3 = F.avg_pool2d(m_valid, kernel_size=8, stride=8)
            m_p4 = F.avg_pool2d(m_p3, kernel_size=2, stride=2)
            m_p5 = F.avg_pool2d(m_p4, kernel_size=2, stride=2)

        return (
            m_valid.to(orig_dtype),
            [m_p3.to(orig_dtype), m_p4.to(orig_dtype), m_p5.to(orig_dtype)],
        )


class DepthEncoder(nn.Module):
    """Encoder cabang kedalaman asimetris berbasis GroupNorm pada masukan [d * M, M]."""

    def __init__(self, out_channels: tuple[int, int, int] = (128, 128, 256)):
        super().__init__()
        c3, c4, c5 = out_channels
        self.stem = nn.Sequential(
            GNConv(2, 24, k=3, s=2),
            GNConv(24, 48, k=3, s=2),
            GNConv(48, 48, k=3, s=1, groups=48),
            GNConv(48, c3, k=3, s=2),
            GNConv(c3, c3, k=3, s=1, groups=c3),
        )
        self.stage4 = nn.Sequential(
            GNConv(c3, c4, k=3, s=2),
            GNConv(c4, c4, k=3, s=1, groups=c4),
        )
        self.stage5 = nn.Sequential(
            GNConv(c4, c5, k=3, s=2),
            GNConv(c5, c5, k=3, s=1, groups=c5),
        )

    def forward(self, d_masked: torch.Tensor, m_full: torch.Tensor) -> list[torch.Tensor]:
        x = torch.cat([d_masked, m_full], dim=1)
        fd3 = self.stem(x)
        fd4 = self.stage4(fd3)
        fd5 = self.stage5(fd4)
        return [fd3, fd4, fd5]


class DepthEncoderV2(nn.Module):
    """Encoder cabang kedalaman 3-kanal geometri berbasis GroupNorm:
    1) Normalized valid depth (d * M),
    2) Local Depth Residual (menghilangkan kemiringan bidang jalan, diskalakan & dibatasi tanh),
    3) Depth Edge Gradient (gradien tepi kedalaman hanya pada pasangan piksel valid).
    """

    expects_raw_depth: bool = True

    def __init__(
        self,
        out_channels: tuple[int, int, int] = (128, 128, 256),
        res_scale: float = 25.0,
        grad_scale: float = 40.0,
    ):
        super().__init__()
        c3, c4, c5 = out_channels
        self.res_scale = res_scale
        self.grad_scale = grad_scale
        self.stem = nn.Sequential(
            GNConv(3, 24, k=3, s=2),
            GNConv(24, 48, k=3, s=2),
            GNConv(48, 48, k=3, s=1, groups=48),
            GNConv(48, c3, k=3, s=2),
            GNConv(c3, c3, k=3, s=1, groups=c3),
        )
        self.stage4 = nn.Sequential(
            GNConv(c3, c4, k=3, s=2),
            GNConv(c4, c4, k=3, s=1, groups=c4),
        )
        self.stage5 = nn.Sequential(
            GNConv(c4, c5, k=3, s=2),
            GNConv(c5, c5, k=3, s=1, groups=c5),
        )

    def _build_geometry_channels(self, d_raw: torch.Tensor, m_full: torch.Tensor) -> torch.Tensor:
        orig_dtype = d_raw.dtype
        with torch.amp.autocast(device_type=d_raw.device.type, enabled=False):
            d32 = d_raw.float()
            w = m_full.float()
            h, w_img = d32.shape[-2], d32.shape[-1]

            # 1) Normalized valid depth
            c_depth = d32 * w

            # 2) Local Depth Residual: hilangkan kemiringan bidang jalan via valid-weighted mean ~40x40
            dw_ds = F.avg_pool2d(c_depth, kernel_size=8, stride=8)
            w_ds = F.avg_pool2d(w, kernel_size=8, stride=8)
            num_loc = F.avg_pool2d(dw_ds, kernel_size=5, stride=1, padding=2)
            den_loc = F.avg_pool2d(w_ds, kernel_size=5, stride=1, padding=2)
            mean_ds = torch.where(den_loc > 1e-4, num_loc / den_loc.clamp(min=1e-4), torch.zeros_like(num_loc))
            local_plane = F.interpolate(mean_ds, size=(h, w_img), mode="bilinear", align_corners=False)
            c_residual = torch.tanh((d32 - local_plane) * self.res_scale) * w

            # 3) Depth Edge Gradient (hanya pada pasangan piksel valid agar batas zero-depth tak memicu tepi palsu)
            d_pad = F.pad(d32, (1, 1, 1, 1), mode="replicate")
            w_pad = F.pad(w, (1, 1, 1, 1), mode="replicate")
            dx = 0.5 * (d_pad[:, :, 1:-1, 2:] - d_pad[:, :, 1:-1, :-2])
            wx = w_pad[:, :, 1:-1, 2:] * w_pad[:, :, 1:-1, :-2]
            dy = 0.5 * (d_pad[:, :, 2:, 1:-1] - d_pad[:, :, :-2, 1:-1])
            wy = w_pad[:, :, 2:, 1:-1] * w_pad[:, :, :-2, 1:-1]
            grad = torch.sqrt((dx * wx).square() + (dy * wy).square() + 1e-8) - 1e-4
            c_grad = torch.tanh(grad.clamp(min=0.0) * self.grad_scale) * w

            x_geo = torch.cat([c_depth, c_residual, c_grad], dim=1)
        return x_geo.to(orig_dtype)

    def forward(self, d_raw: torch.Tensor, m_full: torch.Tensor) -> list[torch.Tensor]:
        x = self._build_geometry_channels(d_raw, m_full)
        fd3 = self.stem(x)
        fd4 = self.stage4(fd3)
        fd5 = self.stage5(fd4)
        return [fd3, fd4, fd5]


class LateFusionBlock(nn.Module):
    """Pembanding M2: Dual-Branch Late Fusion sederhana (Concat + Conv1x1 + residual) tanpa SA-Gate/M_valid."""

    def __init__(self, channels: int):
        super().__init__()
        gn_groups = min(8, channels) if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, f_r: torch.Tensor, f_d: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        fused = self.fuse(torch.cat([f_r, f_d], dim=1))
        return 0.5 * (f_r + fused)


class VGSAGate(nn.Module):
    """Validity-Guided Separation-and-Aggregation Gate (VG-SA-Gate) dengan saklar ablasi."""

    def __init__(self, channels: int, reduction: int = 8, use_sep: bool = True, use_mvalid_bias: bool = True):
        super().__init__()
        self.use_sep = use_sep
        self.use_mvalid_bias = use_mvalid_bias
        mid = max(channels // reduction, 16)

        if use_sep:
            self.mlp_r = nn.Sequential(
                nn.Linear(channels * 2, mid),
                nn.SiLU(inplace=True),
                nn.Linear(mid, channels),
                nn.Sigmoid(),
            )
            self.mlp_d = nn.Sequential(
                nn.Linear(channels * 2, mid),
                nn.SiLU(inplace=True),
                nn.Linear(mid, channels),
                nn.Sigmoid(),
            )

        gn_mid = min(4, mid) if mid % 4 == 0 else 1
        self.agg_conv = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 2, kernel_size=1, bias=True),
        )

        self.last_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, f_r: torch.Tensor, f_d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        use_sep = getattr(self, "use_sep", True)
        use_mvalid_bias = getattr(self, "use_mvalid_bias", True)

        # 1. Validity Pre-Masking sebelum GAP
        f_d_hat = f_d * m

        # 2. Feature Separation (rekalibrasi kanal silang)
        if use_sep:
            gap_r = f_r.mean(dim=(-2, -1))
            gap_d = f_d_hat.mean(dim=(-2, -1))
            gap_cat = torch.cat([gap_r, gap_d], dim=1)

            g_r = self.mlp_r(gap_cat).unsqueeze(-1).unsqueeze(-1)
            g_d = self.mlp_d(gap_cat).unsqueeze(-1).unsqueeze(-1)

            f_r_prime = f_r + g_d * f_d_hat
            f_d_prime = f_d_hat + g_r * f_r
        else:
            f_r_prime = f_r
            f_d_prime = f_d_hat

        # 3. Spatial Aggregation (+ log(M) suppression bila aktif) + Residual Terjaga Skala
        agg_in = torch.cat([f_r_prime, f_d_prime, m], dim=1)
        logits = self.agg_conv(agg_in)
        if use_mvalid_bias:
            m_bias = torch.log(m.clamp(min=1e-4))
            logits = torch.cat([logits[:, 0:1], logits[:, 1:2] + m_bias], dim=1)

        attn = F.softmax(logits, dim=1)
        a_r = attn[:, 0:1]
        a_d = attn[:, 1:2]

        if not self.training:
            self.last_weights = (a_r.detach(), a_d.detach(), m.detach())

        f_fused = 0.5 * (f_r + a_r * f_r_prime + a_d * f_d_prime)
        return f_fused


class VGSAGateV2(nn.Module):
    """VG-SA-Gate v2 dengan Zero-Initialized Residual Gate:
    F_fused = F_R + gamma * delta_gate (gamma init 0.0 per-kanal).
    """

    def __init__(self, channels: int, reduction: int = 8, use_sep: bool = True, use_mvalid_bias: bool = True):
        super().__init__()
        self.use_sep = use_sep
        self.use_mvalid_bias = use_mvalid_bias
        mid = max(channels // reduction, 16)

        if use_sep:
            self.mlp_r = nn.Sequential(
                nn.Linear(channels * 2, mid),
                nn.SiLU(inplace=True),
                nn.Linear(mid, channels),
                nn.Sigmoid(),
            )
            self.mlp_d = nn.Sequential(
                nn.Linear(channels * 2, mid),
                nn.SiLU(inplace=True),
                nn.Linear(mid, channels),
                nn.Sigmoid(),
            )

        gn_mid = min(4, mid) if mid % 4 == 0 else 1
        self.agg_conv = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 2, kernel_size=1, bias=True),
        )

        # Zero-initialized residual scale agar fitur pretrained RGB tidak rusak di awal training
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.last_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, f_r: torch.Tensor, f_d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        use_sep = getattr(self, "use_sep", True)
        use_mvalid_bias = getattr(self, "use_mvalid_bias", True)

        # 1. Validity Pre-Masking sebelum GAP
        f_d_hat = f_d * m

        # 2. Feature Separation dengan valid-area normalized GAP untuk depth
        if use_sep:
            gap_r = f_r.mean(dim=(-2, -1))
            m_sum = m.sum(dim=(-2, -1)).clamp(min=1.0)
            gap_d = f_d_hat.sum(dim=(-2, -1)) / m_sum
            gap_cat = torch.cat([gap_r, gap_d], dim=1)

            g_r = self.mlp_r(gap_cat).unsqueeze(-1).unsqueeze(-1)
            g_d = self.mlp_d(gap_cat).unsqueeze(-1).unsqueeze(-1)

            f_r_prime = f_r + g_d * f_d_hat
            f_d_prime = f_d_hat + g_r * f_r
        else:
            f_r_prime = f_r
            f_d_prime = f_d_hat

        # 3. Spatial Aggregation (+ log(M) suppression bila aktif)
        agg_in = torch.cat([f_r_prime, f_d_prime, m], dim=1)
        logits = self.agg_conv(agg_in)
        if use_mvalid_bias:
            m_bias = torch.log(m.clamp(min=1e-4))
            logits = torch.cat([logits[:, 0:1], logits[:, 1:2] + m_bias], dim=1)

        attn = F.softmax(logits, dim=1)
        a_r = attn[:, 0:1]
        a_d = attn[:, 1:2]

        if not self.training:
            self.last_weights = (a_r.detach(), a_d.detach(), m.detach())

        # 4. Zero-Initialized Residual Gate dengan proteksi validitas saat m -> 0
        delta_gate = m * (a_r * f_r_prime + a_d * f_d_prime - f_r)
        f_fused = f_r + self.gamma * delta_gate
        return f_fused


class DualBranchYOLO26Seg(SegmentationModel):
    """YOLO26-seg Dual-Branch Asimetris dengan pilihan mode fusi/ablasi & Random Depth-Dropout.

    fusion_mode:
      - "vg_sa_gate"        : Usulan penuh (VG-SA-Gate + M_valid pada P3, P4, P5)
      - "late_fusion"       : M2 (Dual-Branch Concat+Conv1x1 pada P3-P5, tanpa SA-Gate & M_valid)
      - "sa_gate_no_mvalid" : M3a (SA-Gate murni pada P3-P5, tanpa Depth Validity Mask M_valid)
      - "vg_no_sep"         : M3b (VG-SA-Gate P3-P5 tanpa tahap Feature Separation)
      - "vg_p3_only"        : M3c (VG-SA-Gate + M_valid hanya pada 1 skala P3)

    depth_encoding:
      - "abs_u8"            : kanal ke-4 = depth absolut 200..3000 mm (~11 mm/level), perilaku checkpoint lama
      - "plane_residual_u8" : kanal ke-4 = selisih terhadap bidang jalan, 1 mm/level (depth_plane.py)
    """

    def __init__(
        self,
        cfg="yolo26n-seg.yaml",
        nc: int = 1,
        ch: int = 4,
        verbose: bool = True,
        fusion_mode: str = "vg_sa_gate",
        depth_dropout_p: float = 0.0,
        depth_encoding: str = "abs_u8",
    ):
        super().__init__(cfg=cfg, ch=3, nc=nc, verbose=verbose)
        if depth_encoding not in DEPTH_ENCODINGS:
            raise ValueError(f"depth_encoding tidak dikenal: {depth_encoding}")
        self.yaml["ch"] = ch
        self.fusion_mode = fusion_mode
        self.depth_dropout_p = float(depth_dropout_p)
        self.depth_encoding = depth_encoding
        self.depth_code_scale = PLANE_STEP_MM / ABS_MM_PER_LEVEL if depth_encoding == "plane_residual_u8" else 1.0

        c3 = self.model[4].cv2.conv.out_channels
        c4 = self.model[6].cv2.conv.out_channels
        c5 = self.model[10].cv2.conv.out_channels

        self.validity_extractor = (
            ValidityMaskExtractorV2(lam=10.0, kernel_size=5, tau_sigma=0.035, tau_spike=0.055)
            if fusion_mode == "vg_sa_gate_v2"
            else ValidityMaskExtractor(lam=6.0, kernel_size=5)
        )
        self.depth_encoder = (
            DepthEncoderV2(out_channels=(c3, c4, c5))
            if fusion_mode == "vg_sa_gate_v2"
            else DepthEncoder(out_channels=(c3, c4, c5))
        )

        if fusion_mode == "vg_sa_gate_v2":
            self.gate_p3 = VGSAGateV2(c3, use_sep=True, use_mvalid_bias=True)
            self.gate_p4 = VGSAGateV2(c4, use_sep=True, use_mvalid_bias=True)
            self.gate_p5 = VGSAGateV2(c5, use_sep=True, use_mvalid_bias=True)
        elif fusion_mode == "late_fusion":
            self.gate_p3 = LateFusionBlock(c3)
            self.gate_p4 = LateFusionBlock(c4)
            self.gate_p5 = LateFusionBlock(c5)
        elif fusion_mode == "sa_gate_no_mvalid":
            self.gate_p3 = VGSAGate(c3, use_sep=True, use_mvalid_bias=False)
            self.gate_p4 = VGSAGate(c4, use_sep=True, use_mvalid_bias=False)
            self.gate_p5 = VGSAGate(c5, use_sep=True, use_mvalid_bias=False)
        elif fusion_mode == "vg_no_sep":
            self.gate_p3 = VGSAGate(c3, use_sep=False, use_mvalid_bias=True)
            self.gate_p4 = VGSAGate(c4, use_sep=False, use_mvalid_bias=True)
            self.gate_p5 = VGSAGate(c5, use_sep=False, use_mvalid_bias=True)
        elif fusion_mode == "vg_p3_only":
            self.gate_p3 = VGSAGate(c3, use_sep=True, use_mvalid_bias=True)
            self.gate_p4 = None
            self.gate_p5 = None
        else:
            self.gate_p3 = VGSAGate(c3, use_sep=True, use_mvalid_bias=True)
            self.gate_p4 = VGSAGate(c4, use_sep=True, use_mvalid_bias=True)
            self.gate_p5 = VGSAGate(c5, use_sep=True, use_mvalid_bias=True)

        self.last_m_valid: torch.Tensor | None = None

    def _decode_depth(self, d_ch: torch.Tensor) -> torch.Tensor:
        """Petakan kode plane_residual_u8 ke skala abs_u8 dengan mm per unit yang sama.

        Kode k menjadi pseudo-depth 200 + (k - 1) * step mm sehingga ambang validitas, residual, dan
        gradien di ValidityMaskExtractor/DepthEncoder tetap bermakna dalam milimeter.
        """
        if getattr(self, "depth_encoding", "abs_u8") != "plane_residual_u8":
            return d_ch
        valid = d_ch > 1e-3
        equiv = (1.0 + (d_ch * 255.0 - 1.0).clamp(min=0.0) * self.depth_code_scale) / 255.0
        return torch.where(valid, equiv, torch.zeros_like(d_ch))

    def _apply_depth_dropout(self, d_ch: torch.Tensor) -> torch.Tensor:
        """Augmentasi Random Depth-Dropout saat pelatihan:
        - ~43% dari p: full zero-depth dropout (simulasi kehilangan kedalaman total / genangan luas)
        - ~57% dari p: patch zero-depth acak + flying-pixel spikes (simulasi genangan parsial & tepi basah)
        """
        p = float(getattr(self, "depth_dropout_p", 0.0))
        if p <= 0.0 or not self.training:
            return d_ch

        b, _, h, w = d_ch.shape
        out = d_ch.clone()
        device, dtype = d_ch.device, d_ch.dtype

        for i in range(b):
            r = torch.rand(1).item()
            if r < p * 0.43:
                out[i].zero_()
            elif r < p:
                # 1-2 patch persegi panjang zero-depth (20%-65% dimensi)
                n_patches = 1 if torch.rand(1).item() < 0.6 else 2
                for _ in range(n_patches):
                    ph = max(4, int(h * (0.20 + 0.45 * torch.rand(1).item())))
                    pw = max(4, int(w * (0.20 + 0.45 * torch.rand(1).item())))
                    y0 = int(torch.randint(0, max(1, h - ph + 1), (1,)).item())
                    x0 = int(torch.randint(0, max(1, w - pw + 1), (1,)).item())
                    out[i, :, y0:y0 + ph, x0:x0 + pw] = 0.0

                # Sparse flying-pixels spikes (5%-25% piksel)
                spike_rate = 0.05 + 0.20 * torch.rand(1).item()
                sm = torch.rand((1, h, w), device=device) < spike_rate
                sv = (0.15 + 0.85 * torch.rand((1, h, w), device=device)).to(dtype)
                out[i] = torch.where(sm, sv, out[i])
        return out

    def _predict_once(self, x: torch.Tensor, profile: bool = False, embed=None):
        if not hasattr(self, "validity_extractor"):
            return super()._predict_once(x, profile=profile, embed=embed)

        if x.shape[1] >= 4:
            x_rgb = x[:, :3]
            d_ch = self._decode_depth(x[:, 3:4])
        else:
            x_rgb = x
            d_ch = torch.zeros_like(x[:, :1])

        if self.training and float(getattr(self, "depth_dropout_p", 0.0)) > 0.0:
            d_ch = self._apply_depth_dropout(d_ch)

        fusion_mode = getattr(self, "fusion_mode", "vg_sa_gate")
        use_mvalid = fusion_mode not in ("late_fusion", "sa_gate_no_mvalid")

        if use_mvalid:
            m_full, (m_p3, m_p4, m_p5) = self.validity_extractor(d_ch)
            d_in = d_ch * m_full
        else:
            m_full = torch.ones_like(d_ch)
            m_p3 = F.avg_pool2d(m_full, kernel_size=8, stride=8)
            m_p4 = F.avg_pool2d(m_p3, kernel_size=2, stride=2)
            m_p5 = F.avg_pool2d(m_p4, kernel_size=2, stride=2)
            d_in = d_ch

        if not self.training:
            self.last_m_valid = m_full.detach()
        if getattr(self.depth_encoder, "expects_raw_depth", False):
            f_d3, f_d4, f_d5 = self.depth_encoder(d_ch, m_full)
        else:
            f_d3, f_d4, f_d5 = self.depth_encoder(d_in, m_full)

        y, dt, embeddings = [], [], []
        embed_set = frozenset(embed) if embed else {-1}
        max_idx = max(embed_set)

        cur = x_rgb
        for m in self.model:
            if m.f != -1:
                cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
            if profile:
                self._profile_one_layer(m, cur, dt)
            cur = m(cur)

            if m.i == 10:
                if self.gate_p3 is not None:
                    y[4] = self.gate_p3(y[4], f_d3, m_p3)
                if self.gate_p4 is not None:
                    y[6] = self.gate_p4(y[6], f_d4, m_p4)
                if self.gate_p5 is not None:
                    cur = self.gate_p5(cur, f_d5, m_p5)

            y.append(cur if m.i in self.save else None)
            if m.i in embed_set:
                embeddings.append(F.adaptive_avg_pool2d(cur, (1, 1)).squeeze(-1).squeeze(-1))
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)

        return cur
