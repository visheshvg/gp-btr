"""GP-BTR model (class BANDSeg).

Dense encoder with an FPN decoder, prototype feature modulation (PFM), the ambiguity band from the
signed distance estimate and the predictive uncertainty, and boundary token refinement (BTR).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder


@dataclass
class BANDSegConfig:
    encoder: str = "resnet50"
    encoder_weights: str | None = "imagenet"
    decoder_channels: int = 128
    # 'fpn' or 'unet', the paper uses 'fpn' with 256 channels
    decoder_type: str = "unet"
    # --- ambiguity band ---
    use_sdt: bool = True  # distance heads and SDT band (False: uncertainty only)
    sdt_clip: float = 20.0
    # --- prototype feature modulation ---
    use_pfm: bool = True  # lesion and skin prototypes
    # False keeps the prototypes for BTR but skips the decoder re-pass
    pfm_redecode: bool = True
    proto_tau_hi: float = 0.7
    proto_tau_lo: float = 0.3
    # --- band token refinement ---
    use_btr: bool = True
    use_self_attn: bool = True  # interaction among band points (off in the paper)
    attn_mode: str = "latent"
    use_proto_attn: bool = True  # cross-attention to the context tokens
    d_model: int = 256
    n_heads: int = 8
    n_blocks: int = 3
    n_latents: int = 128
    point_proj_dim: int = 64  # per-scale projection before gathering point features
    n_points_train: int = 1024
    n_points_test: int = 4096
    oversample_ratio: float = 3.0
    importance_frac: float = 0.75
    # share of training points picked by top-k as at inference (0 = PointRend sampling)
    grid_frac: float = 0.75
    subdivision_steps: int = 2  # stride 4 -> 2 -> 1 at inference
    # --- refinement head ---
    # 'btr' or 'pointrend' (PointRend's point head as the control)
    refiner_type: str = "btr"
    pr_hidden: int = 256
    pr_layers: int = 3
    # inputs of the PointRend head, 'fine' as in the original
    pr_inputs: str = "fine"
    # BTR inputs. BTR-lite turns both off, leaving the inputs PointRend uses.
    point_multiscale: bool = True  # sample the four encoder scales at each point
    point_pe: bool = True  # add a Fourier encoding of the point coordinates
    # --- reliability gating ---
    use_reliability: bool = False  # only used with synthetic training data
    use_provenance: bool = False
    feature_strides: tuple = field(default_factory=lambda: (4, 8, 16, 32))


def point_sample(feat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample `feat` (B,C,H,W) at normalised `points` (B,N,2) in [0,1] (x,y)."""
    grid = 2.0 * points - 1.0
    out = F.grid_sample(feat, grid.unsqueeze(2), mode="bilinear",
                        align_corners=False, padding_mode="border")
    return out.squeeze(-1)


def ambiguity_map(logits: torch.Tensor, sdt: torch.Tensor | None, alpha: torch.Tensor) -> torch.Tensor:
    """Ambiguity score in [0, 1] from the distance estimate and the predictive uncertainty."""
    p = torch.sigmoid(logits)
    unc = 1.0 - (2.0 * p - 1.0).abs()
    if sdt is None:
        return unc
    near = (1.0 - sdt.abs()).clamp(0, 1)
    a = torch.sigmoid(alpha)
    return a * near + (1 - a) * unc


def sample_band_points(amb: torch.Tensor, n_points: int, oversample: float,
                       importance_frac: float, grid_frac: float = 0.5) -> torch.Tensor:
    """Training-time sampling of band points."""
    B, _, H, W = amb.shape
    dev = amb.device
    parts = []

    n_grid = int(grid_frac * n_points)
    if n_grid > 0:
        pts, _ = topk_band_points(amb, n_grid)  # matches inference selection
        # jitter inside the cell so the head sees sub-pixel positions, not just centres
        jitter = (torch.rand_like(pts) - 0.5) * torch.tensor([1.0 / W, 1.0 / H], device=dev)
        parts.append((pts + jitter).clamp(0.0, 1.0))

    n_rest = n_points - n_grid
    if n_rest > 0:
        n_cand = max(int(n_rest * oversample), n_rest)
        cand = torch.rand(B, n_cand, 2, device=dev)
        vals = point_sample(amb, cand)[:, 0]  # (B, n_cand)
        n_imp = int(importance_frac * n_rest)
        if n_imp > 0:
            idx = vals.topk(n_imp, dim=1).indices
            parts.append(torch.gather(cand, 1, idx.unsqueeze(-1).expand(-1, -1, 2)))
        n_rand = n_rest - n_imp
        if n_rand > 0:
            parts.append(torch.rand(B, n_rand, 2, device=dev))
    return torch.cat(parts, dim=1)


def topk_band_points(amb: torch.Tensor, n_points: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Inference-time selection: the `n_points` most ambiguous grid cells of `amb`."""
    B, _, H, W = amb.shape
    n_points = min(n_points, H * W)
    flat = amb.view(B, -1)
    idx = flat.topk(n_points, dim=1).indices  # (B, N)
    ys = (idx // W).float()
    xs = (idx % W).float()
    # pixel centres in normalised coords, matching grid_sample(align_corners=False)
    pts = torch.stack([(xs + 0.5) / W, (ys + 0.5) / H], dim=-1)
    return pts, idx


def sinusoidal_pe(points: torch.Tensor, dim: int) -> torch.Tensor:
    """(B,N,2) normalised coords -> (B,N,dim) Fourier positional encoding."""
    assert dim % 4 == 0
    n_freq = dim // 4
    device = points.device
    freqs = torch.exp(torch.arange(n_freq, device=device, dtype=torch.float32)
                      * (-math.log(10000.0) / max(n_freq - 1, 1)))
    ang = points.unsqueeze(-1) * freqs * 2 * math.pi  # (B,N,2,F)
    pe = torch.cat([ang.sin(), ang.cos()], dim=-1)  # (B,N,2,2F)
    return pe.flatten(-2)


def conv_bn_act(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class FPNDecoder(nn.Module):
    """Light top-down decoder producing a single stride-4 feature map."""

    def __init__(self, enc_channels: list[int], out_ch: int):
        super().__init__()
        # enc_channels are for strides 4, 8, 16, 32 (highest resolution first)
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_ch, 1) for c in enc_channels])
        self.smooth = nn.ModuleList([conv_bn_act(out_ch, out_ch) for _ in enc_channels])
        self.fuse = conv_bn_act(out_ch * len(enc_channels), out_ch)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        lat = [l(f) for l, f in zip(self.lateral, feats)]
        out = [None] * len(lat)
        prev = lat[-1]
        out[-1] = self.smooth[-1](prev)
        for i in range(len(lat) - 2, -1, -1):
            prev = lat[i] + F.interpolate(prev, size=lat[i].shape[-2:], mode="nearest")
            out[i] = self.smooth[i](prev)
        ref = out[0].shape[-2:]
        ups = [out[0]] + [F.interpolate(o, size=ref, mode="bilinear", align_corners=False)
                          for o in out[1:]]
        return self.fuse(torch.cat(ups, dim=1))


class MLPDecoder(nn.Module):
    """SegFormer-style all-MLP head: project every scale to C, upsample, concatenate."""

    def __init__(self, enc_channels: list[int], out_ch: int):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, out_ch, 1) for c in enc_channels])
        self.fuse = conv_bn_act(out_ch * len(enc_channels), out_ch, k=1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        ref = feats[0].shape[-2:]
        ups = [self.proj[0](feats[0])] + [
            F.interpolate(pr(f), size=ref, mode="bilinear", align_corners=False)
            for pr, f in zip(self.proj[1:], feats[1:])
        ]
        return self.fuse(torch.cat(ups, dim=1))


class UNetStyleDecoder(nn.Module):
    """Skip-concatenating decoder stopping at stride 4."""

    def __init__(self, enc_channels: list[int], out_ch: int):
        super().__init__()
        # enc_channels are strides 4, 8, 16, 32 (highest resolution first)
        rev = list(reversed(enc_channels))  # 32, 16, 8, 4
        self.stem = conv_bn_act(rev[0], out_ch)
        self.blocks = nn.ModuleList([
            nn.Sequential(conv_bn_act(out_ch + c, out_ch), conv_bn_act(out_ch, out_ch))
            for c in rev[1:]
        ])

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        rev = list(reversed(feats))
        x = self.stem(rev[0])
        for blk, skip in zip(self.blocks, rev[1:]):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skip], dim=1))
        return x


class PrototypeModulation(nn.Module):
    """PFM, re-decodes the stride-4 features relative to lesion and skin prototypes of the same image."""

    def __init__(self, ch: int, tau_hi: float, tau_lo: float):
        super().__init__()
        self.tau_hi, self.tau_lo = tau_hi, tau_lo
        self.refine = nn.Sequential(conv_bn_act(ch + 4, ch), conv_bn_act(ch, ch))
        self.proj = nn.Conv2d(ch, ch, 1)

    @staticmethod
    def _pool(feat: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        num = (feat * w).sum(dim=(2, 3))
        den = w.sum(dim=(2, 3)).clamp_min(1e-4)
        return num / den

    def prototypes(self, feat: torch.Tensor, logits: torch.Tensor):
        """Interior / exterior appearance prototypes, pooled from confident predictions."""
        p = torch.sigmoid(logits)
        w_in = (p - self.tau_hi).clamp_min(0) / (1 - self.tau_hi)
        w_out = (self.tau_lo - p).clamp_min(0) / self.tau_lo
        # fall back to global average pooling, per image, when nothing is confident
        w_in = torch.where(w_in.sum(dim=(2, 3), keepdim=True) > 1e-6, w_in, torch.ones_like(w_in))
        w_out = torch.where(w_out.sum(dim=(2, 3), keepdim=True) > 1e-6, w_out, torch.ones_like(w_out))

        e = self.proj(feat)
        pin = self._pool(e, w_in)  # (B,C)
        pout = self._pool(e, w_out)
        en = F.normalize(e, dim=1)
        aff_in = (en * F.normalize(pin, dim=1)[:, :, None, None]).sum(1, keepdim=True)
        aff_out = (en * F.normalize(pout, dim=1)[:, :, None, None]).sum(1, keepdim=True)
        return pin, pout, aff_in, aff_out, p

    def redecode(self, feat, aff_in, aff_out, p, sdt):
        extra = [aff_in, aff_out, p, sdt if sdt is not None else torch.zeros_like(p)]
        return self.refine(torch.cat([feat] + extra, dim=1))


class BandBlock(nn.Module):
    """Band token block with optional latent interaction, cross-attention to the context tokens and an FFN."""

    def __init__(self, d: int, heads: int, use_self: bool, use_cross: bool,
                 attn_mode: str = "latent"):
        super().__init__()
        self.use_self, self.use_cross = use_self, use_cross
        self.attn_mode = attn_mode
        if use_self and attn_mode == "latent":
            self.n_gather = nn.LayerNorm(d)
            self.gather = nn.MultiheadAttention(d, heads, batch_first=True)
            self.n_lat = nn.LayerNorm(d)
            self.lat_attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.n_read = nn.LayerNorm(d)
            self.read = nn.MultiheadAttention(d, heads, batch_first=True)
        if use_self and attn_mode == "direct":
            self.n_direct = nn.LayerNorm(d)
            self.direct_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        if use_cross:
            self.n_cross = nn.LayerNorm(d)
            self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None,
                lat: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_self and self.attn_mode == "latent" and lat is not None:
            lat = lat + self.gather(self.n_gather(lat), x, x, need_weights=False)[0]
            h = self.n_lat(lat)
            lat = lat + self.lat_attn(h, h, h, need_weights=False)[0]
            x = x + self.read(self.n_read(x), lat, lat, need_weights=False)[0]
        elif self.use_self and self.attn_mode == "direct":
            h = self.n_direct(x)
            x = x + self.direct_attn(h, h, h, need_weights=False)[0]
        if self.use_cross and ctx is not None:
            x = x + self.cross_attn(self.n_cross(x), ctx, ctx, need_weights=False)[0]
        x = x + self.ffn(self.n_ffn(x))
        return x, lat


class BandRefiner(nn.Module):
    def __init__(self, cfg: BANDSegConfig, point_feat_dim: int, ctx_dim: int):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.in_proj = nn.Linear(point_feat_dim, d)
        self.pe_proj = nn.Linear(64, d) if cfg.point_pe else None
        self.blocks = nn.ModuleList(
            [BandBlock(d, cfg.n_heads, cfg.use_self_attn, cfg.use_proto_attn, cfg.attn_mode)
             for _ in range(cfg.n_blocks)]
        )
        self.latents = nn.Parameter(torch.randn(cfg.n_latents, d) * 0.02) \
            if (cfg.use_self_attn and cfg.attn_mode == "latent") else None
        self.ctx_proj = nn.Linear(ctx_dim, d) if cfg.use_proto_attn else None
        self.ctx_type = nn.Embedding(3, d) if cfg.use_proto_attn else None  # interior/exterior/global
        self.prov_emb = nn.Embedding(2, d) if (cfg.use_provenance and cfg.use_proto_attn) else None
        self.norm = nn.LayerNorm(d)
        self.delta_head = nn.Linear(d, 1)
        self.logvar_head = nn.Linear(d, 1) if cfg.use_reliability else None
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def build_context(self, protos: list[torch.Tensor], provenance: torch.Tensor | None):
        if not self.cfg.use_proto_attn:
            return None
        ctx = torch.stack(protos, dim=1)  # (B, K, ctx_dim)
        ctx = self.ctx_proj(ctx)
        ids = torch.arange(ctx.shape[1], device=ctx.device).clamp_max(2)
        ctx = ctx + self.ctx_type(ids)[None]
        if self.prov_emb is not None:
            prov = provenance if provenance is not None else torch.zeros(
                ctx.shape[0], dtype=torch.long, device=ctx.device)
            ctx = torch.cat([ctx, self.prov_emb(prov).unsqueeze(1)], dim=1)
        return ctx

    def forward(self, point_feats: torch.Tensor, points: torch.Tensor,
                ctx: torch.Tensor | None):
        """point_feats (B,N,F), points (B,N,2) -> delta (B,N), logvar (B,N) or None."""
        x = self.in_proj(point_feats)
        if self.pe_proj is not None:
            x = x + self.pe_proj(sinusoidal_pe(points, 64))
        lat = self.latents.unsqueeze(0).expand(x.shape[0], -1, -1) \
            if self.latents is not None else None
        for blk in self.blocks:
            x, lat = blk(x, ctx, lat)
        x = self.norm(x)
        delta = self.delta_head(x).squeeze(-1)
        logvar = self.logvar_head(x).squeeze(-1).clamp(-6, 6) if self.logvar_head else None
        return delta, logvar


class PointRendHead(nn.Module):
    """PointRend's point head (Kirillov et al., CVPR 2020), used as the control for BTR."""

    def __init__(self, fine_dim: int, coarse_dim: int = 1, hidden: int = 256, n_layers: int = 3):
        super().__init__()
        self.coarse_dim = coarse_dim
        self.fcs = nn.ModuleList()
        d_in = fine_dim + coarse_dim
        for _ in range(n_layers):
            fc = nn.Linear(d_in, hidden)
            nn.init.kaiming_normal_(fc.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(fc.bias)
            self.fcs.append(fc)
            d_in = hidden + coarse_dim
        self.predictor = nn.Linear(d_in, 1)
        nn.init.normal_(self.predictor.weight, std=0.001)
        nn.init.zeros_(self.predictor.bias)

    def forward(self, point_feats: torch.Tensor) -> torch.Tensor:
        """point_feats (B,N,fine_dim+coarse_dim), coarse prediction last -> logits (B,N)."""
        coarse = point_feats[..., -self.coarse_dim:]
        x = point_feats
        for fc in self.fcs:
            x = torch.cat([F.relu(fc(x)), coarse], dim=-1)
        return self.predictor(x).squeeze(-1)


class BANDSeg(nn.Module):
    def __init__(self, cfg: BANDSegConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = get_encoder(cfg.encoder, in_channels=3, depth=5,
                                   weights=cfg.encoder_weights)
        enc_ch = list(self.encoder.out_channels)  # strides [1,2,4,8,16,32]
        self.enc_ch = enc_ch[2:]
        C = cfg.decoder_channels
        self.decoder = (UNetStyleDecoder(self.enc_ch, C) if cfg.decoder_type == "unet"
                        else MLPDecoder(self.enc_ch, C) if cfg.decoder_type == "mlp"
                        else FPNDecoder(self.enc_ch, C))

        self.seg_head = nn.Conv2d(C, 1, 3, padding=1)
        self.sdt_head = nn.Conv2d(C, 1, 3, padding=1) if cfg.use_sdt else None
        self.alpha = nn.Parameter(torch.zeros(1))  # mixes the two ambiguity cues

        if cfg.use_pfm:
            self.pfm = PrototypeModulation(C, cfg.proto_tau_hi, cfg.proto_tau_lo)
            self.seg_head2 = nn.Conv2d(C, 1, 3, padding=1)
            self.sdt_head2 = nn.Conv2d(C, 1, 3, padding=1) if cfg.use_sdt else None

        if cfg.use_btr and cfg.refiner_type == "pointrend":
            if cfg.pr_inputs == "btr":
                # BTR's per-point inputs (see _gather_point_feats), coarse logit last
                P = cfg.point_proj_dim
                self.enc_proj = nn.ModuleList([nn.Conv2d(c, P, 1) for c in self.enc_ch])
                fine = C + P * len(self.enc_ch) + 1 + (1 if cfg.use_sdt else 0) + 64
                self.refiner = PointRendHead(fine, 1, cfg.pr_hidden, cfg.pr_layers)
            elif cfg.pr_inputs == "fine":
                # PointRend's inputs: the fine-grained stride-4 feature plus the coarse logit
                self.refiner = PointRendHead(C, 1, cfg.pr_hidden, cfg.pr_layers)
            else:
                raise ValueError(f"unknown pr_inputs '{cfg.pr_inputs}'")
        elif cfg.use_btr:
            if cfg.refiner_type != "btr":
                raise ValueError(f"unknown refiner_type '{cfg.refiner_type}'")
            # project each encoder scale first, gathering raw channels at every point is far slower
            P = cfg.point_proj_dim
            n_ms = 0
            if cfg.point_multiscale:
                self.enc_proj = nn.ModuleList([nn.Conv2d(c, P, 1) for c in self.enc_ch])
                n_ms = P * len(self.enc_ch)
            pf_dim = C + n_ms + (3 if cfg.use_sdt else 2)
            self.refiner = BandRefiner(cfg, pf_dim, C)

    # ---------------------------------------------------------------- helpers
    def _encode(self, x):
        feats = self.encoder(x)
        return feats[2:]  # strides 4,8,16,32

    def _gather_point_feats(self, dec_feat, enc_feats, logits, sdt, points):
        parts = [point_sample(dec_feat, points)]
        if self.cfg.refiner_type == "pointrend":
            if self.cfg.pr_inputs == "btr":  # same inputs as BTR (Fourier code included)
                parts += [point_sample(p(f), points) for p, f in zip(self.enc_proj, enc_feats)]
                parts.append(point_sample(torch.sigmoid(logits), points))
                if sdt is not None:
                    parts.append(point_sample(sdt, points))
                parts.append(sinusoidal_pe(points, 64).transpose(1, 2))
            parts.append(point_sample(logits, points))  # coarse prediction last
            return torch.cat(parts, dim=1).transpose(1, 2)
        if self.cfg.point_multiscale:
            parts += [point_sample(p(f), points) for p, f in zip(self.enc_proj, enc_feats)]
        parts.append(point_sample(logits, points))
        parts.append(point_sample(torch.sigmoid(logits), points))
        if sdt is not None:
            parts.append(point_sample(sdt, points))
        return torch.cat(parts, dim=1).transpose(1, 2)  # (B,N,F)

    def _refine(self, pf, pts, ctx, base):
        """Residual and log-variance at the points.

        For PointRend the residual is its prediction minus the coarse logit.
        """
        if self.cfg.refiner_type == "pointrend":
            return self.refiner(pf) - base, None
        return self.refiner(pf, pts, ctx)

    # ---------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, provenance: torch.Tensor | None = None,
                n_points: int | None = None) -> dict:
        H, W = x.shape[-2:]
        enc = self._encode(x)
        feat = self.decoder(enc)
        logits_c = self.seg_head(feat)
        sdt_c = torch.tanh(self.sdt_head(feat)) if self.sdt_head is not None else None

        out = {
            "logits_coarse": F.interpolate(logits_c, (H, W), mode="bilinear", align_corners=False),
        }
        if sdt_c is not None:
            out["sdt_coarse"] = F.interpolate(sdt_c, (H, W), mode="bilinear", align_corners=False)

        protos = None
        if self.cfg.use_pfm:
            pin, pout, aff_in, aff_out, p = self.pfm.prototypes(feat, logits_c.detach())
            if self.cfg.pfm_redecode:
                feat = self.pfm.redecode(
                    feat, aff_in, aff_out, p,
                    sdt_c.detach() if sdt_c is not None else None)
                logits_c = self.seg_head2(feat)
                sdt_c = torch.tanh(self.sdt_head2(feat)) if self.sdt_head2 is not None else sdt_c
                out["logits_pfm"] = F.interpolate(logits_c, (H, W), mode="bilinear",
                                                  align_corners=False)
                if sdt_c is not None:
                    out["sdt_pfm"] = F.interpolate(sdt_c, (H, W), mode="bilinear",
                                                   align_corners=False)
            protos = [pin, pout, feat.mean(dim=(2, 3))]
        if protos is None:
            g = feat.mean(dim=(2, 3))
            protos = [g, g, g]

        logits_full = F.interpolate(logits_c, (H, W), mode="bilinear", align_corners=False)
        sdt_full = (F.interpolate(sdt_c, (H, W), mode="bilinear", align_corners=False)
                    if sdt_c is not None else None)
        out["logits"] = logits_full
        if sdt_full is not None:
            out["sdt"] = sdt_full

        if not self.cfg.use_btr:
            return out

        ctx = (None if self.cfg.refiner_type == "pointrend"
               else self.refiner.build_context(protos, provenance))
        if self.training:
            # grid_frac > 0 selects on the upsampled map as at inference (the paper uses 0)
            amb = (ambiguity_map(logits_full, sdt_full, self.alpha) if self.cfg.grid_frac > 0
                   else ambiguity_map(logits_c, sdt_c, self.alpha))
            n = n_points or self.cfg.n_points_train
            pts = sample_band_points(amb, n, self.cfg.oversample_ratio,
                                     self.cfg.importance_frac, self.cfg.grid_frac)
            pf = self._gather_point_feats(feat, enc, logits_c, sdt_c, pts)
            base = point_sample(logits_c, pts)[:, 0]
            delta, logvar = self._refine(pf, pts, ctx, base)
            out.update({
                "points": pts,  # (B,N,2) normalised (x,y)
                "point_logits": base + delta,  # refined logits at those points
                "point_logvar": logvar,
                "point_delta": delta,
            })
            return out

        out["logits"] = self._subdivision_inference(feat, enc, logits_c, sdt_c, ctx, (H, W))
        return out

    # ---------------------------------------------------------------- inference
    def _subdivision_inference(self, feat, enc, logits, sdt, ctx, full_hw):
        """Coarse-to-fine: double the resolution, re-score only the most ambiguous cells."""
        cfg = self.cfg
        for _ in range(cfg.subdivision_steps):
            h, w = logits.shape[-2:]
            nh, nw = min(h * 2, full_hw[0]), min(w * 2, full_hw[1])
            logits = F.interpolate(logits, (nh, nw), mode="bilinear", align_corners=False)
            sdt_u = (F.interpolate(sdt, (nh, nw), mode="bilinear", align_corners=False)
                     if sdt is not None else None)
            amb = ambiguity_map(logits, sdt_u, self.alpha)
            pts, idx = topk_band_points(amb, cfg.n_points_test)
            pf = self._gather_point_feats(feat, enc, logits, sdt, pts)
            base = torch.gather(logits.view(logits.shape[0], -1), 1, idx)
            delta, _ = self._refine(pf, pts, ctx, base)
            # out-of-place scatter keeps autograd working if this runs with grad enabled
            logits = logits.view(logits.shape[0], 1, -1).scatter(
                2, idx.unsqueeze(1), (base + delta).unsqueeze(1)
            ).view(logits.shape[0], 1, nh, nw)
        if logits.shape[-2:] != tuple(full_hw):
            logits = F.interpolate(logits, full_hw, mode="bilinear", align_corners=False)
        return logits
