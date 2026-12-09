"""Model registry. Every model returns a dict with at least "logits" of shape (B, 1, H, W)."""
from __future__ import annotations

from dataclasses import asdict

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from src.models.bandseg import BANDSeg, BANDSegConfig


class SMPWrapper(nn.Module):
    """Adapts a segmentation_models_pytorch model to the dict interface."""

    def __init__(self, model: nn.Module, name: str):
        super().__init__()
        self.model = model
        self.name = name

    def forward(self, x, provenance=None, **kw):
        return {"logits": self.model(x)}


_SMP_BASELINES = {
    "unet_r34":        (smp.Unet,          dict(encoder_name="resnet34")),
    "unet_r50":        (smp.Unet,          dict(encoder_name="resnet50")),
    "unetpp_r34":      (smp.UnetPlusPlus,  dict(encoder_name="resnet34")),
    "deeplabv3p_r50":  (smp.DeepLabV3Plus, dict(encoder_name="resnet50")),
    "segformer_mitb2": (smp.Segformer,     dict(encoder_name="mit_b2")),
    "upernet_swint":   (smp.UPerNet,       dict(encoder_name="tu-swin_tiny_patch4_window7_224")),
    "upernet_convnextt": (smp.UPerNet,     dict(encoder_name="tu-convnext_tiny")),
    "fpn_r50":         (smp.FPN,           dict(encoder_name="resnet50")),
}


def build_model(name: str, pretrained: bool = True, img_size: int = 512, **overrides) -> nn.Module:
    weights = "imagenet" if pretrained else None

    if name in _SMP_BASELINES:
        ctor, kw = _SMP_BASELINES[name]
        kw = dict(kw)
        # Window-attention backbones bake the input resolution into their relative
        # position tables, so the training resolution has to be declared up front.
        if "swin" in kw.get("encoder_name", ""):
            kw["img_size"] = img_size
        kw.update(overrides)
        model = ctor(encoder_weights=weights, in_channels=3, classes=1, **kw)
        return SMPWrapper(model, name)

    if name == "emcad_pvtb2":
        # EMCAD, official network code (see README.md)
        from src.models.emcad.model import EMCADSeg
        return EMCADSeg(pretrained=pretrained, **overrides)

    if name == "cto_r2n50":
        # CTO, official network code (see README.md)
        from src.models.cto.model import CTOSeg
        return CTOSeg(pretrained=pretrained, **overrides)

    if name.startswith("bandseg"):
        cfg = BANDSegConfig(encoder_weights=weights)
        # bandseg_<encoder> shorthand, e.g. bandseg_r50 / bandseg_mitb2
        alias = {"r50": "resnet50", "r34": "resnet34", "mitb2": "mit_b2",
                 "convnextt": "tu-convnext_tiny", "swint": "tu-swin_tiny_patch4_window7_224",
                 "pvtv2b2": "tu-pvt_v2_b2"}
        parts = name.split("_", 1)
        if len(parts) == 2 and parts[1] in alias:
            cfg.encoder = alias[parts[1]]
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise KeyError(f"unknown BANDSegConfig field: {k}")
            setattr(cfg, k, v)
        return BANDSeg(cfg)

    raise KeyError(f"unknown model '{name}'. Available: "
                   f"{sorted(_SMP_BASELINES)} + bandseg_<encoder> + emcad_pvtb2 + cto_r2n50")


def model_summary(model: nn.Module, input_size=(1, 3, 512, 512), device="cuda") -> dict:
    """Params + a measured forward-pass FLOP count (via torch's flop counter when available)."""
    n_params = sum(p.numel() for p in model.parameters())
    info = {"params_M": round(n_params / 1e6, 2)}
    try:
        from torch.utils.flop_counter import FlopCounterMode

        model = model.to(device).eval()
        x = torch.randn(*input_size, device=device)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                model(x)
        info["gflops"] = round(fc.get_total_flops() / 1e9, 2)
    except Exception as e:  # FLOP counting is optional
        info["gflops"] = None
        info["gflops_error"] = str(e)[:200]
    return info


def bandseg_config_dict(model: nn.Module) -> dict | None:
    return asdict(model.cfg) if isinstance(model, BANDSeg) else None
