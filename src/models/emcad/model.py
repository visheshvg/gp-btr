"""EMCAD (Rahman and Marculescu, CVPR 2024) with the settings of the official binary-segmentation
script. The network files of the official repository go in this folder (see README.md).
"""
from __future__ import annotations

from pathlib import Path

import torch.nn as nn
import torch.nn.functional as F

from .networks import EMCADNet

PRETRAINED_DIR = Path(__file__).resolve().parents[3] / "pretrained_pth" / "pvt"


class EMCADSeg(nn.Module):
    def __init__(self, pretrained: bool = True, kernel_sizes=(1, 3, 5), expansion_factor: int = 2,
                 lgag_ks: int = 3, activation: str = "relu6"):
        super().__init__()
        if pretrained and not (PRETRAINED_DIR / "pvt_v2_b2.pth").exists():
            raise FileNotFoundError(f"missing ImageNet PVTv2-B2 weights: {PRETRAINED_DIR / 'pvt_v2_b2.pth'}")
        net = EMCADNet(num_classes=1, kernel_sizes=list(kernel_sizes), expansion_factor=expansion_factor,
                       dw_parallel=True, add=True, lgag_ks=lgag_ks, activation=activation, encoder="pvt_v2_b2",
                       pretrain=pretrained, pretrained_dir=str(PRETRAINED_DIR))
        self.encoder = net.backbone
        self.decoder = net.decoder
        self.heads = nn.ModuleList([net.out_head4, net.out_head3, net.out_head2, net.out_head1])

    def forward(self, x, provenance=None, **kw):
        x1, x2, x3, x4 = self.encoder(x)
        dec = self.decoder(x4, [x3, x2, x1])
        p4, p3, p2, p1 = [F.interpolate(h(d), scale_factor=s, mode="bilinear")
                          for h, d, s in zip(self.heads, dec, (32, 16, 8, 4))]
        out = {"logits": p1}
        if self.training:
            out["aux_logits"] = [p4, p3, p2, p4 + p3 + p2 + p1]
        return out
