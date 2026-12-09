"""CTO (Lin et al., Medical Image Analysis 2025, StitchViT version) in the registry interface.

The boundary term is a binary soft Dice on the boundary probability. The released training code
applies a channel softmax to this single-channel map, which makes the term constant. The network
files of the official repository go in this folder (see README.md).
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .CTO_net_Stitch_ViT import CTO_stitchvit

WEIGHTS = Path(__file__).resolve().parents[3] / "pretrained_pth" / "res2net" / "res2net50_v1b_26w_4s-3cf99910.pth"
BOUNDARY_WEIGHT = 3.0
# skimage.morphology.disk(2), the footprint of the official get_gt_bnd
DISK2 = torch.tensor([[0, 0, 1, 0, 0],
                      [0, 1, 1, 1, 0],
                      [1, 1, 1, 1, 1],
                      [0, 1, 1, 1, 0],
                      [0, 0, 1, 0, 0]], dtype=torch.float32)


def outer_boundary(mask: torch.Tensor) -> torch.Tensor:
    """Official CTO boundary target: dilation of the mask with disk(2) minus the mask."""
    m = (mask > 0.5).float()
    dil = F.conv2d(m, DISK2.to(m.device)[None, None], padding=2) > 0
    return (dil & (m == 0)).float()


def boundary_loss(edge_prob: torch.Tensor, mask: torch.Tensor, weight: float = BOUNDARY_WEIGHT) -> torch.Tensor:
    """Binary soft Dice between CTO's boundary probability map and the boundary target, per image."""
    p = edge_prob.float()
    t = outer_boundary(mask)
    tp = (p * t).sum((2, 3))
    fp = (p * (1 - t)).sum((2, 3))
    fn = ((1 - p) * t).sum((2, 3))
    return weight * (1 - (2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8)).mean()


class CTOSeg(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.net = CTO_stitchvit(1, pretrained=False)
        if pretrained:
            if not WEIGHTS.exists():
                raise FileNotFoundError(f"missing ImageNet Res2Net-50 weights: {WEIGHTS}")
            self.net.encoder.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))

    def forward(self, x, provenance=None, **kw):
        o3, o2, o1, oe = self.net(x)
        out = {"logits": o1}
        if self.training:
            out["aux_logits"] = [o3, o2]
            out["extra_loss"] = partial(boundary_loss, oe)
        return out
