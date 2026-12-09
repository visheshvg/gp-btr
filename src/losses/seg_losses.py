"""Loss functions."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Batch-wise soft Dice on the foreground channel, averaged over samples."""
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.dim()))
    inter = (p * target).sum(dims)
    denom = p.sum(dims) + target.sum(dims)
    return (1.0 - (2 * inter + eps) / (denom + eps)).mean()


def tversky_loss(logits, target, alpha: float = 0.3, beta: float = 0.7, eps: float = 1.0):
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.dim()))
    tp = (p * target).sum(dims)
    fp = (p * (1 - target)).sum(dims)
    fn = ((1 - p) * target).sum(dims)
    return (1.0 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


def focal_bce(logits, target, gamma: float = 2.0, alpha: float = 0.25, reduction: str = "mean"):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    loss = bce * ((1 - p_t) ** gamma)
    if alpha is not None:
        a_t = alpha * target + (1 - alpha) * (1 - target)
        loss = a_t * loss
    if reduction == "none":
        return loss
    return loss.mean()


class SegLoss(nn.Module):
    """BCE + soft Dice."""

    def __init__(self, bce_w: float = 1.0, dice_w: float = 1.0, focal: bool = False,
                 focal_gamma: float = 2.0):
        super().__init__()
        self.bce_w, self.dice_w, self.focal, self.focal_gamma = bce_w, dice_w, focal, focal_gamma

    def forward(self, logits, target, pixel_weight: torch.Tensor | None = None) -> torch.Tensor:
        if self.focal:
            per_pix = focal_bce(logits, target, gamma=self.focal_gamma, alpha=None, reduction="none")
        else:
            per_pix = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if pixel_weight is not None:
            per_pix = per_pix * pixel_weight
            ce = per_pix.sum() / pixel_weight.sum().clamp_min(1e-6)
        else:
            ce = per_pix.mean()
        return self.bce_w * ce + self.dice_w * soft_dice_loss(logits, target)


def sdt_loss(pred_sdt: torch.Tensor, target_sdt: torch.Tensor, near_weight: float = 3.0,
             near_thresh: float = 0.25) -> torch.Tensor:
    """L1 on the truncated signed distance field, up-weighted near the boundary."""
    l1 = (pred_sdt - target_sdt).abs()
    w = torch.ones_like(target_sdt)
    w = torch.where(target_sdt.abs() < near_thresh, torch.full_like(w, near_weight), w)
    return (l1 * w).sum() / w.sum().clamp_min(1e-6)


def heteroscedastic_band_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    log_var: torch.Tensor,
    reg_weight: float = 1.0,
    is_synth: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reliability-gated point loss."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if is_synth is None:
        gate = torch.exp(-log_var)
        loss = (gate * bce + reg_weight * log_var).mean()
        return loss, gate.mean().detach()

    m = is_synth.view(-1, 1).float()  # 1 for synthetic rows
    gate = torch.exp(-log_var)
    gated = gate * bce + reg_weight * log_var
    loss = (m * gated + (1 - m) * bce).mean()
    denom = m.sum().clamp_min(1.0)
    mean_gate = ((m * gate).sum() / denom / max(gate.shape[1], 1)).detach()
    return loss, mean_gate
