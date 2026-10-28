#!/usr/bin/env python3
"""
BrainVision 3D - Loss Functions and Evaluation Metrics for BraTS Tumor Segmentation
Part of Phase 2: Model & Losses
Optimized for NVIDIA RTX 3050 (6 GB VRAM)

Loss Architectures:
1. RegionDiceLoss: Multi-label Soft Dice loss across overlapping regions (WT, TC, ET) via Sigmoid.
2. RegionDiceBCELoss: Hybrid Dice + BCEWithLogits loss tailored for BraTS 3-channel region targets.
3. Legacy SoftDiceLoss & DiceCELoss: Preserved for multi-class mutually exclusive configurations.
4. Evaluation Metrics: compute_region_dice_scores (WT, TC, ET, Mean Dice) & compute_brats_metrics.
"""

from typing import Dict, Tuple, Optional, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Region-Based Loss Functions (BraTS 3-Channel Standard: WT, TC, ET)
# ==============================================================================

class RegionDiceLoss(nn.Module):
    """
    Multi-label Soft Dice Loss for overlapping BraTS regions (WT, TC, ET).
    Applies sigmoid activation to logits per channel.
    """
    def __init__(self, smooth: float = 1e-5, channel_weights: Optional[List[float]] = None):
        super().__init__()
        self.smooth = smooth
        self.channel_weights = channel_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: shape (B, 3, D, H, W)
        targets: shape (B, 3, D, H, W) binary (0.0 or 1.0)
        """
        probs = torch.sigmoid(logits)
        dims = (2, 3, 4)
        intersection = torch.sum(probs * targets, dim=dims)
        cardinality = torch.sum(probs * probs, dim=dims) + torch.sum(targets * targets, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score  # Shape: (B, 3)

        if self.channel_weights is not None:
            weights = torch.tensor(self.channel_weights, device=logits.device, dtype=torch.float32)
            dice_loss = dice_loss * weights[None, :]

        return dice_loss.mean()


class RegionDiceBCELoss(nn.Module):
    """
    Hybrid region-based loss combining Soft Dice and BCEWithLogits for BraTS 2020.
    L = dice_weight * RegionDiceLoss + bce_weight * BCEWithLogitsLoss
    """
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        channel_weights: Optional[List[float]] = None,
        pos_weight: Optional[torch.Tensor] = None,
        smooth: float = 1e-5
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss_fn = RegionDiceLoss(smooth=smooth, channel_weights=channel_weights)
        self.bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        dice = self.dice_loss_fn(logits, targets)
        bce = self.bce_loss_fn(logits, targets)
        total_loss = self.dice_weight * dice + self.bce_weight * bce

        # Compute individual region Dice metrics
        with torch.no_grad():
            scores = compute_region_dice_scores(logits, targets)

        metrics = {
            "loss": float(total_loss.item()),
            "dice_loss": float(dice.item()),
            "bce_loss": float(bce.item()),
            "dice_wt": scores["dice_wt"],
            "dice_tc": scores["dice_tc"],
            "dice_et": scores["dice_et"],
            "mean_dice": scores["mean_dice"]
        }
        return total_loss, metrics


def compute_region_dice_scores(
    logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-5
) -> Dict[str, float]:
    """
    Compute binary Dice scores across the 3 BraTS regions:
      Channel 0: WT (Whole Tumor)
      Channel 1: TC (Tumor Core)
      Channel 2: ET (Enhancing Tumor)
    """
    if logits_or_probs.min() < 0.0 or logits_or_probs.max() > 1.0:
        probs = torch.sigmoid(logits_or_probs)
    else:
        probs = logits_or_probs

    pred_bin = (probs >= threshold).float()
    target_bin = (targets >= 0.5).float()

    dice_scores = {}
    region_names = ["dice_wt", "dice_tc", "dice_et"]

    for idx, name in enumerate(region_names):
        p = pred_bin[:, idx]
        t = target_bin[:, idx]
        intersection = torch.sum(p * t).item()
        cardinality = torch.sum(p).item() + torch.sum(t).item()
        if cardinality == 0:
            score = 1.0  # Perfect score if both prediction and ground truth are empty
        else:
            score = (2.0 * intersection + smooth) / (cardinality + smooth)
        dice_scores[name] = float(score)

    dice_scores["mean_dice"] = float(
        (dice_scores["dice_wt"] + dice_scores["dice_tc"] + dice_scores["dice_et"]) / 3.0
    )
    return dice_scores


# ==============================================================================
# Legacy Multi-Class Loss Functions (4 Mutually Exclusive Classes)
# ==============================================================================

class SoftDiceLoss(nn.Module):
    """
    Multi-class Soft Dice Loss with smooth factor.
    Computes average Dice loss across foreground classes (ignoring background by default).
    """
    def __init__(self, smooth: float = 1e-5, include_background: bool = False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        start_class = 0 if self.include_background else 1
        dice_losses = []

        for c in range(start_class, num_classes):
            p = probs[:, c]
            y = targets_one_hot[:, c]

            intersection = torch.sum(p * y)
            cardinality = torch.sum(p * p) + torch.sum(y * y)

            dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
            dice_losses.append(1.0 - dice)

        if len(dice_losses) == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        return torch.stack(dice_losses).mean()


class DiceCELoss(nn.Module):
    """
    Hybrid loss: Weighted combination of Soft Dice Loss and Cross-Entropy Loss.
    """
    def __init__(
        self,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
        class_weights: torch.Tensor = None,
        smooth: float = 1e-5
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = SoftDiceLoss(smooth=smooth, include_background=False)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        total_loss = self.ce_weight * ce + self.dice_weight * dice

        metrics = {
            'loss': float(total_loss.item()),
            'ce_loss': float(ce.item()),
            'dice_loss': float(dice.item())
        }
        return total_loss, metrics


def compute_dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> float:
    """Compute binary Dice score between binary boolean/0-1 tensors."""
    pred_bool = (pred > 0).float()
    target_bool = (target > 0).float()
    intersection = torch.sum(pred_bool * target_bool).item()
    cardinality = torch.sum(pred_bool).item() + torch.sum(target_bool).item()
    if cardinality == 0:
        return 1.0
    return (2.0 * intersection + smooth) / (cardinality + smooth)


def compute_brats_metrics(pred_seg: torch.Tensor, target_seg: torch.Tensor) -> Dict[str, float]:
    """Compute official BraTS composite evaluation metrics."""
    with torch.no_grad():
        pred_et = (pred_seg == 3) | (pred_seg == 4)
        target_et = (target_seg == 3) | (target_seg == 4)

        pred_tc = (pred_seg == 1) | pred_et
        target_tc = (target_seg == 1) | target_et

        pred_wt = (pred_seg > 0)
        target_wt = (target_seg > 0)

        dice_et = compute_dice_score(pred_et, target_et)
        dice_tc = compute_dice_score(pred_tc, target_tc)
        dice_wt = compute_dice_score(pred_wt, target_wt)
        mean_dice = (dice_et + dice_tc + dice_wt) / 3.0

        return {
            'dice_wt': float(dice_wt),
            'dice_tc': float(dice_tc),
            'dice_et': float(dice_et),
            'mean_dice': float(mean_dice)
        }


if __name__ == "__main__":
    print("Self-testing RegionDiceBCELoss...")
    criterion = RegionDiceBCELoss()
    dummy_logits = torch.randn(2, 3, 32, 32, 32)
    dummy_targets = torch.randint(0, 2, (2, 3, 32, 32, 32)).float()

    loss, metrics = criterion(dummy_logits, dummy_targets)
    print("Loss value:", loss.item())
    print("Metrics:", metrics)
    print("RegionDiceBCELoss self-test PASSED successfully!")
