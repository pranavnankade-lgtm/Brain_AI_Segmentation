#!/usr/bin/env python3
"""
BrainVision 3D - Loss Functions and Evaluation Metrics for BraTS Tumor Segmentation
Part of Phase 2: Model & Losses
Optimized for NVIDIA RTX 3050 (6 GB VRAM)

Loss Architectures:
1. validate_channel_weights: Validates 3-channel weights for WT, TC, ET regions.
2. RegionDiceLoss: Multi-label Soft Dice loss across overlapping regions (WT, TC, ET) via Sigmoid.
3. RegionFocalLoss: Multi-label Focal Loss for hard tumor voxel mining with class weights.
4. RegionTverskyLoss: Multi-label Tversky Loss optimizing precision vs. recall (alpha/beta balance).
5. RegionDiceBCELoss: Composite hybrid loss combining Soft Dice, BCEWithLogits, Focal, and Tversky.
   Supports Deep Supervision with hierarchical auxiliary downsampled losses.
6. Legacy SoftDiceLoss & DiceCELoss: Preserved for multi-class mutually exclusive configurations.
7. Evaluation Metrics: compute_region_dice_scores (WT, TC, ET, Mean Dice) & compute_brats_metrics.
"""

from typing import Dict, Tuple, Optional, List, Union, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Channel Weight Validation Helper
# ==============================================================================

def validate_channel_weights(weights: Any, expected_len: int = 3) -> torch.Tensor:
    """
    Validate that channel weights has the expected length (default 3 for WT, TC, ET),
    contains only finite, non-negative numbers, and returns a 1D float32 torch.Tensor.
    """
    if weights is None:
        raise ValueError("channel_weights cannot be None when validation is requested.")

    if isinstance(weights, (list, tuple)):
        if len(weights) != expected_len:
            raise ValueError(
                f"channel_weights must have length {expected_len} (for WT, TC, ET), got length {len(weights)}."
            )
        for idx, w in enumerate(weights):
            if not isinstance(w, (int, float, np.floating, np.integer)):
                raise TypeError(f"channel_weights element at index {idx} must be a number, got {type(w).__name__}.")
            if not np.isfinite(w):
                raise ValueError(f"channel_weights element at index {idx} must be finite, got {w}.")
            if w < 0:
                raise ValueError(f"channel_weights element at index {idx} must be non-negative, got {w}.")
        return torch.tensor(weights, dtype=torch.float32)

    elif isinstance(weights, torch.Tensor):
        if weights.numel() != expected_len:
            raise ValueError(
                f"channel_weights tensor must have {expected_len} elements, got {weights.numel()}."
            )
        flat = weights.flatten()
        if not torch.all(torch.isfinite(flat)):
            raise ValueError("channel_weights tensor contains non-finite values (inf or nan).")
        if torch.any(flat < 0):
            raise ValueError("channel_weights tensor contains negative values.")
        return flat.float()

    else:
        raise TypeError(
            f"channel_weights must be a list, tuple, or torch.Tensor, got {type(weights).__name__}."
        )


# ==============================================================================
# Region-Based Loss Functions (BraTS 3-Channel Standard: WT, TC, ET)
# ==============================================================================

class RegionDiceLoss(nn.Module):
    """
    Multi-label Soft Dice Loss for overlapping BraTS regions (WT, TC, ET).
    Applies sigmoid activation to logits per channel.
    """
    def __init__(
        self,
        smooth: float = 1e-5,
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None
    ):
        super().__init__()
        self.smooth = smooth
        self.channel_weights = validate_channel_weights(channel_weights, 3) if channel_weights is not None else None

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
            weights = self.channel_weights.to(logits.device)
            dice_loss = dice_loss * weights[None, :]

        return dice_loss.mean()


class RegionFocalLoss(nn.Module):
    """
    Multi-label Focal Loss for overlapping BraTS regions (WT, TC, ET).
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t + eps)
    where p_t = p if y=1 else (1 - p).
    Numerically stable implementation using binary_cross_entropy_with_logits.
    """
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None,
        eps: float = 1e-8
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.channel_weights = validate_channel_weights(channel_weights, 3) if channel_weights is not None else None
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: shape (B, 3, D, H, W)
        targets: shape (B, 3, D, H, W) binary (0.0 or 1.0)
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        p_t = torch.clamp(p_t, self.eps, 1.0 - self.eps)

        if self.alpha is not None and self.alpha >= 0:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        else:
            alpha_t = 1.0

        focal_weight = alpha_t * torch.pow((1.0 - p_t), self.gamma)
        loss = focal_weight * bce  # shape: (B, 3, D, H, W)

        # Average over spatial dimensions -> (B, 3)
        loss = loss.mean(dim=(2, 3, 4))

        if self.channel_weights is not None:
            weights = self.channel_weights.to(logits.device)
            loss = loss * weights[None, :]

        return loss.mean()


class RegionTverskyLoss(nn.Module):
    """
    Multi-label Tversky Loss for overlapping BraTS regions (WT, TC, ET).
    Tversky Index:
        TI = (TP + smooth) / (TP + alpha * FN + beta * FP + smooth)
    Loss = 1 - TI
    Supports channel weights for WT, TC, ET.
    """
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1e-5,
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.channel_weights = validate_channel_weights(channel_weights, 3) if channel_weights is not None else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: shape (B, 3, D, H, W)
        targets: shape (B, 3, D, H, W) binary (0.0 or 1.0)
        """
        probs = torch.sigmoid(logits)
        dims = (2, 3, 4)
        tp = torch.sum(probs * targets, dim=dims)
        fn = torch.sum((1.0 - probs) * targets, dim=dims)
        fp = torch.sum(probs * (1.0 - targets), dim=dims)

        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        loss = 1.0 - tversky  # shape: (B, 3)

        if self.channel_weights is not None:
            weights = self.channel_weights.to(logits.device)
            loss = loss * weights[None, :]

        return loss.mean()


class RegionDiceBCELoss(nn.Module):
    """
    Composite region-based loss combining Soft Dice, BCEWithLogits, Focal, and Tversky losses for BraTS.
    Supports Deep Supervision (list/tuple of logits [main, aux1, aux2]) and custom channel weights.
    """
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        focal_weight: float = 0.0,
        tversky_weight: float = 0.0,
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None,
        pos_weight: Optional[torch.Tensor] = None,
        smooth: float = 1e-5,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        deep_supervision_weights: Tuple[float, ...] = (1.0, 0.5, 0.25)
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.tversky_weight = tversky_weight
        self.ds_weights = deep_supervision_weights

        self.channel_weights = validate_channel_weights(channel_weights, 3) if channel_weights is not None else None

        self.dice_loss_fn = RegionDiceLoss(smooth=smooth, channel_weights=channel_weights) if dice_weight > 0 else None
        self.bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if bce_weight > 0 else None
        self.focal_loss_fn = RegionFocalLoss(gamma=focal_gamma, alpha=focal_alpha, channel_weights=channel_weights) if focal_weight > 0 else None
        self.tversky_loss_fn = RegionTverskyLoss(alpha=tversky_alpha, beta=tversky_beta, smooth=smooth, channel_weights=channel_weights) if tversky_weight > 0 else None

    def _compute_single_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = torch.tensor(0.0, device=logits.device)
        dice_val = 0.0
        bce_val = 0.0
        focal_val = 0.0
        tversky_val = 0.0

        if self.dice_weight > 0 and self.dice_loss_fn is not None:
            dice = self.dice_loss_fn(logits, targets)
            total = total + self.dice_weight * dice
            dice_val = float(dice.item())

        if self.bce_weight > 0 and self.bce_loss_fn is not None:
            if self.channel_weights is not None:
                raw_bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                raw_bce = raw_bce.mean(dim=(2, 3, 4))
                w = self.channel_weights.to(logits.device)
                bce = (raw_bce * w[None, :]).mean()
            else:
                bce = self.bce_loss_fn(logits, targets)
            total = total + self.bce_weight * bce
            bce_val = float(bce.item())

        if self.focal_weight > 0 and self.focal_loss_fn is not None:
            focal = self.focal_loss_fn(logits, targets)
            total = total + self.focal_weight * focal
            focal_val = float(focal.item())

        if self.tversky_weight > 0 and self.tversky_loss_fn is not None:
            tversky = self.tversky_loss_fn(logits, targets)
            total = total + self.tversky_weight * tversky
            tversky_val = float(tversky.item())

        metrics = {
            "loss": float(total.item()),
            "dice_loss": dice_val,
            "bce_loss": bce_val,
            "focal_loss": focal_val,
            "tversky_loss": tversky_val,
        }
        return total, metrics

    def forward(
        self,
        logits: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Supports single tensor logits (B, 3, D, H, W) or list/tuple of logits for Deep Supervision.
        When deep supervision is active:
          total_loss = ds_weights[0] * L_main + ds_weights[1] * L_aux1 + ds_weights[2] * L_aux2
        """
        if isinstance(logits, (list, tuple)):
            main_logits = logits[0]
            main_loss, metrics = self._compute_single_loss(main_logits, targets)
            total_loss = self.ds_weights[0] * main_loss

            for i, aux in enumerate(logits[1:]):
                w_idx = i + 1
                w = self.ds_weights[w_idx] if w_idx < len(self.ds_weights) else (self.ds_weights[-1] / (2 ** (w_idx - len(self.ds_weights) + 1)))
                if aux.shape[2:] != targets.shape[2:]:
                    aux_targets = F.interpolate(targets, size=aux.shape[2:], mode="nearest")
                else:
                    aux_targets = targets
                aux_loss, _ = self._compute_single_loss(aux, aux_targets)
                total_loss = total_loss + w * aux_loss

            # Metrics are computed from main logits
            with torch.no_grad():
                scores = compute_region_dice_scores(main_logits, targets)

            metrics.update({
                "loss": float(total_loss.item()),
                "dice_wt": scores["dice_wt"],
                "dice_tc": scores["dice_tc"],
                "dice_et": scores["dice_et"],
                "mean_dice": scores["mean_dice"]
            })
            return total_loss, metrics
        else:
            total_loss, metrics = self._compute_single_loss(logits, targets)
            with torch.no_grad():
                scores = compute_region_dice_scores(logits, targets)
            metrics.update({
                "dice_wt": scores["dice_wt"],
                "dice_tc": scores["dice_tc"],
                "dice_et": scores["dice_et"],
                "mean_dice": scores["mean_dice"]
            })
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

    Handles empty ground-truth masks safely without NaNs.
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
    print("Self-testing RegionDiceBCELoss with new components...")
    criterion = RegionDiceBCELoss(
        dice_weight=1.0,
        bce_weight=1.0,
        focal_weight=0.5,
        tversky_weight=0.5,
        channel_weights=[1.0, 1.0, 1.0]
    )
    dummy_logits = torch.randn(2, 3, 32, 32, 32)
    dummy_targets = torch.randint(0, 2, (2, 3, 32, 32, 32)).float()

    loss, metrics = criterion(dummy_logits, dummy_targets)
    print("Single logits loss:", loss.item())
    print("Metrics:", metrics)

    # Test deep supervision
    aux1 = torch.randn(2, 3, 16, 16, 16)
    aux2 = torch.randn(2, 3, 8, 8, 8)
    ds_loss, ds_metrics = criterion([dummy_logits, aux1, aux2], dummy_targets)
    print("Deep supervision loss:", ds_loss.item())
    print("Deep supervision metrics:", ds_metrics)

    # Test empty targets stability
    empty_targets = torch.zeros(2, 3, 32, 32, 32)
    empty_loss, empty_metrics = criterion(dummy_logits, empty_targets)
    print("Empty targets loss:", empty_loss.item())
    assert np.isfinite(empty_loss.item()), "Empty target loss is not finite!"
    print("RegionDiceBCELoss self-test PASSED successfully!")
