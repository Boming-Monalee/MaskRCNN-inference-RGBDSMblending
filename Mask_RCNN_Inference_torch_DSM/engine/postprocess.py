# engine/postprocess.py
# -*- coding: utf-8 -*-
"""
Post-processing utilities for instance segmentation:
- run_instance_suppression: mask-level duplicate removal (containment + mask IoU NMS)
- assign_overlap_pixels_to_best_mask: resolve overlapping pixels so that each pixel
  belongs to at most one instance (the highest-score one).
"""

from typing import List

import numpy as np
import torch


def _ensure_mask_shape(masks: torch.Tensor) -> torch.Tensor:
    """
    Ensure masks shape is [N, H, W].
    Accepts [N,1,H,W] or [N,H,W].
    """
    if masks.dim() == 4:
        # [N, 1, H, W] -> [N, H, W]
        return masks[:, 0, :, :]
    elif masks.dim() == 3:
        return masks
    else:
        raise ValueError(f"Unsupported mask shape: {masks.shape}")


def _binarize_masks(masks: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """
    Binarize masks in [0,1] to bool: masks > thr.
    Input: [N,H,W] or [N,1,H,W]
    Output: [N,H,W], dtype=bool
    """
    m = _ensure_mask_shape(masks)
    return (m > thr).to(torch.bool)


def _compute_mask_iou(bin_masks: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU between binary masks.

    Args:
        bin_masks: [N,H,W], bool

    Returns:
        iou_mat: [N,N], float
    """
    n = bin_masks.shape[0]
    if n == 0:
        return bin_masks.new_zeros((0, 0), dtype=torch.float32)

    # Flatten to [N, H*W]
    bm = bin_masks.view(n, -1).float()
    inter = torch.matmul(bm, bm.t())  # [N,N], intersection counts

    areas = bm.sum(dim=1)  # [N]
    # broadcast: areas[i] + areas[j] - inter[i,j]
    union = areas[:, None] + areas[None, :] - inter
    # avoid division by zero
    union = torch.clamp(union, min=1.0)

    iou = inter / union
    return iou


def run_instance_suppression(
    masks: torch.Tensor,
    scores: torch.Tensor,
    containment_thr: float = 0.9,
    mask_nms_thr: float = 0.5,
    binarize_thr: float = 0.5,
) -> torch.Tensor:
    """
    Instance-level suppression based on mask overlap:

    1) Containment-like suppression:
       - If mask A and B overlap a lot, and the intersection
         covers most of the smaller mask (intersection / min(areaA,areaB) >= containment_thr),
         we treat them as duplicates and keep only the higher-score one.

    2) Mask IoU NMS:
       - Greedy NMS on mask IoU (intersection / union).
       - Like box NMS but computed on binary masks.

    Args:
        masks: [N,1,H,W] or [N,H,W], float or prob in [0,1]
        scores: [N]
        containment_thr: float in [0,1], high overlap ratio for containment
        mask_nms_thr: float in [0,1], IoU threshold for mask NMS
        binarize_thr: threshold to binarize masks

    Returns:
        keep_idx: LongTensor of kept indices (sorted by score desc)
    """
    device = masks.device
    if masks.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    # 1) Binarize
    bin_masks = _binarize_masks(masks, thr=binarize_thr)  # [N,H,W], bool
    n = bin_masks.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=device)

    # Areas
    areas = bin_masks.view(n, -1).sum(dim=1).float()  # [N]

    # Sort by score DESC
    order = torch.argsort(scores, descending=True)  # [N]

    # ========== Step 1: containment-like suppression ==========
    kept_after_containment: List[int] = []

    for idx in order.tolist():
        if not bin_masks[idx].any():
            continue

        keep_flag = True
        for kept in kept_after_containment:
            # Intersection
            inter = (bin_masks[idx] & bin_masks[kept]).sum().float()
            if inter <= 0:
                continue

            small_area = torch.min(areas[idx], areas[kept])
            overlap_ratio = inter / torch.clamp(small_area, min=1.0)
            # 如果小的那块大部分都被另一块覆盖，则认为是重复
            if overlap_ratio >= containment_thr:
                # idx 的分数更低（因为 order 中 kept 在 idx 之前），直接丢弃
                keep_flag = False
                break

        if keep_flag:
            kept_after_containment.append(idx)

    if not kept_after_containment:
        return torch.empty(0, dtype=torch.long, device=device)

    kept_after_containment = torch.tensor(
        kept_after_containment, dtype=torch.long, device=device
    )

    # 如果只剩一个，就没必要再做 NMS 了
    if kept_after_containment.numel() == 1 or mask_nms_thr <= 0.0:
        # 返回时仍按 score 降序（已经是）
        return kept_after_containment

    # 计算被保留这批 mask 的 IoU 矩阵
    bm_kept = bin_masks[kept_after_containment]  # [M,H,W]
    iou_mat = _compute_mask_iou(bm_kept)  # [M,M]
    M = iou_mat.shape[0]

    # ========== Step 2: mask IoU NMS ==========
    # 仍然在 kept_after_containment 内部做贪心 NMS
    # 这里我们再按分数降序遍历
    scores_kept = scores[kept_after_containment]
    order2 = torch.argsort(scores_kept, descending=True)  # indices in 0..M-1

    final_keep: List[int] = []
    suppressed = torch.zeros(M, dtype=torch.bool, device=device)

    for i in order2.tolist():
        if suppressed[i]:
            continue
        final_keep.append(i)
        # 抑制 IoU 过高的后续项
        ious = iou_mat[i]  # [M]
        suppress_mask = ious >= mask_nms_thr
        suppressed = suppressed | suppress_mask

    # final_keep 是 kept_after_containment 中的索引
    final_keep = kept_after_containment[torch.tensor(final_keep, dtype=torch.long, device=device)]
    return final_keep


def assign_overlap_pixels_to_best_mask(
    masks: torch.Tensor,
    scores: torch.Tensor,
    binarize_thr: float = 0.5,
) -> torch.Tensor:
    """
    Resolve overlapping pixels between remaining instances.

    Idea:
      - We want to keep all instances (no suppression here),
        but *each pixel* should belong to at most one instance.
      - When multiple masks cover the same pixel, assign that pixel
        to the mask with the highest score.

    Args:
        masks: [N,1,H,W] or [N,H,W], prob masks in [0,1]
        scores: [N]
        binarize_thr: threshold for binarizing masks

    Returns:
        new_masks: same shape as input (float32 0/1), but without pixel overlap.
    """
    if masks.numel() == 0:
        return masks

    device = masks.device
    orig_dim = masks.dim()

    # [N,H,W] bool
    bin_masks = _binarize_masks(masks, thr=binarize_thr)  # [N,H,W]
    N, H, W = bin_masks.shape

    if N == 1:
        # Only one mask -> nothing to resolve
        return masks

    # Convert to numpy for simpler pixel-wise logic
    bin_np = bin_masks.cpu().numpy()  # [N,H,W], bool
    scores_np = scores.detach().cpu().numpy()  # [N]

    # We will fill out_masks such that each pixel is owned by at most one instance.
    out_np = np.zeros_like(bin_np, dtype=bool)  # [N,H,W]
    assigned = np.zeros((H, W), dtype=bool)     # track which pixels already assigned

    # Process instances in descending score order so high-score instances win.
    order = np.argsort(-scores_np)  # indices sorted by score desc

    for idx in order:
        m = bin_np[idx]  # [H,W], bool
        # Pixels that this instance wants to own, but not already assigned
        new_pixels = np.logical_and(m, np.logical_not(assigned))  # [H,W]
        if not new_pixels.any():
            continue
        out_np[idx] = new_pixels
        assigned = np.logical_or(assigned, new_pixels)

    # Convert back to torch float masks with original shape
    out_masks = torch.from_numpy(out_np.astype(np.float32)).to(device)  # [N,H,W]
    if orig_dim == 4:
        out_masks = out_masks.unsqueeze(1)  # [N,1,H,W]

    return out_masks
