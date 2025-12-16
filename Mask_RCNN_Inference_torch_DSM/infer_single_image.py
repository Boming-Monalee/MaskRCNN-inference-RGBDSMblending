#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-image inference (single GPU) for Mask R-CNN with postprocess.

Now supports in-memory DSM-edge blending preprocessing (masked by polygon json):
Inputs:
  --image         RGB image
  --ndsm          nDSM tif
  --polygon-json  polygon json (expects dict with key "segmentation")

Outputs (out_dir/):
  - predictions.json                      (always)
  - vis/<stem>_overlay.png                (optional --save-vis)
  - masks/<stem>/<k>.npy                  (optional --export-masks)  # decoded from predictions RLE
"""

import argparse, yaml, json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import cv2
from PIL import Image
from pycocotools import mask as mask_utils
from torchvision.transforms import functional as F

from models.mask_rcnn import build_mask_rcnn_model
from engine.postprocess import run_instance_suppression, assign_overlap_pixels_to_best_mask

# Reuse existing code from preprocess_dsm_edge.py (which internally calls dsm_blending.py)
from preprocess_dsm_edge import (
    load_image,
    load_ndsm,
    create_mask_from_polygons,
    preprocess_masked,
)


# ------------------------------------------------------------
# 1) config
# ------------------------------------------------------------
def load_config(cfg_path: Path) -> Dict[str, Any]:
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        cfg = {}
    return cfg


# ------------------------------------------------------------
# 2) load model + weights
# ------------------------------------------------------------
def load_model_and_weights(cfg: Dict[str, Any], ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}

    num_classes = int(model_cfg.get("num_classes", 2))
    backbone = str(model_cfg.get("backbone", "resnet50"))
    use_coco_pretrained = bool(model_cfg.get("use_coco_pretrained", True))
    pretrained_weights = model_cfg.get("pretrained_weights", None)

    model = build_mask_rcnn_model(
        num_classes=num_classes,
        backbone=backbone,
        use_coco_pretrained=use_coco_pretrained,
        pretrained_weights=pretrained_weights,
        device=device,
    )

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")

    model.to(device)
    model.eval()
    return model


# ------------------------------------------------------------
# 3) polygon json loader (minimal, matches your example)
# ------------------------------------------------------------
def load_polygons_from_json(poly_json_path: Path) -> List[List[float]]:
    """
    Minimal loader for your polygon json example:
      json is a dict with key "segmentation"
      segmentation is List[List[float]] in COCO polygon format.
    """
    with poly_json_path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    if not isinstance(obj, dict) or "segmentation" not in obj:
        raise ValueError(f"polygon json must be a dict with key 'segmentation': {poly_json_path}")

    seg = obj["segmentation"]
    if not isinstance(seg, list) or (len(seg) > 0 and not isinstance(seg[0], list)):
        raise ValueError(f"Expected segmentation as List[List[float]] in: {poly_json_path}")

    return seg


# ------------------------------------------------------------
# 4) build tensor with in-memory blending (no saving)
# ------------------------------------------------------------
def read_blended_tensor(
    img_path: Path,
    ndsm_path: Path,
    poly_json_path: Path,
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> Tuple[Image.Image, torch.Tensor]:
    """
    Returns:
      orig_pil: original RGB (for visualization overlay)
      img_t:    tensor from blended image (for model inference)
    """
    rgb = load_image(img_path)          # uint8 HxWx3
    ndsm = load_ndsm(ndsm_path)         # float32 HxW

    # Ensure shape match
    if rgb.shape[:2] != ndsm.shape[:2]:
        ndsm = cv2.resize(ndsm, (rgb.shape[1], rgb.shape[0]))

    polygons = load_polygons_from_json(poly_json_path)
    mask = create_mask_from_polygons(polygons, rgb.shape[:2])  # uint8 0/255

    blended = preprocess_masked(
        rgb=rgb,
        ndsm=ndsm,
        mask=mask,
        edge_weight=edge_weight,
        filter_type=filter_type,
        rgb_weighting=rgb_weighting,
    )  # uint8 HxWx3 (only in memory)

    orig_pil = Image.fromarray(rgb, mode="RGB")
    img_t = F.to_tensor(Image.fromarray(blended, mode="RGB"))  # float32 [0,1], CxHxW
    return orig_pil, img_t


# ------------------------------------------------------------
# 5) rle encode/decode (predictions.json <-> masks)
# ------------------------------------------------------------
def encode_masks_to_rle(masks: torch.Tensor, scores: torch.Tensor) -> List[Dict[str, Any]]:
    """
    masks: [N,1,H,W] or [N,H,W], float in [0,1]
    scores: [N]
    return: [{"score": float, "rle": {"size":[H,W], "counts": str}}, ...]
    """
    if masks.numel() == 0:
        return []

    if masks.dim() == 4:
        masks = masks[:, 0, :, :]
    masks_np = (masks.detach().cpu().numpy() > 0.5).astype(np.uint8)

    out = []
    for i, m in enumerate(masks_np):
        rle = mask_utils.encode(np.asfortranarray(m))
        rle["counts"] = rle["counts"].decode("ascii")
        out.append(
            {
                "score": float(scores[i].detach().cpu().item()),
                "rle": {"size": rle["size"], "counts": rle["counts"]},
            }
        )
    return out


def export_masks_from_pred_entry(pred_entry: Dict[str, Any], out_root: Path) -> Path:
    file_name = pred_entry["file_name"]
    stem = Path(file_name).stem
    out_dir = out_root / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    masks_rle = pred_entry.get("masks_rle", [])
    if not masks_rle:
        return out_dir

    for k, m in enumerate(masks_rle, start=1):
        rle_obj = m.get("rle")
        if not rle_obj:
            continue
        rle_for_dec = {
            "size": rle_obj["size"],
            "counts": rle_obj["counts"].encode("ascii"),
        }
        bin_mask = mask_utils.decode(rle_for_dec)  # HxW uint8
        bin_mask = (bin_mask > 0).astype(np.uint8)
        np.save(out_dir / f"{k}.npy", bin_mask)

    return out_dir


# ------------------------------------------------------------
# 6) visualization (optional)
# ------------------------------------------------------------
def _random_color(idx: int) -> Tuple[int, int, int]:
    rng = np.random.RandomState(idx * 9973 + 17)
    return int(rng.randint(64, 256)), int(rng.randint(64, 256)), int(rng.randint(64, 256))


def save_overlay(image_pil: Image.Image, masks: torch.Tensor, scores: torch.Tensor, save_path: Path) -> None:
    img = image_pil.convert("RGBA")

    if masks.numel() == 0:
        img.save(str(save_path))
        return

    if masks.dim() == 4:
        masks = masks[:, 0, :, :]

    canvas = np.array(img).copy()  # HxWx4
    alpha = 90

    masks_np = (masks.detach().cpu().numpy() > 0.5)
    for i, m in enumerate(masks_np):
        if m.sum() == 0:
            continue
        r, g, b = _random_color(i)
        canvas[m, 0] = (canvas[m, 0].astype(np.int32) * (255 - alpha) + r * alpha) // 255
        canvas[m, 1] = (canvas[m, 1].astype(np.int32) * (255 - alpha) + g * alpha) // 255
        canvas[m, 2] = (canvas[m, 2].astype(np.int32) * (255 - alpha) + b * alpha) // 255

    Image.fromarray(canvas, mode="RGBA").save(str(save_path))


# ------------------------------------------------------------
# 7) main inference
# ------------------------------------------------------------
def run_single_image(
    model: torch.nn.Module,
    device: torch.device,
    img_t: torch.Tensor,
    file_name: str,
    score_thr: float,
):
    H, W = img_t.shape[1], img_t.shape[2]

    with torch.no_grad():
        outputs = model([img_t.to(device)])[0]

    boxes = outputs.get("boxes", torch.zeros((0, 4), device=device))
    labels = outputs.get("labels", torch.zeros((0,), dtype=torch.int64, device=device))
    scores = outputs.get("scores", torch.zeros((0,), device=device))
    masks = outputs.get("masks", torch.zeros((0, 1, H, W), device=device))

    # 1) score filter
    if scores.numel() > 0:
        keep = scores >= score_thr
        boxes, labels, scores, masks = boxes[keep], labels[keep], scores[keep], masks[keep]

    # 2) mask-level suppression (containment + mask IoU NMS)
    if masks.numel() > 0:
        keep_idx = run_instance_suppression(
            masks=masks,
            scores=scores,
            containment_thr=0.9,
            mask_nms_thr=0.5,
            binarize_thr=0.5,
        )
        if keep_idx.numel() > 0:
            boxes, labels, scores, masks = boxes[keep_idx], labels[keep_idx], scores[keep_idx], masks[keep_idx]
        else:
            boxes, labels, scores, masks = boxes[:0], labels[:0], scores[:0], masks[:0]

    # 3) resolve overlaps pixel-wise
    if masks.numel() > 0:
        masks = assign_overlap_pixels_to_best_mask(
            masks=masks,
            scores=scores,
            binarize_thr=0.5,
        )

    masks_rle = encode_masks_to_rle(masks, scores)

    pred_entry = {
        "file_name": file_name,
        "width": int(W),
        "height": int(H),
        "num_detections": int(scores.numel()),
        "boxes": boxes.detach().cpu().tolist(),
        "labels": labels.detach().cpu().tolist(),
        "scores": scores.detach().cpu().tolist(),
        "masks_rle": masks_rle,
    }
    return pred_entry, masks, scores


def parse_args():
    p = argparse.ArgumentParser("single-image inference (Mask R-CNN) + DSM-edge blending")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)

    p.add_argument("--image", type=str, required=True)
    p.add_argument("--ndsm", type=str, required=True)
    p.add_argument("--polygon-json", type=str, required=True)

    p.add_argument("--out-dir", type=str, required=True)

    p.add_argument("--score-thr", type=float, default=None, help="override score threshold")
    p.add_argument("--save-vis", action="store_true", help="save overlay png under out_dir/vis/")
    p.add_argument("--export-masks", action="store_true", help="decode masks_rle and save .npy under out_dir/masks/")

    # Optional knobs (default matches preprocess_dsm_edge.py)
    p.add_argument("--edge-weight", type=float, default=0.3)
    p.add_argument("--filter-type", type=str, default="mean", choices=["mean", "gaussian"])
    p.add_argument("--rgb-weighting", type=float, default=0.7)
    return p.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    ckpt_path = Path(args.checkpoint)

    img_path = Path(args.image)
    ndsm_path = Path(args.ndsm)
    poly_path = Path(args.polygon_json)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(cfg_path)

    # score_thr: CLI > cfg.log.test_score_thr > default 0.5
    score_thr = args.score_thr
    if score_thr is None:
        score_thr = float(cfg.get("log", {}).get("test_score_thr", 0.5))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    model = load_model_and_weights(cfg, ckpt_path, device)

    # --- in-memory blending preprocessing (no saving) ---
    img_pil, img_t = read_blended_tensor(
        img_path=img_path,
        ndsm_path=ndsm_path,
        poly_json_path=poly_path,
        edge_weight=float(args.edge_weight),
        filter_type=str(args.filter_type),
        rgb_weighting=float(args.rgb_weighting),
    )

    pred_entry, masks, scores = run_single_image(
        model=model,
        device=device,
        img_t=img_t,
        file_name=img_path.name,
        score_thr=float(score_thr),
    )

    # 1) predictions.json (always)
    pred_path = out_dir / "predictions.json"
    with pred_path.open("w", encoding="utf-8") as f:
        json.dump([pred_entry], f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved: {pred_path}")

    # 2) optional vis (overlay on ORIGINAL RGB)
    if args.save_vis:
        vis_dir = out_dir / "vis"
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_path = vis_dir / f"{img_path.stem}_overlay.png"
        save_overlay(img_pil, masks, scores, vis_path)
        print(f"[OK] Saved: {vis_path}")

    # 3) optional export masks
    if args.export_masks:
        masks_root = out_dir / "masks"
        masks_root.mkdir(parents=True, exist_ok=True)
        out_mask_dir = export_masks_from_pred_entry(pred_entry, masks_root)
        print(f"[OK] Masks exported under: {out_mask_dir}")


if __name__ == "__main__":
    main()

"""
Example:
python infer_single_image.py \
  --config configs/resnet50_mask_rcnn.yaml \
  --checkpoint checkpoint_best_metric.pth \
  --image GoogleCanada1_256__43.6465737_-79.55323969999999.jpg \
  --ndsm  GoogleCanada1_256__43.6465737_-79.55323969999999_dsm.tiff \
  --polygon-json GoogleCanada1_256__43.6465737_-79.55323969999999.json \
  --out-dir results \
  --save-vis \
  --export-masks
"""