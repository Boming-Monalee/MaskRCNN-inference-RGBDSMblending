# models/mask_rcnn.py
from typing import Optional

import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_v2
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def build_mask_rcnn_model(
    num_classes: int = 2,
    backbone: str = "resnet50",
    use_coco_pretrained: bool = True,
    pretrained_weights: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
) -> torch.nn.Module:
    """
    Build a Mask R-CNN model for instance segmentation.

    Args:
        num_classes: number of classes including background (e.g., 2 for bg + roof plane)
        backbone: 'resnet50' or 'resnet50v2'
        use_coco_pretrained: whether to start from COCO-pretrained backbone
        pretrained_weights: optional path to custom .pth weights to load
        device: target device

    Returns:
        model: torch.nn.Module
    """
    weights = "DEFAULT" if use_coco_pretrained else None

    if backbone == "resnet50":
        model = maskrcnn_resnet50_fpn(weights=weights)
    elif backbone in ("resnet50v2", "resnet50_fpn_v2"):
        model = maskrcnn_resnet50_fpn_v2(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone for Mask R-CNN: {backbone}")

    # Replace box predictor head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Replace mask predictor head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes,
    )

    # Optional: load your own pretrained weights (after replacing heads)
    if pretrained_weights is not None:
        state = torch.load(pretrained_weights, map_location=device)
        # allow non-strict load in case num_classes differ, etc.
        model.load_state_dict(state, strict=False)

    model.to(device)
    return model