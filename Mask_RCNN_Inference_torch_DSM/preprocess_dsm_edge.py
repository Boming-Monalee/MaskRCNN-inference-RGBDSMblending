#!/usr/bin/env python3
"""
DSM Edge Preprocessing Module

Provides preprocessing functions for model prediction pipeline.
Combines RGB images with nDSM data using edge-enhanced blending.

Usage:
    from preprocess_dsm_edge import preprocess, preprocess_masked

    # Full image blending
    result = preprocess(rgb_array, ndsm_array)

    # Masked blending (blend only within mask regions)
    result = preprocess_masked(rgb_array, ndsm_array, mask_array)

    # Or load from files directly
    result = preprocess_from_files(image_path, ndsm_path)
"""

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import cv2
import tifffile
from PIL import Image

from dsm_blending import blend_edges_with_dsm


# ----------------------------------------------------------------------
# Core preprocessing functions
# ----------------------------------------------------------------------

def preprocess(
    rgb: np.ndarray,
    ndsm: np.ndarray,
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> np.ndarray:
    """
    Preprocess RGB image with nDSM using edge-enhanced blending.

    Args:
        rgb: RGB image array (H, W, 3), uint8
        ndsm: nDSM array (H, W), float32, height in meters
        edge_weight: weight for edge enhancement (default: 0.3)
        filter_type: 'gaussian' or 'mean' for smoothing (default: 'mean')
        rgb_weighting: weight for RGB in final blend (default: 0.7)

    Returns:
        Blended image (H, W, 3), uint8
    """
    # Ensure RGB is uint8
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # Ensure nDSM is float32
    ndsm = ndsm.astype(np.float32)

    # Resize nDSM if dimensions don't match
    if rgb.shape[:2] != ndsm.shape[:2]:
        ndsm = cv2.resize(ndsm, (rgb.shape[1], rgb.shape[0]))

    # Apply edge-enhanced DSM blending
    blended = blend_edges_with_dsm(
        rgb=rgb,
        dsm=ndsm,
        edge_weight=edge_weight,
        filter_type=filter_type,
        rgb_weighting=rgb_weighting,
    )

    return blended


def preprocess_masked(
    rgb: np.ndarray,
    ndsm: np.ndarray,
    mask: np.ndarray,
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> np.ndarray:
    """
    Preprocess with blending only in masked regions, keep original RGB elsewhere.

    Args:
        rgb: RGB image array (H, W, 3), uint8
        ndsm: nDSM array (H, W), float32, height in meters
        mask: Binary mask (H, W), uint8, 255 = blend, 0 = keep original
        edge_weight: weight for edge enhancement (default: 0.3)
        filter_type: 'gaussian' or 'mean' for smoothing (default: 'mean')
        rgb_weighting: weight for RGB in final blend (default: 0.7)

    Returns:
        Blended image (H, W, 3), uint8
    """
    # Get full blended result
    blended_full = preprocess(
        rgb=rgb,
        ndsm=ndsm,
        edge_weight=edge_weight,
        filter_type=filter_type,
        rgb_weighting=rgb_weighting,
    )

    # Combine: blended where mask=255, original where mask=0
    mask_3d = (mask[:, :, None] / 255.0).astype(np.float32)
    mask_3d = np.repeat(mask_3d, 3, axis=2)

    result = (blended_full * mask_3d + rgb * (1.0 - mask_3d)).astype(np.uint8)
    return result


# ----------------------------------------------------------------------
# File I/O helpers
# ----------------------------------------------------------------------

def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load RGB image as numpy array (H, W, 3), uint8."""
    image_path = Path(image_path)

    if image_path.suffix.lower() in [".tif", ".tiff"]:
        img = tifffile.imread(str(image_path))
    else:
        img = np.array(Image.open(image_path))

    # Ensure RGB
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]

    return img.astype(np.uint8)


def load_ndsm(ndsm_path: Union[str, Path]) -> np.ndarray:
    """Load nDSM as float32 numpy array."""
    ndsm = tifffile.imread(str(ndsm_path))
    return ndsm.astype(np.float32)


def create_mask_from_polygons(
    polygons: List[List[float]],
    shape: tuple,
) -> np.ndarray:
    """
    Create binary mask from COCO-format polygon segmentations.

    Args:
        polygons: List of polygons, each is [x1, y1, x2, y2, ...].
        shape: (height, width) of output mask.

    Returns:
        Mask as uint8 array with values 0 or 255.
    """
    mask = np.zeros(shape, dtype=np.uint8)

    for polygon in polygons:
        if len(polygon) < 6:  # Need at least 3 points
            continue
        points = np.array(polygon).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)

    return mask


# ----------------------------------------------------------------------
# High-level file-based preprocessing
# ----------------------------------------------------------------------

def preprocess_from_files(
    image_path: Union[str, Path],
    ndsm_path: Union[str, Path],
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> np.ndarray:
    """
    Load image and nDSM from files and apply preprocessing.

    Args:
        image_path: Path to RGB image
        ndsm_path: Path to nDSM file (.tif)
        edge_weight: weight for edge enhancement (default: 0.3)
        filter_type: 'gaussian' or 'mean' for smoothing (default: 'mean')
        rgb_weighting: weight for RGB in final blend (default: 0.7)

    Returns:
        Blended image (H, W, 3), uint8
    """
    rgb = load_image(image_path)
    ndsm = load_ndsm(ndsm_path)

    return preprocess(
        rgb=rgb,
        ndsm=ndsm,
        edge_weight=edge_weight,
        filter_type=filter_type,
        rgb_weighting=rgb_weighting,
    )


def preprocess_masked_from_files(
    image_path: Union[str, Path],
    ndsm_path: Union[str, Path],
    mask: Optional[np.ndarray] = None,
    polygons: Optional[List[List[float]]] = None,
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> np.ndarray:
    """
    Load image and nDSM from files, apply masked preprocessing.

    Args:
        image_path: Path to RGB image
        ndsm_path: Path to nDSM file (.tif)
        mask: Pre-computed binary mask (H, W), uint8
        polygons: COCO-format polygons to create mask (if mask not provided)
        edge_weight: weight for edge enhancement (default: 0.3)
        filter_type: 'gaussian' or 'mean' for smoothing (default: 'mean')
        rgb_weighting: weight for RGB in final blend (default: 0.7)

    Returns:
        Blended image (H, W, 3), uint8
    """
    rgb = load_image(image_path)
    ndsm = load_ndsm(ndsm_path)

    # Create mask from polygons if not provided
    if mask is None and polygons is not None:
        mask = create_mask_from_polygons(polygons, rgb.shape[:2])
    elif mask is None:
        raise ValueError("Either mask or polygons must be provided")

    return preprocess_masked(
        rgb=rgb,
        ndsm=ndsm,
        mask=mask,
        edge_weight=edge_weight,
        filter_type=filter_type,
        rgb_weighting=rgb_weighting,
    )


def save_image(image: np.ndarray, output_path: Union[str, Path], quality: int = 95) -> None:
    """Save image to file (creates parent folders if needed)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(str(output_path), quality=quality)


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Example: preprocess a single image
    import sys

    if len(sys.argv) < 3:
        print("Usage: python preprocess_dsm_edge.py <image_path> <ndsm_path> [output_path]")
        print("\nExample:")
        print("  python preprocess_dsm_edge.py image.jpg image_ndsm.tif output.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    ndsm_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "preprocessed_output.jpg"

    print(f"Loading image: {image_path}")
    print(f"Loading nDSM: {ndsm_path}")

    result = preprocess_from_files(image_path, ndsm_path)

    print(f"Saving result: {output_path}")
    save_image(result, output_path)

    print("Done!")

