import numpy as np
import cv2
import warnings
import time
from skimage import filters
from skimage.morphology import disk


def get_pitch_degrees(gradient_y, gradient_x):
    """Calculate pitch angle in degrees from gradient components."""
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    pitch_degrees = np.arctan(gradient_magnitude) * (180 / np.pi)
    return pitch_degrees


def compute_ndsm_from_dsm(
    dsm: np.ndarray,
    nodata: float | None = None,
    ground_pct: float = 2.0,
) -> np.ndarray:
    """
    Compute nDSM from DSM by subtracting a ground height estimate.

    Not used when input is already nDSM (use_ndsm=False),
    but kept here for completeness.
    """
    dsm = dsm.copy().astype(np.float32)

    if nodata is not None:
        mask = dsm == nodata
        dsm[mask] = np.nan
    else:
        mask = np.isnan(dsm)

    valid = dsm[~mask]
    if valid.size == 0:
        raise ValueError("DSM has no valid pixels to estimate ground height.")

    ground = np.nanpercentile(valid, ground_pct)

    ndsm = dsm - ground
    ndsm[ndsm < 0] = 0.0
    ndsm[mask] = 0.0

    return ndsm


def dsm_to_colored_planes(
    dsm_array: np.ndarray,
    filter_type: str,
    spatial_resolution: float = 0.1,
    use_ndsm: bool = False,
    nodata: float | None = None,
    ground_pct: float = 2.0,
):
    """
    Convert DSM / nDSM to colored planes (aspect_x, aspect_y, pitch).

    Args:
        dsm_array: 2D array of heights (float), can be DSM or nDSM (in meters)
        filter_type: 'gaussian' or 'mean'
        spatial_resolution: pixel spacing in meters (default: 0.1)
        use_ndsm:
            - False: assumes dsm_array is already nDSM
            - True: computes nDSM from DSM internally
        nodata: nodata value (only used when use_ndsm=True)
        ground_pct: percentile for ground estimation (default: 2.0)

    Returns:
        three_channel_array: (H, W, 3) uint8 array [aspect_x, aspect_y, pitch]
        pitch_degrees: (H, W) array of pitch angles in degrees
    """
    dsm_array = dsm_array.copy().astype(np.float32)

    # Optional: compute nDSM from DSM
    if use_ndsm:
        dsm_array = compute_ndsm_from_dsm(
            dsm_array, nodata=nodata, ground_pct=ground_pct
        )

    # Scale height by spatial resolution to match horizontal distance units
    dsm_array *= 1.0 / spatial_resolution

    # Compute x/y gradients
    gradient_y, gradient_x = np.gradient(dsm_array)

    # Compute pitch and clip to [0, 45] degrees
    pitch_degrees = get_pitch_degrees(gradient_y, gradient_x)
    pitch_degrees = np.clip(pitch_degrees, 0.0, 45.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # pitch: 0° (flat) -> 255, 45° -> 0 (flat roofs appear brighter)
        pitch_8b = ((45.0 - pitch_degrees) / 45.0) * 255.0
        pitch_8b = np.clip(pitch_8b, 0.0, 255.0).astype(np.uint8)

        # aspect_rad in [-pi, pi], encode cos/sin to [-1,1] then map to [0,255]
        aspect_rad = np.arctan2(-gradient_y, gradient_x)
        aspect_cos = np.cos(aspect_rad)
        aspect_x_8b = (((aspect_cos + 1.0) / 2.0) * 255.0).astype(np.uint8)

        aspect_sin = np.sin(aspect_rad)
        aspect_y_8b = (((aspect_sin + 1.0) / 2.0) * 255.0).astype(np.uint8)

    start_time = time.time()

    if filter_type == "mean":  # segmentation-friendly smoothing
        smoothing_disk_size = 10
        selem = disk(smoothing_disk_size)
        aspect_x_8b = filters.rank.mean(aspect_x_8b, selem)
        aspect_y_8b = filters.rank.mean(aspect_y_8b, selem)
        pitch_8b = filters.rank.mean(pitch_8b, selem)

    elif filter_type == "gaussian":  # detection-friendly smoothing
        sigma = 1.5
        aspect_x_8b = (filters.gaussian(aspect_x_8b.astype(float), sigma=sigma) * 255.0).astype(
            np.uint8
        )
        aspect_y_8b = (filters.gaussian(aspect_y_8b.astype(float), sigma=sigma) * 255.0).astype(
            np.uint8
        )
        pitch_8b = (filters.gaussian(pitch_8b.astype(float), sigma=sigma) * 255.0).astype(
            np.uint8
        )

    elapsed_time = time.time() - start_time
    print(f"Time {filter_type} smoothing dsm: {round(elapsed_time, 2)} seconds")

    three_channel_array = np.stack([aspect_x_8b, aspect_y_8b, pitch_8b], axis=2)

    return three_channel_array, pitch_degrees


def blend_edges_with_dsm(
    rgb: np.ndarray,
    dsm: np.ndarray,
    edge_weight: float = 0.3,
    filter_type: str = "mean",
    rgb_weighting: float = 0.7,
) -> np.ndarray:
    """
    Edge-Enhanced with DSM Blending: Combine RGB edges with colored planes.

    Args:
        rgb: RGB image array (H, W, 3)
        dsm: nDSM array in meters (height above ground)
        edge_weight: weight for edge enhancement (default: 0.3)
        filter_type: 'gaussian' or 'mean' for smoothing
        rgb_weighting: weight for RGB in final blend (default: 0.7)

    Returns:
        blended: (H, W, 3) uint8 blended image

    Steps:
        1. Compute RGB edges via Canny.
        2. Convert nDSM to colored planes (aspect_x, aspect_y, pitch).
        3. Use edges to enhance the colored planes.
        4. Blend enhanced planes with original RGB.
    """
    # Ensure RGB is uint8
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # Ensure same spatial size
    if rgb.shape[:2] != dsm.shape[:2]:
        dsm_resized = cv2.resize(dsm.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    else:
        dsm_resized = dsm.astype(np.float32)

    # 1) RGB -> edges
    rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rgb_edges = cv2.Canny(rgb_gray, 50, 150)
    rgb_edges_normalized = rgb_edges.astype(np.float32) / 255.0

    # 2) nDSM -> colored planes (aspect_x, aspect_y, pitch)
    spatial_resolution = 0.1  # default 0.1 m/pixel
    colored_planes, _ = dsm_to_colored_planes(
        dsm_resized,
        filter_type=filter_type,
        spatial_resolution=spatial_resolution,
        use_ndsm=False,  # input is already nDSM in meters
    )

    colored_planes_float = colored_planes.astype(np.float32)

    # 3) Enhance colored planes with edges
    rgb_edges_3d = np.stack(
        [rgb_edges_normalized, rgb_edges_normalized, rgb_edges_normalized],
        axis=2,
    )
    edges_enhanced_planes = colored_planes_float + rgb_edges_3d * 255.0 * edge_weight
    edges_enhanced_planes = np.clip(edges_enhanced_planes, 0.0, 255.0)

    # 4) Blend with original RGB
    rgb_float = rgb.astype(np.float32)

    colored_planes_scaled = (edges_enhanced_planes * (1.0 - rgb_weighting)).astype(np.uint8)
    rgb_scaled = (rgb_float * rgb_weighting).astype(np.uint8)

    blended = colored_planes_scaled + rgb_scaled
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return blended
