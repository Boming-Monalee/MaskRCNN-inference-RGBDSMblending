# Single-Image Inference (Mask R-CNN + nDSM Edge Blending + WKT Polygon) — Minimal, Single GPU

This README describes how to run a **single-image inference** pipeline on **one GPU** (CPU fallback supported) using your Mask R-CNN project code, with an **in-memory preprocessing step** that blends **RGB + nDSM** *only inside a polygon mask*.

In this version, the polygon is provided as a **`.wkt` file** (instead of JSON).  
If the WKT coordinate space size does not match the model input size (default **1024×1024**), the WKT is **scaled** before converting to a mask.

---

## Pipeline Overview

1. Load config  
2. Build model + load checkpoint (weights) via a dedicated function  
3. Load **one RGB image + one nDSM (.tif) + one polygon WKT**  
4. Read WKT → polygons → (optional) scale to model size  
5. Convert polygons → binary mask  
6. Run **masked blending** (in memory only; blended image is **not saved**)  
7. Forward inference on the blended image  
8. Post-processing (instance suppression + overlap resolution)  
9. Save results (`predictions.json`)  
10. Optionally export masks (`.npy`)  
11. Optionally save a visualization overlay image (overlay is drawn on the **RGB image used for inference**, i.e., resized to model size if resizing happens)

---

## Dependencies

Python packages:

- `torch`
- `torchvision`
- `pyyaml`
- `pycocotools`
- `Pillow`
- `numpy`
- `opencv-python`
- `tifffile`
- `scikit-image`

Install:

```bash
pip install -r requirements/requirements.txt
```

---

## Inputs

You must provide **three inputs**:

- `--image` : RGB image (`.jpg/.png/.tif/...`)
- `--ndsm` : nDSM raster (`.tif`) aligned to the image (will be resized if shape differs)
- `--polygon-wkt` : polygon(s) in WKT format (`.wkt`)

### WKT format

The `.wkt` file can contain one WKT geometry, or multiple WKT geometries (one per line).  
Supported common cases include:

- `POLYGON((x y, x y, ...))`
- `MULTIPOLYGON(((x y, x y, ...)), ((x y, x y, ...)))`

Z values (e.g., `x y z`) are ignored (only `x y` are used).

---

## Size Handling (WKT scaling)

Two size concepts matter:

1) **WKT image size**: the width/height that the WKT coordinates were created against  
2) **Model input size**: the width/height your model expects (default **1024×1024**)

If these do not match, the pipeline will:

- scale WKT coordinates from `(wkt_img_width, wkt_img_height)` → `(model_img_width, model_img_height)`
- resize RGB and nDSM to `(model_img_width, model_img_height)` before preprocessing & inference

### Parameters

- `--wkt-img-width`, `--wkt-img-height`  
  (optional) the image size used when generating WKT coordinates  
  If not provided, the code assumes WKT already matches the model input size.

- `--model-img-width`, `--model-img-height`  
  (optional) model input size, defaults to **1024×1024**

---

## Inference

- `infer_single_image.py`  
  Single-GPU inference script. Produces `predictions.json` and optional outputs.

### Example (WKT generated from a 256×256 coordinate space, model expects 1024×1024)

```bash
python infer_single_image.py \
  --config configs/resnet50_mask_rcnn.yaml \
  --checkpoint checkpoints/checkpoint_best_metric.pth \
  --image GoogleCanada1_256__43.6465737_-79.55323969999999.jpg \
  --ndsm  GoogleCanada1_256__43.6465737_-79.55323969999999_ndsm.tif \
  --polygon-wkt roof_planes_pixels.wkt \
  --wkt-img-width 256 --wkt-img-height 256 \
  --model-img-width 1024 --model-img-height 1024 \
  --out-dir results \
  --save-vis \
  --export-masks
```

### Example (WKT already matches 1024×1024)

```bash
python infer_single_image.py \
  --config configs/resnet50_mask_rcnn.yaml \
  --checkpoint checkpoints/checkpoint_best_metric.pth \
  --image xxx.jpg \
  --ndsm  xxx_ndsm.tif \
  --polygon-wkt xxx.wkt \
  --out-dir results \
  --save-vis
```

### Optional preprocessing knobs

Defaults match your preprocessing code:

- `--edge-weight` (default `0.3`)
- `--filter-type`  (`mean` or `gaussian`, default `mean`)
- `--rgb-weighting` (default `0.7`)

---

## Output Structure

```text
OUT/
├── predictions.json
├── vis/                     # created only if --save-vis
│   └── <image_stem>_overlay.png
└── masks/                   # created only if --export-masks
    └── <image_stem>/
        ├── 1.npy
        ├── 2.npy
        └── ...
```

Notes:
- The **blended image is never written to disk** (used only as model input).
- If resizing to model size occurs, the overlay is drawn on the **resized RGB** (the same spatial size as masks).

---

## `predictions.json` format (single image)

`predictions.json` is a **list** (even for one image) containing one dict:

- `file_name`: original filename
- `width`, `height`
- `num_detections`
- `boxes`: `[N, 4]` in `xyxy`
- `labels`: `[N]`
- `scores`: `[N]`
- `masks_rle`: list of `{ "score": float, "rle": { "size": [H,W], "counts": "..." } }`

Masks are stored as **COCO RLE** to keep JSON compact and easy to decode later.
