# Single-Image Inference (Mask R-CNN + nDSM Edge Blending) — Minimal, Single GPU

This README describes how to run a **single-image inference** pipeline on **one GPU** (CPU fallback supported) using your Mask R-CNN project code, with an **in-memory preprocessing step** that blends **RGB + nDSM** *only inside a polygon mask*.

The pipeline includes:

1. Load config  
2. Build model + load checkpoint (weights) via a **dedicated function**  
3. Load **one RGB image + one nDSM (.tif) + one polygon json**  
4. Convert `polygon.json["segmentation"]` → binary mask  
5. Run **masked blending** (in memory only; blended image is **not saved**)  
6. Forward inference on the blended image  
7. Post-processing (instance suppression + overlap resolution)  
8. Save results (`predictions.json`)  
9. **Optionally** export masks (**binary .npy arrays**)  
10. **Optionally** save a visualization overlay image (overlay is drawn on the **original RGB**)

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
- `--polygon-json` : a JSON file containing a COCO-style polygon under key **`segmentation`**

### `polygon.json` expected format (minimal)

```json
{
  "segmentation": [
    [x1, y1, x2, y2, x3, y3, ...],
    [x1, y1, x2, y2, x3, y3, ...]
  ]
}
```

---

## Inference

- `infer_single_image.py`  
  Single-GPU inference script. Produces **`predictions.json`** and optional outputs.

How to run:

```bash
python infer_single_image.py \
  --config configs/resnet50_mask_rcnn.yaml \
  --checkpoint checkpoints/checkpoint_best_metric.pth \
  --image GoogleCanada1_256__43.6465737_-79.55323969999999.jpg \
  --ndsm  GoogleCanada1_256__43.6465737_-79.55323969999999_ndsm.tif \
  --polygon-json GoogleCanada1_256__43.6465737_-79.55323969999999.json \
  --out-dir results \
  --save-vis \
  --export-masks
```

### Optional preprocessing knobs

Defaults match your preprocessing code:

- `--edge-weight` (default `0.3`)
- `--filter-type`  (`mean` or `gaussian`, default `mean`)
- `--rgb-weighting` (default `0.7`)

Example:

```bash
python infer_single_image.py \
  --config configs/resnet50_mask_rcnn.yaml \
  --checkpoint checkpoints/checkpoint_best_metric.pth \
  --image xxx.jpg \
  --ndsm xxx_ndsm.tif \
  --polygon-json xxx.json \
  --out-dir results \
  --edge-weight 0.35 \
  --filter-type mean \
  --rgb-weighting 0.7 \
  --save-vis
```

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
- The overlay visualization is drawn on the **original RGB image** (easier to interpret).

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
