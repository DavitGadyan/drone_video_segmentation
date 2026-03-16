# RoofScan Lite

`RoofScan Lite` is a compact sample project for parcel-aware roof analysis from airborne LiDAR. It is intentionally framed as a storm-response and roof-serviceability workflow rather than a direct clone of a hail-insurance platform brief, but it uses the same family of tools and design patterns:

- `Python` for training and inference
- `Open3D` and `laspy` for point-cloud handling
- `GeoPandas` and `Shapely` for parcel joins and geometry export
- `YOLO11` segmentation from `Ultralytics` for roof-tile mask training on rasterized point-cloud products

The repository is small on purpose. It gives a CTO or reviewer something concrete to inspect:

- a synthetic airborne LiDAR demo
- roof-plane segmentation logic
- parcel assignment
- plane scoring with confidence
- a retrainable `YOLO11` entrypoint for roof/obstruction segmentation

## Project Idea

Instead of scoring hail severity exactly as an insurance workflow would, this sample focuses on:

- isolating roof planes from airborne point clouds
- attaching those planes to parcel footprints
- estimating a simple roof condition band
- flagging likely obstructions and messy roof sections using `YOLO11` on derived image tiles

That makes the repo feel adjacent to a production roof-inspection platform without mirroring a job post line-for-line.

## Layout

```text
.
├── configs/demo.yaml
├── data/
│   ├── processed/
│   └── raw/
├── notebooks/
├── pyproject.toml
└── src/roofscan_lite/
    ├── cli.py
    ├── config.py
    ├── pipeline.py
    ├── scoring.py
    ├── synthetic.py
    └── train_yolo.py
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
roofscan-lite demo --config configs/demo.yaml
```

The demo command writes:

- `data/processed/demo_roof_planes.geojson`
- `data/processed/demo_property_scores.json`

## How The Sample Works

### 1. Synthetic scene generation

The demo creates a small suburban block with:

- multiple parcels
- several roof styles
- partial tree-style occlusion
- noisy heights and intensity values

This keeps the sample runnable without shipping real `.LAS` data.

### 2. Roof plane segmentation

The pipeline clusters elevated points in XY space, fits simple planes, then derives a convex-hull polygon for each plane. This is deliberately lightweight, but mirrors the kind of preprocessing you would later swap with a more robust `PDAL` or learned segmentation stage.

### 3. Parcel join

Each roof plane is matched to the parcel polygon with the strongest overlap.

### 4. Condition scoring

Each plane gets:

- `condition_band`
- `serviceability_years`
- `surface_type`
- `confidence`

The sample score is heuristic so the code stays readable, but the interfaces are ready to swap with a trained model.

### 5. YOLO11 branch

The repo includes a separate training entrypoint for `YOLO11` segmentation on rasterized roof tiles. In a real project this is useful for:

- roof outline proposals from DSM/height rasters
- obstruction masks for HVAC/skylights/tree spill
- rapid weak-label bootstrapping before full point-cloud model tuning

## Example Commands

Run the synthetic pipeline:

```bash
roofscan-lite demo --config configs/demo.yaml
```

Train a YOLO11 segmentation model on prepared tiles:

```bash
roofscan-lite train-yolo --data configs/yolo_roofs.yaml --model yolo11n-seg.pt --epochs 50
```

## Suggested Next Step For A Real Engagement

If you wanted to turn this into a stronger contract sample, the next iteration would be:

1. replace the synthetic source with real `LAS/LAZ` ingestion
2. rasterize canopy/roof tiles from point clouds
3. train `YOLO11` on roof and obstruction masks
4. use a stronger point model such as `PointNet++` or `RandLA-Net` for per-point roof labeling
5. validate against inspection or storm-response records