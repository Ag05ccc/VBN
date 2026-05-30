# Dataset Preparation

Use Atlas to download map tiles, then use VNS to build navigation artifacts.

## 1. Download Tiles In Atlas

```bash
cd /home/gz/VBN
.venv/bin/python scripts/tile_viewer.py
```

Draw a region and download tiles. Atlas writes:

```text
Atlas/data/tile_db.sqlite
Atlas/data/tiles/{zoom}/{x}/{y}.png
```

## 2. Prepare VNS Artifacts

Run:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local
```

This runs, in order:

1. VNS tile feature extraction
2. FAISS index building

The reusable implementation lives in:

```text
vns/pipeline/dataset_preparation.py
```

The older `scripts/extract_features.py` and `scripts/build_index.py` commands
still work, but they are now thin wrappers around the same pipeline module.

It produces:

```text
data/features_atlas_local.h5
data/faiss_atlas_local.index
data/faiss_atlas_local_metadata.npy
```

## Useful Options

Preview planned work without running heavy model steps:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --dry-run
```

Force CPU FAISS index building:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --no-gpu
```

Recompute features:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --overwrite
```

Also build crop index:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --crop-index
```

## 3. Run Localization

After preparation:

```bash
.venv/bin/python scripts/run_jsbsim_loop.py --config atlas_local
```
