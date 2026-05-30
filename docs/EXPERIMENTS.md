# Experiment Profiles

Dataset configs describe the map/data artifacts.

Experiment profiles describe how to run localization.

This keeps these two questions separate:

```text
Dataset:    What map data and indexes should VNS use?
Experiment: How should VNS run the simulator and matcher?
```

## List Profiles

```bash
.venv/bin/python scripts/run_experiment.py --list
```

## Run A Profile

```bash
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss
```

For a quick run that does not require DINO features or a FAISS index:

```bash
vns-run-experiment --dataset atlas_local --experiment template_smoke
```

Preview the command:

```bash
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss --dry-run
```

Append one-off overrides after `--`:

```bash
.venv/bin/python scripts/run_experiment.py \
  --dataset atlas_local \
  --experiment quick_faiss \
  -- --duration 30 --route diagonal
```

## Current Profiles

```text
experiments/quick_faiss.yaml
experiments/no_gate_baseline.yaml
experiments/patch_matcher.yaml
experiments/lightglue_test.yaml
```

## Profile Format

```yaml
name: quick_faiss
description: "Short headless FAISS baseline."

parameters:
  duration: 120
  alt_ft: 500
  fov: 60
  route: rectangle
  no_attitude_warp: true
  no_final_window: true
```

Parameter names use Python-style snake case. They are converted to CLI flags:

```text
alt_ft -> --alt-ft
no_attitude_warp -> --no-attitude-warp
```

Boolean `true` values become flags. Boolean `false` and `null` are omitted.
