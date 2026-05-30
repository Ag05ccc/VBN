# VNS / Atlas

Visual Navigation System prototype for GPS-denied UAV localization.

The project is now split into two clear parts:

```text
Atlas  -> map GUI, tile download, tile database preparation
VNS    -> feature extraction, indexing, matching, simulation, evaluation
```

## Setup

Requires Python 3.10+. Clone the repository, create a virtual environment, and
install the package (this registers the `vns-*` console commands used below):

```bash
git clone <repo-url> vns
cd vns
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .            # core deps + vns-* commands
pip install -e ".[dev]"     # optional: pytest for the test suite
pip install -e ".[all]"     # optional: JSBSim + LightGlue extras
```

> **Note on data:** No imagery, features, or indices are tracked in git — they
> are tens of GB and fully reproducible. After setup, download tiles in Atlas
> and build the dataset (see [Main Workflow](#main-workflow)) before running
> queries or experiments.

## Quick Start

Activate the environment:

```bash
source .venv/bin/activate
```

Inspect the current Atlas-backed dataset:

```bash
vns-inspect-dataset --config atlas_local
```

Query a prepared low-frequency descriptor index with one tile/camera frame:

```bash
vns-query-low-rate --config atlas_local_dinov3_vlad --image data/tiles/15/19551/12558.png --top-k 5 --no-gpu
```

Prepare VNS artifacts after downloading tiles in Atlas:

```bash
vns-prepare-dataset --config atlas_local
```

Run a repeatable localization experiment:

```bash
vns-run-experiment --dataset atlas_local --experiment quick_faiss
```

Run a no-model Atlas-backed template smoke test:

```bash
vns-run-experiment --dataset atlas_local --experiment template_smoke
```

Run the first controlled benchmark:

```bash
vns-run-benchmark --suite golden
```

Run the VBN runtime headlessly without Atlas:

```bash
vns-run-test-flight --config atlas_local --matcher template
```

Open Atlas as a realtime VBN debug cockpit:

```bash
vns-atlas-viewer --port 8765
```

In Atlas, draw a polyline route and start a test flight. Atlas will show the
camera frame, camera footprint, truth position, VBN estimate, candidates, and
basic live metrics. The same VBN runner still works headlessly with
`vns-run-test-flight`.

The Atlas panels are collapsible. `Until Done` runs the simulation until the
route completes, and `LightGlue Viz` adds optional LightGlue match/keypoint
debugging when the LightGlue matcher is selected.

Atlas also creates an automatic `Default Line` route over the downloaded tile
area. Custom routes can be saved by name, loaded later, and run by name through
the Atlas API.

View the benchmark as a small HTML report:

```bash
vns-view-benchmark data/benchmarks/golden/result.json
```

Preview commands without heavy work:

```bash
vns-prepare-dataset --config atlas_local --dry-run
vns-run-experiment --dataset atlas_local --experiment quick_faiss --dry-run
```

Legacy script commands still work, for example:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss
```

## Main Workflow

1. Open Atlas and download map tiles.

```bash
vns-atlas-viewer
```

2. Build VNS features and FAISS index.

```bash
vns-prepare-dataset --config atlas_local
```

3. Check readiness.

```bash
vns-inspect-dataset --config atlas_local
```

4. Run an experiment.

```bash
vns-run-experiment --dataset atlas_local --experiment quick_faiss
```

5. Run a visual debug flight in Atlas, or run the same runtime headlessly.

```bash
vns-atlas-viewer --port 8765
vns-run-test-flight --config atlas_local --matcher template
```

## Profiles

Dataset configs live in `configs/`:

```text
configs/atlas_local.yaml
configs/atlas_local_dinov3_vlad.yaml
configs/eskisehir_z15.yaml
configs/eskisehir_z15_dinov3_vlad.yaml
configs/cappadocia.yaml
configs/san_francisco.yaml
```

Experiment profiles live in `experiments/`:

```text
experiments/quick_faiss.yaml
experiments/no_gate_baseline.yaml
experiments/patch_matcher.yaml
experiments/lightglue_test.yaml
experiments/template_smoke.yaml
```

List available profiles:

```bash
vns-run-experiment --list
```

Root `config.yaml` and `config_sf.yaml` are legacy compatibility files. Prefer
profiles under `configs/` for new work. See `docs/CONFIGS.md`.

## Architecture Docs

- `docs/ARCHITECTURE.md`
- `docs/LOCALIZATION_ARCHITECTURE.md`
- `docs/DATASET_PREPARATION.md`
- `docs/EXPERIMENTS.md`
- `docs/DEVELOPER_TOOLS.md`
- `docs/COMMUNICATION.md`
- `docs/CONFIGS.md`
- `docs/TEST_TIERS.md`
- `docs/BENCHMARKS.md`
- `docs/RUNTIME.md`
- `Atlas/docs/DATA_CONTRACT.md`

## Tests

Run the full suite:

```bash
.venv/bin/python -m pytest -q
```

Current expected result is all tests passing, with possible DINOv2 `xFormers is not available` warnings.
