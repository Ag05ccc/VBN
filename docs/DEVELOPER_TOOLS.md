# Developer Tools

These commands help inspect and smoke-test the project without running a full localization experiment.

## Inspect Dataset Artifacts

```bash
.venv/bin/python scripts/inspect_dataset.py --config atlas_local
```

JSON output:

```bash
.venv/bin/python scripts/inspect_dataset.py --config atlas_local --json
```

The report checks:

- tile database exists
- tile count by zoom
- feature store exists
- feature count and embedding dimension
- FAISS index exists
- FAISS metadata count
- whether the dataset is ready for localization

## Prepare Dataset Dry Run

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --dry-run
```

## Experiment Dry Run

```bash
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss --dry-run
```

## List Profiles

```bash
.venv/bin/python scripts/run_experiment.py --list
```
