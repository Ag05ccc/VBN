# VNS Architecture

This project is moving toward a small set of clear layers. The goal is to keep navigation logic, data preparation, simulation, metrics, and debug tooling independent enough that each part can be improved without rewriting the others.

## Current Layers

### Core

Path: `vns/core/`

Owns shared concepts that should not depend on heavy libraries:

- geo math
- shared dataclasses
- region definitions
- config/profile loading

### Atlas Data Preparation

Path: `Atlas/`

Owns the human-facing map GUI and tile preparation workflow:

- browse downloaded tiles
- draw/select download regions
- download imagery tiles
- maintain the local tile SQLite database

VNS consumes Atlas outputs through config paths. See `Atlas/docs/DATA_CONTRACT.md`.

The legacy `scripts/tile_viewer.py` command is now only a compatibility launcher
for `Atlas/scripts/tile_viewer.py`.

### Data And Tiles

Path: `vns/tiles/`

Owns VNS-side tile storage and lookup helpers used by the navigation pipeline.
This is now the single source of truth for shared tile coordinate math and the SQLite tile database. Atlas re-exports these helpers from `Atlas/atlas/tiles/` so tile schema or math changes only need one implementation edit.

New GUI/download work should happen in Atlas.

### Feature Extraction And Matching

Paths:

- `vns/features/`
- `vns/matching/`
- `vns/matching/results.py`
- `vns/matching/patch_maps.py`
- `vns/pipeline/matcher_factory.py`
- `vns/pipeline/frame_matcher.py`

Owns model-backed image descriptors, matcher implementations, spatial gating, and per-frame match records.

Matcher implementations should converge on `MatchResult`, which separates matcher output from pipeline recording. `frame_matcher.py` dispatches matcher families through a small handler table and converts `MatchResult` into the public `FrameMatchOutput`.

Patch feature-map building lives in `patch_maps.py`; `patch_matcher.py` now focuses on matching/correlation.

This is the current matcher-oriented implementation. The target localization
architecture is moving toward separate high-frequency tracking, low-frequency
relocalization, and fusion/state estimation layers. See
`docs/LOCALIZATION_ARCHITECTURE.md`.

### Localization

Target path:

- `vns/localization/`

This layer will make the core VBN idea explicit:

- high-frequency tracker: relative frame-to-frame motion
- low-frequency relocalizer: absolute map/reference corrections
- fusion/state estimator: final navigation state

The model and algorithm choices are intentionally not fixed yet. Candidate
backends should be swappable and benchmarked under the same route, frame-rate,
altitude, FOV, and perturbation conditions before production defaults are chosen.

### Simulation

Path: `vns/simulation/`

Owns camera rendering, tile mosaic rendering, route generation, and simulator runners. Route builders live in `vns/simulation/routes.py`; JSBSim and kinematic runner classes live in `vns/simulation/jsbsim_runner.py`. `vns/pipeline/simulation_factory.py` wires these parts together for a run.

### Pipeline

Path: `vns/pipeline/`

Owns orchestration modules:

- matcher factory
- simulation factory
- per-frame matcher dispatch
- full localization loop
- result recording

Scripts should mostly call pipeline functions instead of owning logic directly.

### Runtime

Path: `vns/runtime/`

Owns headless VBN runtime events, camera footprint math, and test-flight
execution APIs. Atlas or any future debug UI can consume these events, but VBN
runtime must not depend on Atlas.

See `docs/RUNTIME.md`.

### CLI

Path: `vns/cli/`

Owns packaged command entry points declared in `pyproject.toml`:

- `vns-atlas-viewer`
- `vns-prepare-dataset`
- `vns-inspect-dataset`
- `vns-run-experiment`
- `vns-run-jsbsim`
- `vns-extract-features`
- `vns-build-index`
- `vns-run-benchmark`
- `vns-view-benchmark`
- `vns-run-test-flight`

Legacy files in `scripts/` remain as compatibility wrappers for older commands and tests.

### Dataset Preparation

Paths:

- `vns/pipeline/dataset_preparation.py`
- `vns/cli/prepare_dataset.py`

Owns the post-Atlas preparation flow:

- run tile feature extraction
- build the FAISS index
- optionally build the crop index

`scripts/prepare_dataset.py`, `scripts/extract_features.py`, and `scripts/build_index.py` are now compatibility wrappers around the packaged CLI/pipeline modules.

See `docs/DATASET_PREPARATION.md`.

### Experiment Profiles

Paths:

- `experiments/`
- `vns/pipeline/experiment_profiles.py`
- `vns/cli/run_experiment.py`

Owns repeatable localization run settings separately from dataset configs.
Dataset profiles answer "what data"; experiment profiles answer "how to run".

See `docs/EXPERIMENTS.md`.

### Evaluation

Path: `vns/evaluation/`

Owns metrics and plots. Benchmark reporting should grow here.

### Benchmarks

Path: `vns/benchmark/`

Owns repeatable validation suites that produce JSON results. The first suite is
the golden controlled benchmark: generated satellite-style tiles, template
matching, exact tile/crop checks, and a short route replay with no camera
realism. This is Tier 3 in `docs/TEST_TIERS.md`.

### Debug

Path: `vns/debug/`

Owns optional developer-facing visualization tools. The core localization loop can run headless without importing OpenCV UI code.

Also owns dataset inspection helpers used by `scripts/inspect_dataset.py`.

See `docs/DEVELOPER_TOOLS.md`.

### Communication

Path: `vns/communication/`

Owns stable message dataclasses for simulator, localizer, and future autopilot adapters:

- `NavigationState`
- `CameraFrameRequest`
- `LocalizerEstimate`
- `AutopilotCommand`

See `docs/COMMUNICATION.md`.

## Main Run Flow

`vns-run-jsbsim` / `scripts/run_jsbsim_loop.py` now does this:

1. Load config/profile.
2. Build tile database and mosaic.
3. Build matcher bundle.
4. Build camera model.
5. Build simulation bundle.
6. Configure spatial gate.
7. Run simulator route.
8. Run localization loop.
9. Summarize metrics.
10. Save raw outputs.
11. Save/show plots.

The target localization run flow will evolve from selecting one matcher backend
per run to combining high-rate relative tracking, low-rate absolute
relocalization, and a fusion estimator.

## Next Architecture Targets

1. Add `vns/localization/` contracts for high-rate, low-rate, and fusion layers.
2. Wrap current matchers as low-rate relocalization candidates.
3. Add the first high-rate tracker candidate.
4. Add benchmark reports for backend combinations and regressions across runs.
5. Implement real PX4/ArduPilot adapters behind the communication boundary after the VBN module itself is validated.
6. Add optional saved-video visualization for localization runs.
7. Continue shrinking legacy benchmark scripts into reusable modules as they become active again.
