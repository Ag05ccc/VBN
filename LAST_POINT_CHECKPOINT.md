# VNS Last Point / Checkpoint

This file records where we left the VNS modularization work so the project can be resumed easily after closing VS Code.

## Current Goal

Make the VNS codebase simpler, more modular, and easier to develop. The architecture is being separated into small layers:

- core shared math, types, regions, and config
- Atlas map GUI and tile/data preparation boundary
- feature extraction
- matcher construction
- simulation construction
- per-frame matching
- full localization loop orchestration
- debug/live visualization
- metrics, plotting, recording, tests, and benchmarks
- one-command dataset artifact preparation
- experiment profiles and repeatable run wrapper
- future autopilot communication
- developer inspection tools and CLI smoke tests
- packaged CLI entry points and root README workflow
- shared matcher result contract
- shared tile math/database implementation
- smaller simulation and patch-matching modules
- controlled benchmark suite and test-tier documentation
- headless VBN runtime boundary independent of Atlas

## What Is Completed

### Root Workflow And Packaged CLI

Added:

- `README.md`
- `vns/cli/`

Updated:

- `pyproject.toml`
- legacy launchers under `scripts/`

The preferred commands are now:

```bash
vns-atlas-viewer
vns-prepare-dataset --config atlas_local
vns-inspect-dataset --config atlas_local
vns-run-experiment --dataset atlas_local --experiment quick_faiss
vns-run-benchmark --suite golden
vns-run-test-flight --config atlas_local --matcher template
```

Legacy script commands still work, but new development should prefer the packaged `vns-*` entry points.

### Atlas Map GUI Boundary

Atlas is now treated as the map GUI and tile preparation app inside this VBN workspace.

Atlas owns:

- browsing downloaded map tiles
- drawing/selecting regions
- downloading tiles
- maintaining the local tile SQLite database

VNS owns:

- feature extraction
- index building
- matching/localization
- simulation
- evaluation

Added:

- `Atlas/tests/conftest.py`
- `Atlas/tests/test_tiles.py`
- `Atlas/docs/DATA_CONTRACT.md`
- `configs/atlas_local.yaml`
- `tests/test_atlas_launcher.py`

Updated:

- `Atlas/README.md`
- `Atlas/pyproject.toml`
- `Atlas/atlas/tiles/utils.py`
- `Atlas/atlas/tiles/database.py`
- `scripts/tile_viewer.py`
- `docs/ARCHITECTURE.md`

Atlas now has tests for tile math, SQLite tile metadata, and cached downloader behavior.

Atlas tile math and database imports now re-export the shared implementations from `vns.tiles`, so tile schema/math changes are made in one place.

The old VNS tile viewer implementation was replaced with a compatibility launcher:

```bash
.venv/bin/python scripts/tile_viewer.py --port 8080 --no-browser
```

This forwards to:

```text
Atlas/scripts/tile_viewer.py
```

The VNS `atlas_local` config profile points at:

```text
Atlas/data/tile_db.sqlite
Atlas/data/tiles
```

Latest Atlas verification:

```text
9 passed in 0.20s
```

Latest focused VNS regression after the Atlas boundary update:

```text
30 passed in 0.28s
```

### Core Foundation

Added:

- `vns/core/geo.py`
- `vns/core/types.py`
- `vns/core/config.py`
- `vns/core/regions.py`
- `vns/evaluation/metrics.py`

Shared geo/config/metric helpers are now used by:

- `vns/matching/spatial_gate.py`
- `vns/simulation/jsbsim_runner.py`
- `scripts/run_jsbsim_loop.py`

The duplicate `haversine_m` implementations in legacy scripts were replaced with imports from `vns.core.geo`. The only remaining `def haversine_m` is in `vns/core/geo.py`.

### Pipeline Factories

Added:

- `vns/pipeline/matcher_factory.py`
- `vns/pipeline/simulation_factory.py`

These own matcher setup, route setup, simulator setup, cache path choices, and runner construction.

### Simulation Routes

Added:

- `vns/simulation/routes.py`
- `tests/test_simulation_routes.py`

Route builders moved out of `vns/simulation/jsbsim_runner.py`. The JSBSim and kinematic runner file now focuses on runner state and flight simulation, while route shapes live in a separate pure module.

### Per-Frame Matching

Added:

- `vns/pipeline/frame_matcher.py`
- `vns/matching/results.py`
- `vns/matching/patch_maps.py`
- `tests/test_match_results.py`
- `tests/test_patch_maps.py`

This owns the logic for rendering one frame, selecting the matcher path, applying spatial checks, computing error, and returning a record.

The matcher pipeline now uses:

- `MatchResult`
- `FrameMatcherProtocol`

`frame_matcher.py` dispatches template, patch, LightGlue, and FAISS matching through a small handler table. Matcher-specific raw output is converted into `MatchResult`, and only then into `FrameMatchOutput`.

Patch feature-map building moved out of `patch_matcher.py` into `patch_maps.py`, leaving `patch_matcher.py` focused on search/correlation.

### Full Localization Loop

Added:

- `vns/pipeline/localization_loop.py`

This owns the trajectory loop:

- iterates over simulator states
- calls `match_frame(...)`
- tracks skipped/held/valid records
- updates optional live viewer
- returns `LocalizationLoopResult`

### Debug Visualization

Added:

- `vns/debug/live_viewer.py`

This owns:

- live OpenCV window setup
- camera/match/map panels
- route overlays
- gate radius drawing
- error history graph
- crash window
- final live summary window

### Recording And Plotting

Added:

- `vns/pipeline/recorder.py`
- `vns/evaluation/plots.py`

The script now calls:

```python
save_run_outputs(...)
plot_jsbsim_results(...)
```

instead of saving and plotting inline.

### Dataset Artifact Preparation

Added:

- `vns/pipeline/dataset_preparation.py`
- `scripts/prepare_dataset.py`
- `tests/test_dataset_preparation.py`
- `tests/test_prepare_dataset.py`
- `docs/DATASET_PREPARATION.md`

This gives one command after Atlas downloads tiles:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local
```

The command now calls reusable pipeline functions:

1. `extract_tile_features(...)`
2. `build_faiss_index(...)`

The older scripts are now thin wrappers around the same module:

- `scripts/extract_features.py`
- `scripts/build_index.py`

Optional:

```bash
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --crop-index
.venv/bin/python scripts/prepare_dataset.py --config atlas_local --dry-run
```

Dry-run verification showed:

```text
Would extract tile features using configs/atlas_local.yaml
Would build FAISS index using configs/atlas_local.yaml
```

Latest full verification after adding dataset preparation:

```text
Historical note: 107 passed, 3 warnings in 60.51s.
```

Warnings were DINOv2 `xFormers is not available` warnings.

### Experiment Profiles

Added:

- `vns/pipeline/experiment_profiles.py`
- `scripts/run_experiment.py`
- `docs/EXPERIMENTS.md`
- `tests/test_experiment_profiles.py`
- `tests/test_run_experiment.py`
- `experiments/quick_faiss.yaml`
- `experiments/no_gate_baseline.yaml`
- `experiments/patch_matcher.yaml`
- `experiments/lightglue_test.yaml`

Updated:

- `scripts/run_jsbsim_loop.py`
  - added `--no-final-window` for headless experiment runs

The workflow is now:

```bash
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss
```

Dry-run example:

```bash
.venv/bin/python scripts/run_experiment.py --dataset atlas_local --experiment quick_faiss --dry-run
```

Profile listing:

```bash
.venv/bin/python scripts/run_experiment.py --list
```

### Communication Boundary

Added:

- `vns/communication/__init__.py`
- `vns/communication/messages.py`
- `tests/test_communication_messages.py`
- `docs/COMMUNICATION.md`

Message objects now exist for:

- `NavigationState`
- `CameraFrameRequest`
- `LocalizerEstimate`
- `AutopilotCommand`

This keeps future PX4/ArduPilot adapters outside matcher and simulation internals.

### Developer Inspection Tools

Added:

- `vns/debug/dataset_inspection.py`
- `scripts/inspect_dataset.py`
- `tests/test_dataset_inspection.py`
- `tests/test_cli_smoke.py`
- `docs/DEVELOPER_TOOLS.md`

Useful commands:

```bash
vns-inspect-dataset --config atlas_local
vns-inspect-dataset --config atlas_local --json
vns-prepare-dataset --config atlas_local --dry-run
vns-run-experiment --dataset atlas_local --experiment quick_faiss --dry-run
vns-run-experiment --dataset atlas_local --experiment template_smoke
```

Current `atlas_local` inspection shows:

- Atlas tile DB exists
- `atlas_local` is configured for the small zoom-15 Cappadocia AOI inside the current Atlas DB
- feature preparation filters the 11,002 zoom-15 Atlas tiles down to 144 tiles inside the configured AOI
- features are not built yet
- FAISS index is not built yet
- `ready_for_localization=false`

### Controlled Benchmark Layer

Added:

- `vns/benchmark/`
- `vns/cli/run_benchmark.py`
- `vns/cli/view_benchmark.py`
- `scripts/run_benchmark.py`
- `scripts/view_benchmark.py`
- `tests/test_controlled_benchmark.py`
- `tests/test_run_benchmark_cli.py`
- `tests/test_benchmark_report.py`
- `docs/TEST_TIERS.md`
- `docs/BENCHMARKS.md`

Updated:

- `pyproject.toml`
- `README.md`
- `docs/ARCHITECTURE.md`

The first benchmark suite is:

```bash
vns-run-benchmark --suite golden
```

It generates deterministic synthetic satellite-style tiles under:

```text
data/benchmarks/golden/fixture/
```

and writes:

```text
data/benchmarks/golden/result.json
```

Render the benchmark JSON as a visual HTML report:

```bash
vns-view-benchmark data/benchmarks/golden/result.json
```

Current report path:

```text
data/benchmarks/golden/result.html
```

The current cases are:

- `exact_tile`
- `crop_from_mosaic`
- `short_route_template`

Latest local benchmark result:

```text
Benchmark suite: golden_controlled
Passed: True
exact_tile max_error=0.014 m
crop_from_mosaic max_error=0.000 m
short_route_template max_error=2.667 m
```

This benchmark has no camera realism. It verifies module wiring, coordinate math, template matching, localization loop behavior, metrics, and JSON result saving in the simplest possible world.

### Headless Runtime Boundary

Added:

- `vns/runtime/`
- `vns/cli/run_test_flight.py`
- `scripts/run_test_flight.py`
- `tests/test_runtime_footprint.py`
- `tests/test_runtime_events.py`
- `tests/test_runtime_test_flight.py`
- `tests/test_run_test_flight_cli.py`
- `Atlas/tests/test_test_flight_ui.py`
- `pyproject.toml` now includes both `tests` and `Atlas/tests` in default pytest discovery.
- `docs/RUNTIME.md`

Updated:

- `pyproject.toml`
- `README.md`
- `docs/ARCHITECTURE.md`

VBN can now run a test flight without Atlas:

```bash
vns-run-test-flight --config atlas_local --matcher template
```

Default outputs:

```text
data/test_flights/latest.json
data/test_flights/latest.jsonl
```

The runtime emits plain serializable events with:

- true position
- estimated position
- camera footprint polygon
- matcher status
- error in meters
- candidate matches
- optional base64 camera frame

Latest short local headless runtime check:

```text
vns-run-test-flight --config atlas_local --matcher template --duration 5
5 total frames
5 valid frames
mean error 2.6 m
CEP90 3.5 m
max error 3.7 m
```

Architecture rule:

```text
Atlas can visualize runtime events and send debug commands.
VBN runtime computes and must not depend on Atlas.
```

Current Atlas/VBN realtime state:

- `vns-run-test-flight` still runs without Atlas.
- `vns-run-test-flight --route-file route.json` can now fly a custom JSON waypoint route.
- `vns-atlas-viewer --port 8765` now exposes a VBN Test Flight panel.
- Atlas can draw a route polyline, start/stop a VBN runtime session, and display:
  - camera frame
  - camera footprint polygon
  - truth marker
  - VBN estimated-position marker
  - error line
  - candidate matches
  - live mean/CEP90 metrics
- Atlas panels are collapsible.
- The VBN Test Flight panel is on the right side.
- The tile layer uses the downloaded tile native zoom range, so downloaded
  tiles remain visible when zooming in/out.
- `Until Done` can run a simulated route until completion instead of using a
  fixed duration.
- `LightGlue Viz` optionally includes LightGlue match stats/keypoints and draws
  a backend-generated side-by-side match visualization image in Atlas.
- Atlas now has a named route library stored at `Atlas/data/routes.json`.
- Atlas auto-generates a `Default Line` route across the largest/highest-zoom
  downloaded tile region.
- Saved routes can be loaded in the UI or started through the API with
  `route_name`.
- The realtime bridge lives in `Atlas/scripts/tile_viewer.py`, but it calls `vns.runtime.test_flight`; the VBN algorithm still lives outside Atlas.

Latest focused realtime verification:

```text
.venv/bin/python -m pytest tests/test_runtime_test_flight.py tests/test_run_test_flight_cli.py Atlas/tests/test_test_flight_ui.py -q
8 passed

.venv/bin/python -m compileall -q vns Atlas/scripts Atlas/tests tests
passed

.venv/bin/python -m pytest -q
155 passed, 3 warnings in 62.84s

vns-atlas-viewer --no-browser --port 8766
POST /api/test-flight/start with a short atlas_local route
finished, 1 event, mean error 4.07 m

Atlas current server smoke:
GET /api/test-flight/state -> idle
GET /tiles/{z}/{x}/{y}.png from Atlas DB -> returned image bytes
POST /api/test-flight/start with route_until_complete=true -> finished, 8 events
GET /api/routes -> Default Line present
POST /api/routes/save name=A -> saved
POST /api/test-flight/start route_name=A -> finished, 13 events
Atlas HTML contains backend `match_viz` display path and server is idle/healthy.
```

### Config Profiles

Added:

- `configs/cappadocia.yaml`
- `configs/san_francisco.yaml`
- `configs/atlas_local.yaml`
- `docs/CONFIGS.md`

Updated:

- `vns/core/config.py`

You can now load config profiles by name:

```bash
vns-run-jsbsim --config cappadocia
vns-run-jsbsim --config san_francisco
vns-run-jsbsim --config atlas_local
```

Root `config.yaml` and `config_sf.yaml` are legacy compatibility files. New work should use named profiles under `configs/`.

`atlas_local` was corrected after a mismatch: the Atlas DB currently has zooms 14 and 15, not zoom 17 San Francisco tiles. The profile now uses a small Cappadocia zoom-15 AOI so it can run against the current `Atlas/data/tile_db.sqlite`.

Added:

- `experiments/template_smoke.yaml`

This gives a no-model Atlas-backed run that does not require DINO features or FAISS:

```bash
vns-run-experiment --dataset atlas_local --experiment template_smoke
```

Latest local `template_smoke` result:

```text
45 total frames
41 valid frames
4 held frames
mean error 473.7 m
median error 3.1 m
CEP90 1520.9 m
max error 1864.6 m
```

Interpretation: the pipeline runs end-to-end on the current Atlas tiles, but the simple template matcher still has major false-lock/failure cases on this route. This is expected at this early validation stage and is exactly why Tier 4 perturbation/robustness benchmarks are needed.

### Tests

Added/updated:

- `tests/test_core.py`
- `tests/test_pipeline.py`
- `tests/test_frame_matcher.py`
- `tests/test_localization_loop.py`
- `tests/test_recorder.py`
- `tests/test_feature_extraction.py`
- `tests/test_simulation_routes.py`
- `tests/test_patch_maps.py`
- `tests/test_controlled_benchmark.py`
- `tests/test_run_benchmark_cli.py`
- `tests/test_benchmark_report.py`
- `tests/test_runtime_footprint.py`
- `tests/test_runtime_events.py`
- `tests/test_runtime_test_flight.py`
- `tests/test_run_test_flight_cli.py`

Latest focused verification:

```text
26 passed in 0.09s
```

Latest full verification:

```text
135 passed, 3 warnings in 68.84s
```

Warnings were DINOv2 `xFormers is not available` warnings. Correctness passed; it may only affect speed.

Latest focused verification for runtime, matching, and localization:

```text
16 passed in 1.39s
```

Latest benchmark marker verification:

```text
3 passed, 120 deselected in 2.48s
```

Latest compile check:

```bash
.venv/bin/python -m compileall -q vns scripts tests Atlas/atlas Atlas/scripts Atlas/tests
```

Result: passed with no output.

### Python Environment

Created:

```bash
.venv
```

Activate:

```bash
source .venv/bin/activate
```

Installed and previously verified:

- `torch 2.12.0+cu130`
- `torchvision 0.27.0+cu130`
- `opencv-python`
- `faiss-cpu`
- `jsbsim`
- `lightglue` from GitHub
- `matplotlib`
- `scikit-learn`
- `timm`
- `h5py`
- `pytest`

CUDA was visible during environment setup:

```text
cuda_available: True
```

## Current State Of Main Script

`scripts/run_jsbsim_loop.py` is now mostly orchestration:

1. parse CLI args
2. load config/profile
3. build tile mosaic
4. build matcher bundle
5. build camera
6. build simulation bundle
7. configure spatial gate
8. run simulator
9. run localization loop
10. summarize metrics
11. save outputs
12. save/show plots

The large inline visualization, saving, plotting, and matching-loop blocks have been extracted.

## Next Steps

The main cleaning foundation is complete and the first controlled benchmark layer exists. Remaining work should now grow validation in tiers:

1. Create the experimental localization architecture with three replaceable layers:
   high-frequency tracking, low-frequency relocalization, and fusion/state
   estimation.
2. Keep model and algorithm choices open until they are implemented, tested,
   and compared under the same benchmark conditions.
3. Add Tier 4 synthetic perturbation benchmarks: blur, noise, JPEG compression, brightness/contrast, crop offset, scale/FOV mismatch, and rotation.
4. Add comparison reports that can show benchmark regressions across runs.
5. Build the local Atlas feature store and FAISS index before running real localization on `atlas_local`.
6. Add a replay interface for open-source datasets once controlled benchmarks are stable.
7. Add real PX4/ArduPilot adapters behind `vns/communication` after the VBN module itself is validated.

## Latest Atlas / LightGlue Debug Checkpoint

Atlas can now trigger the same VBN test-flight backend and request LightGlue/SuperPoint match debug data for the web UI.

What changed:

- `vns-run-test-flight` has a `--show-lightglue-window` option.
- The OpenCV LightGlue window now has `--lightglue-window-every-n` and `--lightglue-window-wait-ms` controls.
- Atlas no longer sends `show_lightglue_window` when the `LightGlue Viz` checkbox is enabled.
- Atlas `LightGlue Viz` now only requests backend match-debug data for the web UI.
- `FrameMatcher` opens an OpenCV window named `SuperPoint Matches` when LightGlue debug visualization is enabled.
- The OpenCV window is shown before route jump-gate rejection, so rejected LightGlue candidates can still be inspected.
- The OpenCV window is created once, uses `cv2.startWindowThread()` when available, and waits 50 ms per shown frame by default to avoid the window becoming unresponsive.
- OpenCV visualization is currently disabled in Atlas; keep the CLI flag only for temporary local debugging.
- Atlas server was restarted on `http://localhost:8765`.

How to test from Atlas:

1. Open `http://localhost:8765`.
2. Select matcher `lightglue`.
3. Enable `LightGlue Viz`.
4. Start a route.
5. The web UI should show LightGlue match visualization when match-debug data is available.

Temporary OpenCV debug from CLI, disabled by default:

```bash
vns-run-test-flight --config atlas_local --matcher lightglue --route diagonal --route-until-complete --include-match-debug --show-lightglue-window --no-gpu
```

For a lighter debug run, reduce the number of processed frames:

```bash
vns-run-test-flight --config atlas_local --matcher lightglue --route diagonal --route-until-complete --record-hz 0.2 --include-match-debug --show-lightglue-window --lightglue-window-wait-ms 100 --no-gpu
```

Latest verification:

```bash
.venv/bin/python -m py_compile vns/runtime/test_flight.py vns/pipeline/frame_matcher.py vns/cli/run_test_flight.py Atlas/scripts/tile_viewer.py
.venv/bin/python -m pytest tests/test_frame_matcher.py tests/test_runtime_test_flight.py Atlas/tests/test_test_flight_ui.py -q
.venv/bin/python -m pytest -q
```

Result: full suite passed, `157 passed, 3 warnings`.

## Latest Atlas Backend Monitor Checkpoint

Atlas now has a separate backend/debug page:

```text
http://localhost:8765/backend
```

What it shows:

- Atlas server/process info, Python version, platform, and active threads.
- Tile database path, tile count, zoom levels, region count, and route count.
- Current test-flight status, selected matcher, frame count, metrics, and latest event.
- Module status cards for Atlas session, route, VBN runner, tile DB, mosaic, camera model, simulation runner, matcher, and runtime loop.
- Recent backend log/debug messages from an in-memory log buffer.

Supporting API:

```text
GET /api/backend/status
```

Atlas map page links to this page as `Backend Monitor`.

Latest verification:

```bash
.venv/bin/python -m py_compile Atlas/scripts/tile_viewer.py
.venv/bin/python -m pytest Atlas/tests/test_test_flight_ui.py -q
.venv/bin/python -m pytest -q
```

Result: full suite passed, `158 passed, 3 warnings`.

## Latest Atlas Match Detail Checkpoint

Atlas now has a larger LightGlue/detail view:

```text
http://localhost:8765/match-detail
```

It can also be opened from the Atlas `LightGlue Matches` panel with `Detailed View`.

What it shows:

- Left: current camera frame.
- Left lower: the map/mosaic crop that LightGlue is comparing against the camera frame.
- Right: map view with truth position, VBN estimated position, error line, camera footprint, and the compared mosaic/search area.
- Bottom: frame, status, truth coordinate, VBN estimate coordinate, error, matcher status, match count, and inlier count.

Runtime events now include `matcher_debug.mosaic_crop_bounds` when LightGlue match-debug data is available. This lets Atlas draw the compared map area on the map in yellow.

Latest verification:

```bash
.venv/bin/python -m py_compile Atlas/scripts/tile_viewer.py vns/runtime/test_flight.py
.venv/bin/python -m pytest Atlas/tests/test_test_flight_ui.py tests/test_runtime_test_flight.py -q
.venv/bin/python -m pytest -q
```

Result: full suite passed, `160 passed, 3 warnings`.

## Localization Architecture Direction

The current codebase does not yet have two explicit core modules named
`high_frequency_localizer` and `low_frequency_localizer`. Today it has one
per-frame localization pipeline that selects one matcher backend at a time:

- `template`
- `faiss`
- `patch`
- `lightglue`

The new architecture direction is to make the main VBN idea explicit:

```text
VBN produces continuous GPS-denied navigation by combining:

1. high-frequency relative visual tracking
2. low-frequency absolute visual relocalization / place recognition
3. a fusion/state-estimation layer that owns the final navigation state
```

The goal is not to choose the final model or algorithm immediately. The goal is
to create an architecture where different models and algorithms can be plugged
in, run under the same scenarios, benchmarked, compared, and then selected based
on measured performance.

### Proposed Core Layers

#### 1. High-Frequency Localizer / Tracker

Purpose:

- produce high-rate relative motion updates between frames
- estimate short-term position change, velocity, heading change, and confidence
- keep the navigation state smooth between lower-rate absolute corrections

Expected outputs should be relative or local-frame measurements, not final
global truth:

```text
delta_position
delta_heading
velocity
quality/confidence
covariance or uncertainty estimate
status
debug evidence
```

Candidate methods to implement and compare:

- LightGlue/SuperPoint frame-to-frame tracking
- optical flow based tracking
- visual odometry variants
- feature tracking plus homography/essential-matrix estimation
- IMU/autopilot-assisted visual tracking when external state is available

This layer is expected to be fast and frequent, but it will drift over time.

#### 2. Low-Frequency Localizer / Relocalizer

Purpose:

- produce lower-rate absolute location candidates
- detect known/reference locations from map data
- correct drift accumulated by the high-frequency tracker
- recover from tracking loss or large accumulated uncertainty

Expected outputs should be absolute measurements or hypotheses:

```text
absolute_lat_lon candidate(s)
score/confidence
uncertainty
candidate list
verification evidence
status
debug evidence
```

Candidate methods to implement and compare:

- DINOv2/FAISS visual place recognition
- patch-token matching
- template matching
- LightGlue frame-to-map matching
- NetVLAD/AnyLoc-style global retrieval
- two-stage retrieval plus geometric verification

This layer may run slower than the high-frequency tracker, but it should be more
globally corrective and should handle relocalization.

#### 3. Fusion / State Estimator

Purpose:

- own the final navigation state
- combine high-rate relative updates with low-rate absolute corrections
- reject bad corrections and prevent false-lock jumps
- expose one stable estimate to runtime, Atlas, logs, and future autopilot
  adapters

Expected outputs:

```text
lat
lon
alt
velocity
heading
uncertainty
status
active hypotheses if needed
```

Candidate methods to implement and compare:

- confidence-weighted filter
- EKF/UKF
- particle filter
- multi-hypothesis tracker
- map-constrained filter

Important rule:

```text
High-frequency and low-frequency modules should not both own the final position.
They should emit measurements. Fusion owns the final navigation state.
```

### Experimental Package Shape

A first implementation target can be:

```text
vns/localization/
  high_rate/
    __init__.py
    base.py
    lightglue_frame_tracker.py
    optical_flow_tracker.py

  low_rate/
    __init__.py
    base.py
    faiss_place_recognizer.py
    patch_relocalizer.py
    template_relocalizer.py
    lightglue_map_verifier.py

  fusion/
    __init__.py
    measurements.py
    state_estimator.py
    simple_fusion.py
    filters.py

  runner.py
  registry.py
```

The first milestone should focus on interfaces and measurement contracts rather
than final algorithm quality.

### Measurement Contracts

Use shared dataclasses/protocols so algorithms can be swapped without changing
the runtime loop:

```text
HighRateMeasurement
LowRateMeasurement
FusedNavigationState
LocalizerDebugInfo
```

Every candidate algorithm should report:

- status
- confidence
- uncertainty or covariance when possible
- runtime latency
- debug payload
- failure reason

This makes model comparison fair and keeps Atlas/debug tooling independent from
the selected model.

### Benchmark And Selection Strategy

All candidate models and algorithms should be implemented as replaceable
backends and evaluated under the same conditions. Do not lock in the final
algorithm before benchmark results exist.

Comparison dimensions:

- absolute error: mean, median, CEP50, CEP90, max
- drift rate over time
- correction latency
- relocalization success rate
- false-lock rate
- failure recovery behavior
- FPS / latency / memory usage
- robustness under blur, noise, compression, lighting change, rotation, scale,
  FOV mismatch, crop offset, and route jumps

The benchmark plan should compare combinations, not only individual modules:

```text
high-rate tracker A + low-rate relocalizer A + fusion A
high-rate tracker A + low-rate relocalizer B + fusion A
high-rate tracker B + low-rate relocalizer A + fusion B
...
```

The final production architecture should be chosen after this comparison, not
before it.

### Migration From Current Code

Current components can be moved or wrapped into the new architecture:

- `vns.matching.faiss_index` and DINOv2 feature extraction become low-rate
  place-recognition/relocalization candidates.
- `vns.matching.patch_matcher` becomes a low-rate or mid-rate map matching
  candidate.
- `vns.matching.template_matcher` remains useful as a baseline and controlled
  benchmark method.
- Current LightGlue frame-to-map matching becomes a low-rate local map verifier.
- A new LightGlue frame-to-frame tracker should become a high-rate candidate.
- `vns.matching.spatial_gate` logic should migrate toward fusion measurement
  validation.
- `vns.runtime.test_flight` and `vns.pipeline.localization_loop` should evolve
  into runners that call high-rate, low-rate, and fusion layers instead of
  selecting only one matcher backend.

### Immediate Implementation Plan

1. Add `vns/localization/` with interface-only dataclasses and protocols.
2. Add a simple fusion baseline that can accept:
   - high-rate relative updates
   - low-rate absolute corrections
   - current simulator truth only for evaluation, not estimation
3. Wrap existing `template`, `faiss`, `patch`, and `lightglue` map matching as
   low-rate candidate adapters.
4. Implement the first high-rate tracker candidate, likely LightGlue
   frame-to-frame or OpenCV optical flow, as an experimental backend.
5. Add benchmark scenarios that run multiple backend combinations under the same
   route, frame rate, altitude, FOV, and perturbation settings.
6. Add comparison reports that rank model/algorithm combinations by accuracy,
   drift, relocalization success, false-lock rate, and FPS.
7. Only after the comparisons are stable, select the default production
   combination.

## Latest Localization Architecture Checkpoint

The high-frequency / low-frequency / fusion idea has moved from project notes
into project architecture artifacts.

Added:

- `docs/LOCALIZATION_ARCHITECTURE.md`
- `vns/localization/`
- `vns/localization/high_rate/base.py`
- `vns/localization/low_rate/base.py`
- `vns/localization/fusion/measurements.py`
- `vns/localization/fusion/state_estimator.py`
- `vns/localization/fusion/simple_fusion.py`
- `tests/test_localization_architecture.py`

Updated:

- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/RUNTIME.md`
- `docs/TEST_TIERS.md`

The new architecture is:

```text
high-frequency tracker  -> relative motion measurements
low-frequency relocalizer -> absolute map/reference corrections
fusion/state estimator -> final navigation state
```

Important rule:

```text
High-rate and low-rate modules emit measurements.
Fusion owns the final position/state.
```

The first implementation is intentionally interface-first:

- `HighRateTrackerProtocol`
- `LowRateRelocalizerProtocol`
- `FusionEstimatorProtocol`
- `HighRateMeasurement`
- `LowRateMeasurement`
- `FusedNavigationState`
- `SimpleFusionEstimator`

The goal is not to choose the final model yet. Candidate models and algorithms
will be implemented as replaceable backends, tested under the same scenarios,
and compared before selecting production defaults.

Latest focused verification:

```bash
.venv/bin/python -m compileall -q vns/localization
.venv/bin/python -m pytest tests/test_localization_architecture.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
3 passed
169 passed, 3 warnings in 82.74s
```

## Low-Frequency DINOv3/VLAD Plan

The first serious low-frequency relocalization candidate should be:

```text
DINOv3 ViT-L/16 SAT-493M
  -> patch/dense feature extraction
  -> VLAD aggregation
  -> FAISS index
  -> LowRateMeasurement absolute candidates
```

This should be treated as a strong candidate, not as the final locked
production model. The architecture must still allow side-by-side comparison with
other candidates such as DINOv2/AnyLoc-style VLAD, SALAD, MegaLoc, patch
matching, template matching, and LightGlue frame-to-map verification.

### Why This Candidate

- It matches the low-frequency role: camera frame to map/tile database retrieval.
- DINOv3 has current foundation-model features, and the SAT-493M variant is
  directly relevant to satellite/aerial imagery.
- VLAD gives a proven global descriptor over patch/dense features.
- FAISS is already present in the project and can index arbitrary float32
  descriptor dimensions.
- It fits the new low-rate relocalizer contract cleanly.

### Required Updates

#### 1. Feature Extractor Layer

Current feature extraction is DINOv2 CLS-token based:

```text
vns/features/extractor.py
```

Current flow:

```text
image -> DINOv2 -> CLS vector -> L2 normalize -> FAISS
```

Needed flow:

```text
image -> DINOv3 -> patch/dense tokens -> VLAD -> L2 normalize -> FAISS
```

Add a DINOv3 extractor, likely:

```text
vns/features/dinov3_extractor.py
```

or a cleaner split:

```text
vns/features/backbones.py
vns/features/global_descriptors.py
```

#### 2. VLAD Aggregator

VLAD does not exist yet. Add:

```text
vns/features/vlad.py
```

Responsibilities:

- accept patch/dense descriptors
- train or load a codebook
- assign descriptors to clusters
- aggregate residuals
- intra-normalize and final L2-normalize
- return one global descriptor per tile/frame

The VLAD codebook should be saved as an artifact, for example:

```text
data/vlad/dinov3_sat493m_k64.npy
```

#### 3. Feature Store Metadata

Current `FeatureStore` stores:

```text
/embeddings
/tile_ids
```

It should also store metadata/attributes so incompatible artifacts are not
mixed accidentally:

```text
backbone = dinov3
model = dinov3_vitl16_sat493m
descriptor = vlad
input_size = 448
vlad_clusters = 64
embedding_dim = ...
codebook_path = ...
```

#### 4. Dataset Preparation Refactor

`vns/pipeline/dataset_preparation.py` currently imports and constructs
`DINOv2Extractor` directly. Replace that with a factory:

```text
build_feature_extractor(cfg)
build_descriptor_pipeline(cfg)
```

Target preparation flow:

```text
load tiles
load DINOv3 backbone
train/load VLAD codebook
extract DINOv3 patch features
aggregate with VLAD
save descriptors
build FAISS index
```

#### 5. Runtime Query Pipeline

`vns/pipeline/matcher_factory.py` currently builds a DINOv2 extractor for FAISS
queries. The runtime query pipeline must use the same descriptor stack that
built the index:

```text
query frame -> DINOv3 patch/dense tokens -> VLAD -> FAISS
```

This should eventually live as a low-rate adapter:

```text
vns/localization/low_rate/dinov3_vlad_relocalizer.py
```

Output:

```text
LowRateMeasurement(
  candidates=[AbsolutePositionCandidate(...)]
)
```

#### 6. FAISS Compatibility

`vns/matching/faiss_index.py` is mostly ready because it builds the FAISS index
from `embeddings.shape`. Requirements:

- descriptors must be `float32`
- descriptors should be L2-normalized
- metadata must still include tile IDs and lat/lon centers

### Suggested Config Shape

Add a separate config instead of replacing the current DINOv2 one immediately:

```text
configs/atlas_local_dinov3_vlad.yaml
```

Example shape:

```yaml
features:
  backbone: "dinov3"
  model: "dinov3_vitl16_sat493m"
  descriptor: "vlad"
  input_size: 448
  batch_size: 4
  device: "auto"
  store_path: "data/features_atlas_local_dinov3_vlad.h5"

vlad:
  clusters: 64
  codebook_path: "data/vlad/dinov3_sat493m_k64.npy"

matching:
  index_type: "flat"
  top_k: 10
  index_path: "data/faiss_atlas_local_dinov3_vlad.index"
  metadata_path: "data/faiss_atlas_local_dinov3_vlad_metadata.npy"
```

Expected command:

```bash
vns-prepare-dataset --config atlas_local_dinov3_vlad
```

Expected artifacts:

```text
data/features_atlas_local_dinov3_vlad.h5
data/faiss_atlas_local_dinov3_vlad.index
data/faiss_atlas_local_dinov3_vlad_metadata.npy
data/vlad/dinov3_sat493m_k64.npy
```

### Minimum Implementation Order

1. Add `vns/features/vlad.py`.
2. Add unit tests with small fake patch descriptors.
3. Add DINOv3 extractor/backbone support.
4. Add `configs/atlas_local_dinov3_vlad.yaml`.
5. Refactor dataset preparation to use a descriptor factory.
6. Build DINOv3/VLAD feature store.
7. Build FAISS index from the DINOv3/VLAD descriptors.
8. Add `LowRateRelocalizerProtocol` adapter for DINOv3/VLAD retrieval.
9. Add LightGlue verifier after top-K retrieval works.

## Latest Low-Frequency DINOv3/VLAD Implementation Checkpoint

Started implementing the low-frequency plan in a modular way. The goal is still
to support multiple candidate backends and compare them under the same
conditions.

Added:

- `vns/features/vlad.py`
- `vns/features/dinov3_extractor.py`
- `vns/features/descriptor_factory.py`
- `vns/localization/low_rate/descriptor_faiss_relocalizer.py`
- `vns/localization/low_rate/dinov2_faiss_relocalizer.py`
- `vns/localization/low_rate/dinov3_vlad_relocalizer.py`
- `vns/localization/low_rate/lightglue_verifier.py`
- `configs/atlas_local_dinov3_vlad.yaml`
- `tests/test_vlad.py`

Updated:

- `vns/features/store.py`
- `vns/pipeline/dataset_preparation.py`
- `vns/localization/low_rate/base.py`
- `vns/localization/low_rate/__init__.py`
- `tests/test_dataset_preparation.py`
- `tests/test_features.py`
- `tests/test_localization_architecture.py`
- `docs/LOCALIZATION_ARCHITECTURE.md`

Current implemented shape:

```text
DINOv3 patch extractor
  -> VLAD codebook train/load
  -> VLAD descriptor extraction
  -> FeatureStore with metadata
  -> FAISS-compatible descriptor output
```

Low-rate relocalizer shape:

```text
descriptor extractor
  -> FAISS query
  -> top-K AbsolutePositionCandidate list
  -> CandidateVerifierProtocol
  -> LowRateMeasurement
```

Validation / verification stage is now explicit in code via:

```text
CandidateVerifierProtocol
CandidateVerificationResult
PassThroughVerifier
LightGlueVerifier
```

The LightGlue verifier now exists:

```text
LightGlueVerifier:
  camera frame
    vs
  candidate map/tile crop

  -> keypoint matches
  -> RANSAC homography / inlier checks
  -> rerank or reject top-K candidates
```

Implementation note: `LightGlueVerifier` wraps an existing LightGlue-style
matcher object. It does not scan the whole map; it only validates the top-K
retrieval candidates by matching the camera frame against local candidate map
crops.

DINOv2 status:

- Existing DINOv2 CLS extraction still works.
- `DINOv2Extractor.metadata` now identifies the descriptor pipeline.
- `DINOv2FaissRelocalizer` represents the current DINOv2 CLS + FAISS baseline
  inside the new low-rate architecture.
- `DescriptorFaissRelocalizer` is the shared adapter for descriptor + FAISS
  retrieval, so DINOv2, DINOv3/VLAD, and future descriptor models can use the
  same low-rate interface.

Important: LightGlue verifier should not replace DINOv3/VLAD retrieval. It is
the second-stage validation step after retrieval narrows the search to top-K
candidate map regions.

Current DINOv3 model loading direction:

```text
dinov3_vitl16_sat493m -> hf_hub:timm/vit_large_patch16_dinov3.sat493m
```

Dry-run command works without downloading/running the heavy model:

```bash
vns-prepare-dataset --config atlas_local_dinov3_vlad --dry-run --no-gpu
```

Latest focused verification:

```bash
.venv/bin/python -m compileall -q vns/features vns/localization vns/pipeline
.venv/bin/python -m pytest tests/test_vlad.py tests/test_dataset_preparation.py tests/test_features.py tests/test_localization_architecture.py -q
.venv/bin/python -m pytest -q
vns-prepare-dataset --config atlas_local_dinov3_vlad --dry-run --no-gpu
```

Result:

```text
22 passed
174 passed, 3 warnings in 73.42s
dry-run resolved configs/atlas_local_dinov3_vlad.yaml
```

Latest focused verification after adding DINOv2 low-rate baseline adapter and
LightGlue verifier:

```bash
.venv/bin/python -m compileall -q vns/features vns/localization
.venv/bin/python -m pytest tests/test_features.py tests/test_localization_architecture.py tests/test_dataset_preparation.py tests/test_vlad.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
26 passed
178 passed, 3 warnings in 64.86s
```

## Latest DINOv3/VLAD Artifact Build Checkpoint

The DINOv3/VLAD low-frequency artifact build was run successfully with:

```bash
vns-prepare-dataset --config atlas_local_dinov3_vlad --no-gpu
```

Observed build result:

```text
Filtered 16548 zoom-15 tiles to 144 tiles inside configured AOI
Loaded hf_hub:timm/vit_large_patch16_dinov3.sat493m
Trained VLAD codebook with 64 clusters
Saved VLAD codebook -> data/vlad/dinov3_sat493m_k64.npy
Saved 144 embeddings (dim=65536)
Built FAISS index: type=flat, n=144, d=65536, gpu=False
Dataset preparation complete
```

Generated artifacts:

```text
data/features_atlas_local_dinov3_vlad.h5
data/faiss_atlas_local_dinov3_vlad.index
data/faiss_atlas_local_dinov3_vlad_metadata.npy
data/vlad/dinov3_sat493m_k64.npy
```

Current inspection result:

```text
ready_for_localization: true
features.count: 144
features.embedding_dim: 65536
index.metadata_count: 144
```

Feature store metadata:

```text
backbone: dinov3
model: dinov3_vitl16_sat493m
descriptor: vlad
input_size: 256
vlad_clusters: 64
codebook_path: data/vlad/dinov3_sat493m_k64.npy
embedding_dim: 65536
```

Notes:

- The `--no-gpu` flag currently controls FAISS index building, not feature
  extraction. Feature extraction used the configured feature device
  (`features.device: auto`), which selected CUDA.
- Hugging Face emitted an unauthenticated-request warning. This is not a
  correctness issue; setting `HF_TOKEN` can improve rate limits and download
  reliability.
- Running without `--no-gpu` requested GPU FAISS, but the installed FAISS wheel
  is CPU-only, so FAISS correctly fell back to CPU.
- The dataset preparation result/logging now reports the actual FAISS execution
  mode after fallback via `FaissIndex.use_gpu`.

Latest focused verification after the FAISS GPU fallback reporting fix:

```bash
.venv/bin/python -m pytest tests/test_dataset_preparation.py tests/test_matching.py tests/test_cli_smoke.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
19 passed
178 passed, 3 warnings in 69.69s
```

## Latest Low-Rate Query Smoke Checkpoint

Added reusable query tooling:

- `vns/cli/query_low_rate.py`
- `scripts/query_low_rate.py`
- `tests/test_query_low_rate_cli.py`
- `vns-query-low-rate` console entry in `pyproject.toml`
- `README.md` quick-start query example

The CLI performs:

```text
tile/camera frame
  -> configured descriptor extractor
  -> FAISS top-K retrieval
  -> location candidate table
```

It is descriptor-agnostic and uses the config, so it works for both DINOv2 CLS
and DINOv3/VLAD style datasets.

Real DINOv3/VLAD smoke query was run with:

```bash
vns-query-low-rate --config atlas_local_dinov3_vlad --image data/tiles/15/19551/12558.png --top-k 5 --no-gpu
```

Result:

```text
Dim: 65536
Truth: lat=38.698372 lon=34.799194
Top-1 tile_id=1 distance=0.0000 error=0.00 m
Best estimate: lat=38.698372 lon=34.799194
```

This proves the first low-rate retrieval path works end to end:

```text
tile image -> DINOv3/VLAD descriptor -> FAISS top-K -> location candidate
```

Atlas integration:

- Atlas main page now includes a collapsible `Low-Rate Query` panel.
- The panel calls `POST /api/low-rate/query`.
- User can select dataset config, image path, top-K, and optional descriptor
  device.
- The panel renders descriptor dimension, truth coordinate when available,
  top-K candidates, distances, and error in meters.

Local Atlas verification:

```bash
vns-atlas-viewer --no-browser --port 8766
POST http://localhost:8766/api/low-rate/query
```

Result:

```text
HTTP 200
descriptor_dim: 65536
top-1 tile_id: 1
top-1 error_m: 0.0
```

Latest verification:

```bash
pip install -e .
.venv/bin/python -m compileall -q vns/cli/query_low_rate.py scripts/query_low_rate.py
.venv/bin/python -m pytest tests/test_query_low_rate_cli.py tests/test_cli_smoke.py tests/test_localization_architecture.py -q
.venv/bin/python -m pytest Atlas/tests/test_test_flight_ui.py tests/test_query_low_rate_cli.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
13 passed
180 passed, 3 warnings in 64.58s
```

## Latest DINOv3/VLAD Test Flight Checkpoint

The extra `Low-Rate Query` panel is only a single-image debug path. The main
flight workflow is now the `VBN Test Flight` panel.

Runtime update:

- `matcher=faiss` no longer hard-codes `DINOv2Extractor`.
- It now uses `vns.features.descriptor_factory.build_descriptor_extractor(cfg)`.
- Therefore selecting `Dataset=atlas_local_dinov3_vlad` and `Matcher=faiss`
  runs each simulated camera frame through:

```text
camera frame -> DINOv3/VLAD descriptor -> FAISS top-K -> tile-center candidate
```

Atlas update:

- The `VBN Test Flight` panel now has a `Top-K` input.
- Start payload includes `top_k`.
- `http://localhost:8766/` was restarted and verified to include:
  - `atlas_local_dinov3_vlad`
  - `flight-top-k`
  - `top_k` in `startTestFlight()`

Headless smoke:

```bash
vns-run-test-flight \
  --config atlas_local_dinov3_vlad \
  --matcher faiss \
  --duration 1 \
  --record-hz 1 \
  --alt-ft 2000 \
  --fov 60 \
  --top-k 10 \
  --no-gpu \
  --no-gate
```

Result:

```text
Matcher: faiss
Frames: 1
Valid: 1
Mean error: 681.1 m
```

Atlas API smoke:

```text
POST /api/test-flight/start
config=atlas_local_dinov3_vlad
matcher=faiss
top_k=10
alt_ft=2700
```

Result:

```text
status: finished
event_count: 1
matcher: faiss
status: accepted
mean_error_m: 681.4
```

Interpretation:

- DINOv3/VLAD is now usable inside the flight runtime.
- The current FAISS output is a tile-center estimate, not a pixel/footprint
  localization. At zoom 15 the nearest tile-center quantization alone can be
  hundreds of meters.
- This is expected for validation-before-verifier. The next precision step is:

```text
DINOv3/VLAD top-K coarse retrieval -> LightGlue verifier/refinement -> final low-rate fix
```

Latest verification:

```bash
.venv/bin/python -m pytest tests/test_pipeline.py tests/test_runtime_test_flight.py tests/test_run_test_flight_cli.py Atlas/tests/test_test_flight_ui.py tests/test_query_low_rate_cli.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
32 passed
183 passed, 3 warnings in 78.45s
```

## Dataset/AOI Guard Checkpoint

`atlas_local_dinov3_vlad` is not a generic "current Atlas view" dataset. It is
the Cappadocia/Nevsehir AOI:

```text
lat 38.62..38.70
lon 34.80..34.92
zoom 15
144 DINOv3/VLAD vectors
```

This explains 200+ km jumps when an Eskisehir route is run with
`Dataset=atlas_local_dinov3_vlad`: the FAISS index only contains Cappadocia
tiles, so it must return a Cappadocia candidate.

Atlas Test Flight now checks the drawn route against the selected dataset AOI
before starting. A mismatched route/config returns HTTP 400, for example:

```text
Route is outside the selected dataset AOI.
dataset=atlas_local_dinov3_vlad
AOI lat=38.6200..38.7000 lon=34.8000..34.9200
route lat=39.3000..39.4000 lon=30.9000..31.0000
```

Verification:

```bash
.venv/bin/python -m pytest Atlas/tests/test_test_flight_ui.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
12 passed
185 passed, 3 warnings in 70.92s
```

## Eskişehir z15 DINOv3/VLAD Dataset Checkpoint

Prepared a dedicated Eskişehir DINOv3/VLAD low-rate dataset profile:

```text
configs/eskisehir_z15_dinov3_vlad.yaml
```

AOI:

```text
lat 39.30..39.65
lon 30.90..31.65
zoom 15
```

Pipeline:

```text
DINOv3 ViT-L/16 SAT-493M patch tokens
-> Eskişehir-specific VLAD k=64 codebook
-> 65536-dim descriptors
-> FAISS flat index
```

Generated artifacts:

```text
data/vlad/eskisehir_z15_dinov3_sat493m_k64.npy
data/features_eskisehir_z15_dinov3_vlad.h5
data/faiss_eskisehir_z15_dinov3_vlad.index
data/faiss_eskisehir_z15_dinov3_vlad_metadata.npy
```

Artifact sizes:

```text
feature store: 235 MB
FAISS index: 753 MB
metadata: 72 KB
codebook: 257 KB
```

Preparation command:

```bash
vns-prepare-dataset --config eskisehir_z15_dinov3_vlad --no-gpu
```

Result:

```text
Filtered 16548 zoom-15 tiles to 3010 tiles inside configured AOI
Saved 3010 embeddings (dim=65536)
Built FAISS index: type=flat, n=3010, d=65536, gpu=False
Dataset preparation complete
```

Quality fix:

- `DINOv3VladExtractor` now shuffles image paths with `random_state` before
  collecting VLAD codebook samples. This avoids training the codebook only on
  the first spatial chunk when `max_descriptors` is lower than all available
  patch descriptors.

Single-tile query smoke:

```bash
vns-query-low-rate \
  --config eskisehir_z15_dinov3_vlad \
  --image /home/gz/VBN/Atlas/data/tiles/15/19223/12468.png \
  --top-k 5 \
  --no-gpu
```

Result:

```text
Dim: 65536
Truth: lat=39.465884 lon=31.195679
Top-1 tile_id=45071 distance=0.0000 error=0.00 m
```

Headless Test Flight smoke:

```bash
vns-run-test-flight \
  --config eskisehir_z15_dinov3_vlad \
  --matcher faiss \
  --duration 1 \
  --record-hz 1 \
  --alt-ft 2700 \
  --fov 60 \
  --top-k 10 \
  --no-gpu \
  --no-gate
```

Result:

```text
Matcher: faiss
Frames: 1
Valid: 1
Mean error: 215.6 m
```

Atlas:

- `http://localhost:8766/` lists `eskisehir_z15_dinov3_vlad` in the Test
  Flight dataset selector.
- Use `Dataset=eskisehir_z15_dinov3_vlad`, `Matcher=faiss`, `Top-K=10`.

Verification:

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_features.py tests/test_dataset_preparation.py tests/test_query_low_rate_cli.py Atlas/tests/test_test_flight_ui.py -q
.venv/bin/python -m pytest -q
```

Result:

```text
43 passed
185 passed, 3 warnings in 70.45s
```

## LightGlue Verifier Wired Into FAISS Runtime Checkpoint

The `LightGlueVerifier` (previously built+tested but only instantiated in unit
tests) is now wired into the live FAISS runtime path. This delivers both the
Phase-1 (reject/rerank weak retrievals) and Phase-2 (homography sub-tile
refinement) goals in one wiring.

How it works now:

```text
matcher=faiss  ->  DINOv2/v3 descriptor -> FAISS top-K coarse tile centers
   (+ --lightglue-verify)  ->  for each top-K candidate:
        crop map around candidate -> SuperPoint+LightGlue -> RANSAC homography
        reject if inliers < min_inliers or score < min_score
        else refine to continuous lat/lon (homography maps camera centre -> map)
   -> rerank accepted candidates by confidence, return best (or held_verifier)
```

Changed:

- `vns/localization/low_rate/lightglue_verifier.py`
  - reads altitude from `prior_state` when candidate `alt_m` is None
  - stashes the full geometric match dict on the verified candidate
    (`debug["lightglue_match"]`, in-memory only) so the runtime can reuse the
    refined lat/lon, keypoints, and crop bounds without re-matching.
- `vns/pipeline/matcher_factory.py`
  - `MatcherFactoryOptions`: `lightglue_verify`, `verify_min_inliers`,
    `verify_min_score`, `verify_search_radius_m`, `verify_max_candidates`,
    `verify_fov_deg`.
  - `MatcherBundle`: new `verifier` field.
  - `_build_faiss_matcher(cfg, mosaic, options)` now also builds a
    `LightGlueMatcher` + `LightGlueVerifier` when `lightglue_verify` is set
    (`_build_lightglue_verifier`).
- `vns/pipeline/frame_matcher.py`
  - `_match_faiss` runs the verifier on the top-K when present
    (`_verify_faiss_candidates`): rejects -> `held_verifier`, accepts -> refined
    best. Raw FAISS top-K stay as `candidates` (the coarse GUI markers).
- `vns/runtime/test_flight.py` + `vns/cli/run_test_flight.py`
  - `--lightglue-verify`, `--verify-min-inliers`, `--verify-min-score`,
    `--verify-search-radius`, `--verify-max-candidates`.
- `tests/test_faiss_lightglue_verify.py` (new): accept/refine/rerank, reject,
  raw top-K preserved, no-verifier unchanged.

Verification:

```bash
.venv/bin/python -m pytest -q
# 188 passed, 3 warnings
```

Real in-band smoke flight (eskisehir_z15, DINOv2 CLS, alt 2400 ft ~ GSD-matched,
short in-AOI route, top-k 10):

```text
                baseline faiss     faiss + --lightglue-verify
valid frames    8/8 (all kept)     4/8 (4 rejected as held_verifier)
mean error      16358 m            7.1 m
CEP90           29215 m            10.3 m
```

Per-frame: FAISS returned confident but geographically WRONG tiles
(distance 0.11-0.24 yet 4-29 km off) on most frames. The verifier rejected the
4 frames where no top-K candidate was geometrically verifiable, and on the other
4 it both rescued the correct tile from the top-K (top-1 was 4-24 km wrong on
frames 2/3/4) and refined it to 5-12 m. FPS dropped 62 -> ~10 (LightGlue cost).

Key takeaway: this both demonstrates the value (false-lock rejection + sub-tile
refinement, 16 km -> 7 m) and confirms the verifier needs the camera GSD ~ map
GSD (run at the z15 band, ~2400 ft). The next step is dynamic GSD crop-scaling
inside `LightGlueMatcher.match` so refinement works at variable altitude without
hand-tuning ("önce sabitle, sonra ölçekle" — the scaling part).

Not yet done (intended follow-ups):

- Dynamic GSD crop-scaling in `LightGlueMatcher.match` (resize map crop to camera
  GSD; back-convert matched pixels) so altitude need not be hand-tuned.
- Feed verifier output through fusion (`SimpleFusionEstimator`) instead of
  directly into `PositionEstimate`; populate `uncertainty_m` from inlier count.
- Atlas GUI toggle + thresholds for the verifier.
- A controlled benchmark case comparing faiss vs faiss+verify (false-lock rate,
  CEP, FPS).

## Dynamic GSD Checkpoint (implemented, off by default — empirically not beneficial here)

Implemented dynamic GSD crop-scaling in `LightGlueMatcher.match()`: optionally
resample the map crop to the camera's metres-per-pixel before SuperPoint so
feature scales match across altitudes, then divide matched crop-pixel coords by
the scale to map back to the original crop / full mosaic.

- `vns/matching/lightglue_matcher.py`: `gsd_crop_scale()` helper (pure,
  unit-tested) + `match_gsd`/`min_gsd_scale`/`max_gsd_scale` ctor flags + the
  resample + inverse mapping + GSD telemetry in the result dict
  (`gsd_scale`, `gsd_clamped`, `camera_gsd_m`, `mosaic_gsd_m`).
- Plumbed `match_gsd` through `MatcherFactoryOptions`, `TestFlightOptions`,
  `FlightCompareOptions`, and CLI `--match-gsd` (opt-in).
- `tests/test_gsd_scale.py` (unit): in-band≈1, up/down-sample, clamp, no-op.

**Verification — correct, but does not help on synthetic data:**

Coordinate transform audited 4 ways (3 lenses + synthesis): scale direction
(`mosaic_gsd/camera_gsd`), inverse mapping (`mcx/gsd_scale + x0`, viz
`kp1/gsd_scale`), both homography and translation paths — all correct, no
off-by-scale/origin bug.

Empirical A/B (eskisehir_z15_dinov3_vlad, short route, faiss+verify, identical
FAISS top-K):

```text
4500 ft (GSD gap ~1.9x):  match_gsd OFF -> mean 2.7m ; ON -> mean 4.3m
6000 ft (GSD gap ~2.55x): match_gsd OFF -> mean 3.4m ; ON -> mean 5.9m
1000 ft:                  both held 8/8 (FAISS retrieval fails; footprint << tile)
```

Conclusion: SuperPoint/LightGlue is already scale-robust to ~2.5x on these
crop-from-mosaic frames, so resampling only adds interpolation blur + rounding
noise (≈1.6-1.7x worse), with no benefit. The real low-altitude failure is a
FAISS-retrieval/footprint problem, not a LightGlue-GSD problem — GSD scaling of
the verify crop cannot fix it. ON still produces correct ~meter positions (proof
the transform is right), just noisier.

**Decision: `match_gsd` defaults to False** (user-confirmed). Kept as a correct,
tested, opt-in capability for when real/photoreal imagery or extreme scale gaps
are introduced (different sensor/resolution/season), where GSD matching should
matter more than on same-mosaic synthetic crops. Full suite: 202 passed.

## Session Checkpoint 2026-05-30 — Benchmark coverage + visualization + first full run

This session turned the prototype into a **validated, visualized, whole-area benchmark**.

**Benchmark routes (`data/benchmarks/faiss_verify/routes/`):** synthetic coverage set
`sweep-1..10` (10 full-width E-W lawnmower bands, ~0.95 km line spacing = near
gapless, ~2249 km total) + frozen `sivri1`, all inside the z15 dinov3_vlad indexed
AOI. Reproducible via `routes/generate_routes.py`. Imported into Atlas route library.

**Multi-route benchmark (`vns/benchmark/flight_compare.py`):** `discover_routes()`
flies raw+verify **per route**; cases `faiss_raw[route]`/`faiss_verify[route]`;
`metadata.summary` + `per_route` (now incl. `verify_max_error_m`). Suite passes iff
EVERY route's verify passes. CLI `vns-run-benchmark --suite faiss_verify` (all) /
`--route-file` (one). Adversarially reviewed (12-agent workflow, 5 low findings fixed).

**docs/METRICS.md:** beginner-readable metric guide, fact-checked vs code.

**Atlas live visualization (C1-C4)** — `Atlas/scripts/tile_viewer.py` make_html
(restart viewer to apply): C1 candidate tiles as full rectangles, GREEN = verified
winner; C2 live FAISS retrieval table; C3 LightGlue accept/reject table; C4 "Flight
Stats" proof panel (CEP50/90 + counters + score-vs-error scatter). Backend feeds:
`event.zoom`, verifier per-candidate `checks`. See memory project_atlas_flight_viz.

**HTML report (`vns/benchmark/report.py`):** `faiss_raw[X]`+`faiss_verify[X]` now
merge into ONE per-route table with raw|verify columns (golden suite unaffected).

**FIRST FULL RUN (11 routes, 529 frames, GPU):** suite **PASSED 11/11**. verify
CEP90 **4.33-5.40 m** (mean 4.88), **false_lock_rate 0.0 on every route**, raw
false_lock 0.56-1.00 (mean 0.80), held 0-14.5%. So verify turns ~80%-false-lock raw
FAISS into ~5 m, zero-false-lock fixes across the WHOLE AOI. **Optimistic**:
`synthetic_same_mosaic` (camera cropped from the same mosaic).

**Known soft spots (worst-case, hidden by CEP90):** max_error per route mostly
5-9 m, but sweep-6 had a **135.7 m** outlier (frame 37) and sweep-8 **49 m**. Root
cause (reproduced): FAISS retrieval failure (correct tile at **rank 8**, but verify
only checks top-5 `verify_max_candidates`) + a weak accepted match (rank-0 tile
962 m off, 25 inliers, score 0.024 ~= min_score 0.02) whose homography refined to
135 m. NOT a false-lock (<200 m) so it passed. Fixes to try: raise
`verify_max_candidates` 5->10; tighten `min_score`/`min_inliers`.

**Module status / next:** the synthetic-validation phase of the low_rate module is
effectively DONE (green whole-area benchmark + metrics + viz). Still NOT done for a
"complete module": (1) it emits no **uncertainty** (`uncertainty_m`/covariance always
None) — needed for fusion; (2) the runtime uses the dict path, not the
`relocalizer.localize()` contract (two parallel paths); (3) fusion + scheduler not
wired; (4) the tail outliers; (5) synthetic->real gap. User's stated next phase:
"build the structure fully" (architecture) before chasing real-camera realism. So
next = Tier-1 architecture completion (unify path -> uncertainty -> fusion -> scheduler).

## Tier-1 Architecture Completion 2026-05-30 — low_rate is now the real 3-layer module

All 5 Tier-1 phases implemented + verified against a golden event-stream oracle.
**225 tests pass.** Each phase was contract-safe (additive event fields, no numpy in
JSON, default-off flags reproduce prior behaviour byte-for-byte).

- **Phase 0** — captured golden oracle (sivri1 + sweep-6 jsonl) as the regression diff.
- **Phase 1 — path unification.** Runtime drives a single `relocalizer.localize()`
  (`DescriptorFaissRelocalizer`, cached on `MatcherBundle.relocalizer`); a pipeline
  adapter in `frame_matcher._match_faiss` rebuilds the old `FrameMatchOutput`. Raw
  FAISS top-K stashed in `LowRateMeasurement.debug.details['retrieval_matches']`.
  Dead `_verify_faiss_candidates`/`_faiss_match_to_candidate` removed. **Verified
  IDENTICAL: sivri1 0/21 frame diff, sweep-6 held+135 m outlier reproduced exactly.**
- **Phase 2 — uncertainty.** New `vns/localization/low_rate/uncertainty.py`:
  `predict_position_uncertainty(match)` = `BASE_PX/sqrt(n_inliers) * gsd / gsd_scale`,
  isotropic covariance. Populated on the candidate + `LowRateMeasurement`; surfaced
  as additive `event.uncertainty_m`. New `vns/evaluation/calibration.py` (mean_z2,
  coverage, Spearman) wired into `flight_compare` per_route. Result: **mean_z2 1.95,
  coverage ~nominal (size is right) BUT Spearman −0.4 (ranking weak — synthetic
  same-mosaic error variance too low; constants un-tuned, dataset-conditional).**
- **Phase 3 — fusion.** `SimpleFusionEstimator.correct(gate_k=)` got an
  uncertainty-driven innovation gate (reject if `haversine(prior,fix) > k*sigma`).
  `TestFlightOptions.use_fusion` (default OFF) wires predict(sim dead-reckon)+correct
  in `test_flight.iter_events`; reported estimate = fused state, `error_m` recomputed.
  **Verified: the 135.7 m sweep-6 outlier (frame 37) is REJECTED -> max_error
  135.74 -> 6.26 m; default off byte-identical.** CLI `--use-fusion --fusion-gate-k`.
- **Phase 4 — scheduler.** New `vns/localization/scheduler.py` (pure `should_run`:
  start/periodic-every-N/track_lost/uncertainty triggers). `iter_events` skips the
  matcher on coast frames and synthesizes a `coast_predicted` event from
  `fusion.predict`. Additive `event.low_rate_ran`/`schedule_reason`. **Verified
  sweep-1 every_n=5: matcher ran 22% of frames, cep90 4.37 m (~= 4.60 baseline),
  0 estimate gaps.** CLI `--low-rate-every-n --low-rate-uncertainty-m`.

**Decisions used (defaults from the plan):** use_fusion default OFF (permanent A/B);
held -> None preserved when fusion off; isotropic sigma first; gate = k*sigma (k=3);
fusion on faiss+verify path; every_n=1 default; predict left as perfect sim dead-reckon
(uncertainty inflation during coast NOT yet added -> the uncertainty trigger only fires
if a fix already reports a large sigma; fine for periodic+loss triggers).

**Known limits / next (deferred to tuning, per user):** (1) uncertainty ranking
(Spearman) needs real imagery or noise to validate; constants un-tuned. (2) The
parameter "outlier tuning" (`verify_max_candidates` 5->10, tighter min_score) still
pending — fusion already neutralizes the 135 m case, so lower priority. (3) Fusion +
scheduler wired into `iter_events` only; `pipeline/localization_loop.py` left as legacy
(no divergence while fusion default-off). (4) `predict` could inflate uncertainty during
coast to drive the uncertainty trigger. (5) Atlas viewer must be RESTARTED to use the new
runtime (events are additive so the old viewer won't break, just won't show new fields).

## Resume Command

When continuing, start with:

```bash
cd /home/gz/VBN
source .venv/bin/activate
.venv/bin/python -m pytest -q
```
