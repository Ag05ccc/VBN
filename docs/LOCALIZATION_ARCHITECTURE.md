# VBN Localization Architecture

This document defines the target localization architecture. It is intentionally
model-agnostic: the project should make it easy to plug in different models and
algorithms, run them under the same conditions, compare their results, and only
then choose the production defaults.

## Current State

The three core modules and their measurement contracts **already exist as real,
swappable abstractions**. The remaining work is *composition* — wiring these
existing modules into the live runtime — not designing them from scratch.

What exists today (verified against the code):

**Protocols (the swap points):**

- `vns/localization/high_rate/base.py` — `HighRateTrackerProtocol`.
- `vns/localization/low_rate/base.py` — `LowRateRelocalizerProtocol` and
  `CandidateVerifierProtocol`.
- `vns/localization/fusion/state_estimator.py` — `FusionEstimatorProtocol`.

**Implementations:**

- High-rate: `VisualFrameTracker` and `LightGlueFrameTracker`
  (`vns/localization/high_rate/`).
- Low-rate: `DescriptorFaissRelocalizer` (`vns/localization/low_rate/`), plus
  `DINOv2FaissRelocalizer`, `DINOv3VladRelocalizer`, and the `LightGlueVerifier`
  / `PassThroughVerifier` verifiers. Selectable via
  `vns/localization/low_rate/registry.py` (`build_low_rate_relocalizer`).
- Fusion: `SimpleFusionEstimator` (`vns/localization/fusion/simple_fusion.py`).
- Scheduling: `LowRateScheduler` (`vns/localization/scheduler.py`).

**Shared measurement contract:** `vns/localization/fusion/measurements.py`
(`HighRateMeasurement`, `LowRateMeasurement`, `AbsolutePositionCandidate`,
`FusedNavigationState`, `LocalizerDebugInfo`).

**A clean composition already exists** in
`vns/pipeline/localization_loop.py::run_localization_loop` and is exercised by
`vns/benchmark/controlled.py`.

### The remaining gap (composition, not design)

The **live runtime** does not yet assemble these modules cleanly:

- `vns/runtime/test_flight.py` (`TestFlightRunner.iter_events`) hand-wires the
  predict/correct loop and also carries Atlas/base64 serialization helpers.
- The low-rate path still flows through the **procedural string-dispatch** in
  `vns/pipeline/frame_matcher.py::match_frame`, which selects one matcher at a
  time:

  - `template`
  - `faiss`
  - `patch`
  - `lightglue`

  Only the `faiss` branch currently drives the clean
  `DescriptorFaissRelocalizer` class; the others remain procedural.

So the structure below is the *target* the runtime should be refactored toward.
The work is to **wire the existing modules** into a thin composition root (see
`docs/MODULE_STATUS.md` for the staged refactor plan), not to invent them.

## Target Idea

VBN should produce continuous GPS-denied navigation by combining three layers:

```text
camera/autopilot input
        |
        v
high-frequency tracker  -> relative motion measurements
        |
        v
fusion/state estimator  -> final navigation state
        ^
        |
low-frequency relocalizer -> absolute map/reference corrections
```

Important rule:

```text
High-frequency and low-frequency modules emit measurements.
Fusion owns the final navigation state.
```

This avoids a common failure mode where two modules both try to own `lat/lon`
and the runtime has no principled way to decide which one to trust.

## Layer 1: High-Frequency Tracker

Purpose:

- run at high FPS
- estimate relative camera motion between nearby frames
- keep position and velocity smooth between absolute corrections
- provide short-term continuity when place recognition is too slow or uncertain

Typical outputs:

```text
delta position in local frame
delta heading
velocity
confidence
uncertainty or covariance
status
debug evidence
latency
```

Candidate methods to implement and compare:

- LightGlue/SuperPoint frame-to-frame tracking
- OpenCV optical flow
- sparse feature tracking plus homography
- sparse feature tracking plus essential matrix
- visual odometry variants
- visual tracking assisted by IMU/autopilot state

Expected behavior:

- fast and frequent
- good short-term smoothness
- accumulates drift over time
- should degrade gracefully when texture or overlap is poor

## Layer 2: Low-Frequency Relocalizer

Purpose:

- run at lower FPS or on demand
- match the current camera frame against map/reference data
- produce absolute position candidates
- validate top candidates geometrically when a verifier is configured
- correct drift from the high-frequency tracker
- recover from tracking loss

Typical outputs:

```text
absolute lat/lon candidate
candidate list
confidence
uncertainty
verification evidence
status
debug payload
latency
```

Candidate methods to implement and compare:

- DINOv3 SAT-493M plus VLAD plus FAISS retrieval
- AnyLoc-style DINOv2/DINOv3 VLAD retrieval
- DINOv2 plus FAISS visual place recognition
- patch-token matching
- template matching
- LightGlue frame-to-map verification
- NetVLAD/AnyLoc-style retrieval
- two-stage retrieval plus geometric verification

The intended strong low-frequency path is:

```text
DINOv3/VLAD/FAISS retrieval
  -> top-K map/tile candidates
  -> LightGlue frame-to-map verifier
  -> verified absolute candidate(s)
  -> LowRateMeasurement
```

The verifier should compare the UAV camera frame with each candidate map crop,
then use keypoint matches, inlier count, homography quality, and candidate
geometry to rerank or reject retrieval results.

Current low-rate adapters:

- `DINOv2FaissRelocalizer`: existing DINOv2 CLS + FAISS baseline.
- `DINOv3VladRelocalizer`: DINOv3 SAT-493M + VLAD + FAISS candidate.
- `LightGlueVerifier`: second-stage geometric verification for retrieved
  candidates.
- `PassThroughVerifier`: temporary verifier for retrieval-only experiments.

Expected behavior:

- slower than high-frequency tracking
- globally corrective
- able to relocalize after drift or loss
- must be conservative about false positives

## Layer 3: Fusion / State Estimator

Purpose:

- own the final navigation estimate
- combine high-rate relative measurements and low-rate absolute corrections
- reject bad absolute corrections
- track uncertainty
- expose one stable state to runtime, Atlas, logs, benchmarks, and future
  autopilot adapters

Typical outputs:

```text
lat
lon
alt
velocity
heading
uncertainty
status
active hypothesis or hypotheses
debug payload
```

Candidate methods to implement and compare:

- confidence-weighted baseline filter
- EKF
- UKF
- particle filter
- multi-hypothesis tracker
- map-constrained filter

The first fusion implementation can be simple. It only needs to establish the
measurement contract and make the runtime call pattern explicit.

## Proposed Package Shape

The first implementation target:

```text
vns/localization/
  __init__.py

  high_rate/
    __init__.py
    base.py
    lightglue_frame_tracker.py
    optical_flow_tracker.py

  low_rate/
    __init__.py
    base.py
    faiss_place_recognizer.py
    dinov3_vlad_relocalizer.py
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

The first milestone should focus on interfaces and replaceability, not final
algorithm quality.

## Measurement Contracts

Use shared dataclasses and protocols so algorithms can be swapped without
changing the runtime loop.

Suggested contracts:

```text
HighRateMeasurement
LowRateMeasurement
FusedNavigationState
LocalizerDebugInfo
HighRateTrackerProtocol
LowRateRelocalizerProtocol
CandidateVerifierProtocol
FusionEstimatorProtocol
```

Every backend should report:

- status
- confidence
- uncertainty or covariance when possible
- runtime latency
- debug payload
- failure reason

This lets Atlas, logs, and benchmarks inspect results without depending on the
selected model.

## Runtime Flow

The target runtime should eventually look like this:

```text
for each camera frame:
    high_rate_measurement = high_rate_tracker.update(frame, prior_state)
    fusion.predict_or_update(high_rate_measurement)

    if low_rate_scheduler.should_run(frame, fused_state):
        low_rate_measurement = low_rate_relocalizer.localize(frame, fused_state)
        fusion.correct(low_rate_measurement)

    event = build_runtime_event(fusion.state, measurements, debug)
    emit event
```

The scheduler is part of the architecture. Low-rate relocalization may run:

- every N frames
- every N seconds
- when uncertainty grows
- after high-rate tracking failure
- when Atlas or a replay benchmark requests it

## Benchmark Strategy

The project should evaluate both individual modules and full combinations.

Single-module metrics:

- high-rate drift over time
- high-rate FPS and latency
- high-rate tracking loss rate
- low-rate absolute error
- low-rate relocalization success rate
- low-rate false-lock rate
- low-rate latency

Combined-system metrics:

- final absolute error: mean, median, CEP50, CEP90, max
- drift rate between corrections
- correction latency
- recovery after tracking loss
- false correction rejection
- total runtime FPS
- memory usage
- stability across route shapes and altitudes

Combinations should be compared explicitly:

```text
high-rate A + low-rate A + fusion A
high-rate A + low-rate B + fusion A
high-rate B + low-rate A + fusion A
high-rate B + low-rate B + fusion B
```

The final production setup should be selected after these comparisons are
stable.

## Perturbation And Replay Plan

The next validation tiers should stress the architecture under controlled
changes:

- blur
- noise
- JPEG compression
- brightness and contrast shifts
- crop offsets
- scale and FOV mismatch
- heading and rotation mismatch
- route jumps
- tracking dropouts
- temporary low-texture frames

After synthetic perturbations are stable, add replay datasets or simulator logs
using the same result format.

## Migration From Current Code

Current components can be wrapped into the new architecture:

- `vns.matching.template_matcher` becomes a low-rate baseline relocalizer.
- `vns.matching.faiss_index` plus DINOv2 extraction becomes a low-rate place
  recognition candidate.
- `vns.matching.patch_matcher` becomes a low-rate or mid-rate map matching
  candidate.
- Current LightGlue frame-to-map matching becomes a low-rate local map verifier.
- A new LightGlue frame-to-frame tracker becomes a high-rate candidate.
- `vns.matching.spatial_gate` logic moves toward fusion measurement validation.
- `vns.runtime.test_flight` evolves into a runner that calls high-rate,
  low-rate, and fusion layers instead of selecting only one matcher backend.
- `vns.pipeline.localization_loop` can remain as legacy compatibility while the
  new localization runner matures.

## Near-Term Milestones

1. Add interface-only dataclasses and protocols under `vns/localization/`.
2. Add a simple fusion baseline that accepts relative updates and absolute
   corrections.
3. Wrap existing matchers as low-rate adapters.
4. Add the first high-rate tracker candidate.
5. Add benchmark cases for backend combinations.
6. Add comparison reports that rank combinations by accuracy, drift,
   relocalization success, false-lock rate, and FPS.
7. Choose production defaults only after benchmark evidence is strong.
