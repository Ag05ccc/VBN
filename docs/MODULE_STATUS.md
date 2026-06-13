# VNS Module Status — Living Sign-Off Table

This is the single document to answer the recurring question: **"Is this module
done? Can we sign it off?"** It is honest: it states what is built, what is
validated, and what is still blocked, with numbers.

Last updated: 2026-06-13
Numbers source: `docs/F_SERIES_FINAL_REPORT.md` (DataTest replay on UAV-VisLoc,
model B3-FT, z16 ortho, stride-1, fusion mode with low_rate every 5 frames).

## Verdict legend

- **done** — built, validated against its done-criteria, no open blocker.
- **partial** — built and works in a constrained regime, but the done-criteria
  are not fully met; a named blocker remains.
- **blocked** — the open blocker is the project's current research frontier;
  cannot be signed off until it is resolved.

## Summary table

| Module | Done-criteria | Verdict | Blocking finding (with numbers) |
|--------|---------------|---------|---------------------------------|
| **low_rate** (absolute relocalizer) | Cross-area retrieval good enough for usable fusion: unseen-part top-1 ≳ 50–60%, false-lock < 5% AND CEP50 < 500 m on **unseen** geography | **blocked** | On **trained** geography it is strong (P03 top-1 ~80%, CEP50 284 m). On **unseen** parts top-1 sits at **~27–34%** (P01/P09) and **no gating combination reached** FL<5% AND CEP50<500 m. The blocker is retrieval quality on unseen geography, not the wiring. |
| **high_rate** (frame-to-frame tracker) | A relative tracker that produces a `HighRateMeasurement` and coasts fusion between fixes; drift characterized | **partial** | `VisualFrameTracker` + `LightGlueFrameTracker` exist and satisfy `HighRateTrackerProtocol`; a verified North-axis sign bug was fixed (commit 519ae30, drive with `-heading`). Drift-over-time / FPS not yet benchmarked as a standalone module. Wired into runtime via dead-reckon, default OFF. |
| **fusion** (state estimator) | Owns final state; accepts high-rate predict + low-rate correct; rejects bad fixes; validated end-to-end | **partial → validated on trained geography** | `SimpleFusionEstimator` validated at offline-replay level on P03: **284 m CEP50 / 521 m CEP90 / 1.9% FL** (matcher every 5 frames); **258 m / 0.7% FL** with the margin gate. Cannot be signed off globally because fusion can only be as good as its low-rate input, which is blocked on unseen geography. |
| **autopilot-egress** (MAVLink GPS_INPUT) | Marshals fused state to `GPS_INPUT` and transmits; **gated on position quality** before it can drive a real autopilot | **partial** | `AutopilotAdapter` + `build_gps_input` exist and send `GPS_INPUT` (#232). Disconnected send is a safe no-op. **No position-quality gate yet** — `_inject_autopilot` sends whenever `estimated_position` exists. Must add a confidence/uncertainty gate before any real injection. |
| **SITL** (ArduPlane software-in-the-loop) | A reproducible SITL loop that consumes VNS `GPS_INPUT` and closes the loop | **partial / external** | ArduPlane SITL is built (`/home/gz/ardupilot`, tcp:127.0.0.1:5760, pymavlink+MAVProxy). The egress path can target it, but a full closed-loop VNS→SITL test is not yet part of the suite. |
| **realistic-camera** (real drone photos vs satellite map) | Real camera frame (drone photo) localized against a separate satellite ortho map, not a crop of the same mosaic | **blocked (research)** | DataTest characterizes this as the project's core cross-domain problem: bare DINOv3-VLAD+LightGlue does **not** solve real drone↔satellite (ungated ~2.5 km; gate-around-estimate diverges ~5 km; verify+heading held=1.0). This is the same blocker as low_rate unseen-geography retrieval — not a bug. |

## Which modules can be signed off today

- **Can be signed off as a validated prototype on trained geography:** the
  `low_rate + fusion` pair, in offline replay, on geography the descriptor model
  was fine-tuned on (P03: 284 m CEP50 / 1.9% FL, or 258 m / 0.7% with the margin
  gate). This is a real, reproducible result and a legitimate milestone.

- **Cannot be signed off yet:**
  - **low_rate as a general module** — unseen-geography retrieval (~27–34%
    top-1) is below the ~50–60% needed for usable fusion. This is the binding
    constraint for the whole system.
  - **fusion as a general module** — it is correct, but it inherits the low_rate
    blocker on unseen geography; it cannot rescue weak retrieval (P09 evidence:
    gates lower false-lock but explode held-rate to 73% and drift the median).
  - **autopilot-egress for real injection** — the transport exists but there is
    no position-quality gate, so it must not yet drive a live autopilot.
  - **realistic-camera** — open research; the cross-domain (drone photo vs
    satellite ortho) gap is unsolved.

## The one number that gates the whole project

**Unseen-geography retrieval top-1 must rise from ~30% to ~50–60%.** Below that,
fusion cannot carry the system (it carries P03 at ~80% top-1; it cannot carry
P01/P09 at ~30%). Gating tricks redistribute the error (false-lock ↓, held ↑,
drift ↑) but do not create signal where retrieval has none. The leverage is now
**data diversity** (date-mismatched pairs, AerialVL) or **architecture** (a
fine-zoom LightGlue verify gate), per `docs/F_SERIES_FINAL_REPORT.md` §4.

---

## Fine-zoom LightGlue verify gate (architecture lever — BUILT, default-OFF, AWAITING GPU VALIDATION)

**Status: wiring built and unit-tested; not yet GPU-benchmarked.** This is the
"architecture" lever named above. It is an **additive, default-OFF** option, so
the whole suite stays byte-identical (525 passed / 1 skipped / 1 xfailed) with it
off.

**The problem it targets.** On real drone↔satellite, the LightGlue verify layer
currently REJECTS ~100% of frames (`held=1.0`). Cross-domain SuperPoint+LightGlue
finds too few inliers between the real drone photo and the COARSE rendered
reference crop (z15/z16, ~4 m/px — detail-starved), so every candidate looks weak
and is held. The verify gate cannot do its job (accept good fixes, reject the
~70–90% false-locks) when it has no texture to match against.

**The fix (the "GSD-band split").** Keep RETRIEVING candidates at the
footprint-matched coarse zoom (the FAISS index is unchanged), but VERIFY each top
candidate by rendering it from a FINER reference so LightGlue has enough texture
to confirm/reject it and sub-tile refine the position. The finer reference is the
dataset's own full-res ortho re-tiled at a finer zoom (default `zoom + 2`,
~4× finer GSD).

**What is built.**
- `DataTestConfig.verify_fine_zoom: bool = False` and
  `verify_reference_zoom: int | None = None` (None → `zoom + 2`).
- `reference_db.build_verify_mosaic()` re-tiles the full-res ortho at the finer
  zoom into a SEPARATE tile dir/DB (`verify_tiles_z<N>/`,
  `verify_tile_db_z<N>.sqlite`) and stitches a finer `TileMosaic`. The FAISS
  index is NOT rebuilt — only the verify render gets the finer texture.
- The finer mosaic flows config → `ReferenceDB.verify_mosaic` →
  (low-rate path) `build_matcher_bundle(..., verify_mosaic=...)` directly, and
  (full pipeline path) through the additive `DataTestSeamConfig.verify_mosaic` →
  `TestFlightRunner` → `build_matcher_bundle`. `MatcherFactoryOptions.verify_fine_zoom`
  selects it; the `LightGlueVerifier`'s `LightGlueMatcher` is then built against
  the finer mosaic instead of the coarse one.
- Unit tests: `tests/test_verify_fine_zoom.py` (13 tests) — flag plumbing, the
  verifier renders from the finer mosaic when on, default-OFF/fallback uses the
  coarse mosaic, the finer mosaic is tiled at the right zoom/bounds and is finer
  GSD, and the off / atlas_esri / non-finer / no-ortho cases return `None`.

**`atlas_esri` limitation (documented).** `atlas_esri` ships only the coarse
tiles Atlas downloaded; there is no native full-res ortho to re-tile finer, so
`build_verify_mosaic` returns `None` and the verifier falls back to the coarse
mosaic (a logged no-op). To get fine-zoom verify on `atlas_esri`, the finer zoom
tiles (e.g. z18) must be DOWNLOADED first (extend `download_tiles` to fetch the
finer level into a separate DB, then build the finer mosaic from it). For now,
validate against `dataset_ortho` (full-res available), then decide if the
`atlas_esri` z18 download is worth it.

### Benchmark protocol to validate it (run on GPU)

Validate against `dataset_ortho` first (full-res ortho is on disk). The verify
gate's accept/reject is most directly observed **per-frame**, so run the protocol
in BOTH paths:

- **CLI / low-rate path** (`python -m vns.datatest`, runs the matcher every frame
  via `run_datatest`) — the cleanest per-frame held/accept signal.
- **Full-pipeline path** (`run_datatest_pipeline(cfg, mode="fusion")`) — the
  path the `held_rate ≈ 1.0` pathology was measured in.

A/B (flip ONE knob):

1. **Baseline (verify gate ON, coarse-only — today's behavior):**
   `lightglue_verify=True, verify_fine_zoom=False`. Confirm the known pathology:
   `held_rate ≈ 1.0` (the gate rejects ~everything).
2. **Treatment (fine-zoom verify ON):** the SAME run with
   `verify_fine_zoom=True` (optionally set `verify_reference_zoom`; default is
   `zoom + 2`). The first run re-tiles the ortho at the finer zoom (slow once,
   then cached under `work_dir/verify_tiles_z<N>/`).
3. Run BOTH on a **trained** part (P03) and an **unseen** part (P01):
   - On **P03**: held should drop below 1.0 and accepted fixes should hold a
     sane CEP (≈ the trained-geography CEP50, ~284 m) — i.e. the gate now passes
     true fixes instead of rejecting all.
   - On **P01 (unseen)**: the metric of merit is **false-lock rate falls while
     CEP holds** — the gate should now reject the cross-domain false-locks it
     previously could not distinguish (it held everything), without throwing away
     the few true fixes.
4. **Then** (optional) `atlas_esri`: this needs the finer-zoom tiles DOWNLOADED
   first (z18) — see the limitation above; until then it is a coarse-mosaic no-op.

CLI invocation (the flags below are real on `python -m vns.datatest`; flip
`--verify-fine-zoom` between the two runs, everything else identical):

```bash
# Baseline: verify ON, coarse-only.
cd /home/gz/VBN && PYTHONPATH=/home/gz/VBN .venv/bin/python -m vns.datatest \
  --dataset uav_visloc --root data/datasets/uav_visloc/extracted \
  --seq 01 --zoom 16 --matcher faiss --no-gate \
  --lightglue-verify -v

# Treatment: same run + fine-zoom verify (re-tiles the ortho at zoom+2 once).
cd /home/gz/VBN && PYTHONPATH=/home/gz/VBN .venv/bin/python -m vns.datatest \
  --dataset uav_visloc --root data/datasets/uav_visloc/extracted \
  --seq 01 --zoom 16 --matcher faiss --no-gate \
  --lightglue-verify --verify-fine-zoom -v
```

For the **fusion** path (where `held=1.0` was measured), drive it in Python with
the same one-knob flip:

```python
from vns.datatest.config import DataTestConfig
from vns.datatest.runner import run_datatest_pipeline

cfg = DataTestConfig(
    dataset="uav_visloc", dataset_root="data/datasets/uav_visloc/extracted",
    sequence_id="01", zoom=16, matcher="faiss",
    lightglue_verify=True,
    verify_fine_zoom=True,            # flip to False for the baseline run
    verify_reference_zoom=None,       # None -> zoom + 2
)
res = run_datatest_pipeline(cfg, mode="fusion")
print(res.held_rate, res.cep50_m, res.cep90_m)
```

Read `held_rate`, `cep50_m`, and the false-lock count from `res` /
`datatest_summary.json` / the diagnostics block, and compare ON vs OFF on the
SAME part. **The win condition: `held` drops below 1.0 AND, on the unseen part,
false-lock falls while CEP holds.**

---

## Architecture composition status (the runtime gap)

The three core modules and their contracts **exist as real abstractions**
(see `docs/LOCALIZATION_ARCHITECTURE.md` "Current State" for the file list).
The remaining work is **composition**, not design:

- The clean composition already exists in `vns/pipeline/localization_loop.py`
  and is exercised by `vns/benchmark/controlled.py`.
- The **live runtime** (`vns/runtime/test_flight.py`) does not yet assemble the
  three protocols cleanly. Its `iter_events` hand-wires the loop, and the
  low-rate path still goes through the procedural string-dispatch in
  `vns/pipeline/frame_matcher.py::match_frame` (`template`/`faiss`/`patch`/
  `lightglue`), where only the `faiss` branch uses the clean
  `DescriptorFaissRelocalizer` class.

### Refactor plan (reviewed before the risky part)

Tasks 1–2 are **done in this branch**. **Task 4 (split `TestFlightOptions`) is now
DONE** (all 5 steps, suite green per commit). **Task 3 is mostly done:** 3a/3b were
already done; **3c is partially adopted** — the fusion/high-rate/scheduler seams now
run through `NavigationPipeline` (green), with only the procedural `match_frame`
low-rate output reconciliation deferred for human review (it touches the Atlas event
schema). These touch the runtime god-object, so the deferred 3c piece still warrants
review before any further change.

1. **[DONE] Docs** — this file, the FAQ, and the corrected
   `LOCALIZATION_ARCHITECTURE.md` "Current State".

2. **[DONE] Low-rate registry seam** — `vns/localization/low_rate/registry.py`
   exposes `build_low_rate_relocalizer(name, ...)` so "swap the low-rate
   algorithm" = "ask the registry for a `LowRateRelocalizerProtocol`". The
   `faiss` matcher path already builds `DescriptorFaissRelocalizer`; the registry
   makes that selection explicit and is the seam the runtime can depend on.
   Behavior is unchanged (the registry returns the same class the factory
   already builds).

3. **NavigationPipeline composition root.**
   - **Goal:** a thin `vns/pipeline/navigation_pipeline.py::NavigationPipeline`
     that takes a `HighRateTrackerProtocol` + `LowRateRelocalizerProtocol` +
     `FusionEstimatorProtocol` + `LowRateScheduler` and runs the
     predict/correct loop, so `test_flight.py` shrinks to:
     *build the 3 modules → hand to pipeline → adapt events to Atlas.*
   - **Seed:** `vns/pipeline/localization_loop.py` (already the clean loop).
   - **Step 3a [DONE] — pure move of the Atlas/base64 serialization helpers**
     out of `test_flight.py` into `vns/runtime/event_serialization.py`
     (`matcher_debug`, `matcher_debug_from_output`, `search_area_bounds`,
     `mosaic_crop_b64`, `mosaic_crop_bounds`, `lightglue_match_viz_b64`, and the
     `points`/`tuple2`/`optional_int`/`finite_float` leaves). These are pure
     functions of an output/match dict; the move changed no behavior.
     `test_flight.py` re-imports them under their original private names, so its
     public surface (incl. the `_lightglue_match_viz_b64` symbol that a test
     imports) is identical. The instance method `_event_from_output` stays (it
     uses `self`) but now delegates to the moved helpers.
   - **Step 3b [DONE — standalone seed] — `NavigationPipeline` built and
     tested.** `vns/pipeline/navigation_pipeline.py` assembles the three
     protocols + `LowRateScheduler` and runs `step()` = high-rate predict →
     scheduler-gated low-rate correct → neutral `PipelineStepResult`. It is
     runtime-agnostic (no Atlas/sim coupling) and covered by 6 unit tests with
     fake modules (`tests/test_navigation_pipeline.py`), so it can be adopted
     incrementally. It does **not** yet replace `test_flight.iter_events`.
   - **Step 3c [PARTIAL — DONE & green for the fusion/high-rate/scheduler seams;
     low-rate output reconciliation DEFERRED].** `iter_events`, when fusion is
     active, now builds a `NavigationPipeline` and routes the fusion state machine
     through `pipeline.step_with_measurements`. The full suite is green (512
     passed, 1 skipped, 1 xfailed), including the freeze byte-identity guard and
     all DataTest tests.
     - **Migrated seams (green):**
       - **fusion predict/correct + gate_k** — every `fusion.predict` /
         `fusion.correct` now flows through `pipeline.step_with_measurements`,
         which owns the predict-then-correct order and the innovation gate. The
         pipeline is the single composition root for the fusion bookkeeping even
         though the modules are invoked outside it (`step_with_measurements` is the
         new measurement-driven entry point, with 3 unit tests).
       - **high_rate** — `_dead_reckon` was split into a measurement *producer*
         (`_high_rate_measurement` / `_high_rate_measurement_tracked`, preserving
         the tracker side effects) and pipeline *application*; the predict
         measurement is handed to the pipeline.
       - **scheduler** — the `LowRateScheduler` instance is now owned by the
         pipeline (`_make_pipeline(fusion, scheduler)`) and read back via
         `self._pipeline.scheduler`.
     - **DEFERRED (the documented hard blocker): the procedural `match_frame`
       low-rate path.** The Atlas event needs the full `FrameMatchOutput`
       (candidates, `matcher_debug`, footprints, frame b64) which a
       `LowRateRelocalizerProtocol.localize -> LowRateMeasurement` cannot carry, so
       `iter_events` still calls `match_frame` directly to build the event and only
       *derives* the `LowRateMeasurement` (with its margin/uncertainty/reacquire
       gating) from that output to feed the pipeline. Replacing `match_frame` with
       `pipeline.low_rate.localize` would lose the Atlas overlays; reconciling the
       two (e.g. by giving the low-rate protocol/measurement a debug-payload
       channel, or having the Atlas adapter consume a richer pipeline result) is a
       schema change that should be reviewed before starting.
     - **NOT pipeline concerns (intentionally not migrated):** the M4-send
       autopilot egress and the DataTest external trajectory/frame-source seams are
       input/output adapters, not part of the predict/correct loop, so they stay in
       the runner.
   - **Why the rest is staged:** the 54 DataTest "byte-identical" guarantees and
     the suite freeze oracle pin the current event schema exactly. The default
     (fusion-OFF) path deliberately never builds a pipeline, which is what keeps
     the golden oracle byte-identical; the remaining low-rate reconciliation
     touches the Atlas event schema and is the one piece left for human review.

4. **[DONE] Split `TestFlightOptions`.** Executed in full (5 steps, suite green
   after each commit):
   - `vns/runtime/run_config.py` now holds the 7 per-module dataclasses
     (`SimConfig`, `LowRateConfig`, `HighRateConfig`, `FusionConfig`,
     `SchedulerConfig`, `AtlasConfig`, `DataTestSeamConfig`) composed into
     `RunConfig`. Every field defaults to the old `TestFlightOptions` default and
     the flat<->grouped round-trip is identity (`tests/test_run_config.py`).
   - `TestFlightRunner.__init__` accepts **either** a flat `TestFlightOptions`
     **or** a grouped `RunConfig`, normalizes to a `RunConfig`, and the class
     body reads the grouped config (`self.run_config.<group>.<field>`).
   - All 16 call sites route through `RunConfig`: the production/benchmark/CLI/
     Atlas/freeze-oracle sites build a flat `TestFlightOptions` and hand the
     runner `options.to_run_config()`; `tests/test_runtime_wiring.py` builds a
     `RunConfig` directly. The flat-kwarg builder is retained intentionally where
     a call site reads better as a flat dict (e.g. the DataTest per-mode
     `_mode_flags` set that spans several groups; the bypass-construction and
     pure-defaults unit tests in `test_runtime_test_flight.py` / `test_fix_gating.py`).
   - `TestFlightOptions` is now a **documented thin shim** over `RunConfig`
     (`to_run_config` / `from_run_config`); not removed because it remains the
     ergonomic flat entry point, the back-compat `runner.options` view, and the
     surface the `object.__new__`-bypass unit tests assign directly.
   - **NEEDS HUMAN UI VERIFICATION:** the Atlas site
     (`Atlas/scripts/tile_viewer.py`, `_stream_route` runner construction) is the
     one migrated call site not covered by an automated test. Verify the live
     DataTest/test-flight page in a real (headless) browser per the "test Atlas UI
     like a user" rule — a green import does not prove the page renders/streams.

   - **Original plan / pre-refactor state (kept for reference):** one **63-field**
     god-config (`TestFlightOptions`)
     mixing sim + matcher + fusion + scheduler + high_rate + realism + autopilot
     + datatest-seam flags. It was constructed at **16 call sites across 7 files**:
     `Atlas/scripts/tile_viewer.py`, `vns/cli/run_test_flight.py`,
     `vns/datatest/runner.py`, `vns/benchmark/flight_compare.py`, and the tests
     `test_fix_gating.py`, `test_runtime_test_flight.py`,
     `test_runtime_wiring.py`. All use flat keyword arguments.
   - **Target:** per-module dataclasses composed into one `RunConfig`:
     - `SimConfig` — route, duration, dt, record_hz, alt, fov, attitude warp.
     - `LowRateConfig` — matcher name, search radius, min_score, top_k,
       verify flags (the `MatcherFactoryOptions` surface).
     - `HighRateConfig` — backbone, gsd, enable flag, lightglue/patch variant.
     - `FusionConfig` — use_fusion, fix_min_margin, fix_uncertainty_m, gates.
     - `SchedulerConfig` — low_rate_every_n, run_at_start/on_loss, uncertainty
       trigger.
     - `AtlasConfig` — viz windows, b64 emission, frame inclusion.
     - `DataTestSeamConfig` — external_trajectory/external_frame_source/
       cfg_override (the additive default-OFF seam).
   - **Step-by-step migration (keep the suite green after each step):**
     1. Add the 7 grouped dataclasses + a `RunConfig` that composes them, with
        every field defaulted to today's `TestFlightOptions` default. New code
        only.
     2. Add `RunConfig.from_options(TestFlightOptions)` and
        `TestFlightOptions.to_run_config()` mapping each flat field to its group.
        Unit-test the round-trip (flat → grouped → flat is identity).
     3. Internally, have `TestFlightRunner.__init__` build a `RunConfig` from the
        incoming `TestFlightOptions` and read the grouped config everywhere in
        the class body. `TestFlightOptions` stays the public input — no caller
        changes yet. Run the full suite.
     4. Migrate call sites one file at a time to construct grouped configs
        directly (or a `RunConfig`), each followed by a green run. Order by risk:
        tests first, then `flight_compare`, then `run_test_flight`, then
        `datatest/runner`, then `Atlas/tile_viewer` last (UI-verified per the
        "test Atlas UI like a user" rule).
     5. Once all 16 sites are migrated, demote `TestFlightOptions` to a thin
        deprecated shim (or remove it) — its only job becomes building a
        `RunConfig` from flat kwargs for any stragglers.
   - **Why plan-only this session:** 63 fields × 16 flat-kwarg call sites across
     Atlas/CLI/DataTest/benchmark/tests is a genuinely cross-cutting change; the
     compatibility-shim approach makes it *safe* but it is multi-step and must be
     reviewed (especially the Atlas UI site) before starting. Per the task
     priority, fully delivering tasks 1–2 + the safe parts of 3 and committing
     this plan is preferred over a half-finished risky edit.
