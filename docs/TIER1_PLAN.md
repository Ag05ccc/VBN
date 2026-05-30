# Tier-1 Plan — Complete the low_rate module architecture

Goal: turn the validated-but-loose low_rate prototype into the **real 3-layer
structure** (relocalizer → uncertainty → fusion → scheduler) BEFORE chasing
real-camera realism. Code-grounded; no implementation yet — review first.

**Hard constraint across every phase:** the Atlas GUI + benchmark must keep
working. The contract surface is the Python event dict (`events.py
TestFlightEvent.to_dict`). Phase 0 captures a **golden event-stream oracle**;
every later phase diffs against it (candidate tiles, verify checks table on
accepted AND held frames, matcher_debug crop/match-viz, estimated_position,
error_m, event.zoom, gate_radius_m).

## Recommended order
1. **Path unification** (foundational) — one real path through `relocalizer.localize()`.
2. **Uncertainty** (precedes fusion) — per-fix sigma_m + covariance, calibrated.
3. **Fusion** (depends on uncertainty) — fused state owns the estimate; outlier gate.
4. **Scheduler** (couples with fusion) — run the expensive relocalizer at low rate.

---

## Phase 0 — Decision gate + contract freeze (NO code)
**Goal:** lock the field-level contract each consumer reads and answer the forking
decisions before touching code.
- Enumerate every dict key the GUI/benchmark read (best-dict: keypoints, crop
  bounds, refined lat/lon; candidate dict; debug verify checks). Source:
  `test_flight.py:364-465`, `events.py:25-43`, `frame_matcher.py:372-419`.
- Capture a **golden event-stream JSON** (faiss + `--lightglue-verify`, ≥1 route,
  accepted AND held frames) — the regression oracle for phases 1-4.
- Record the `to_dict` key set as the byte-for-byte target (additions only as
  optional defaulted fields).
- Resolve the USER decisions below.

## Phase 1 — Path unification (foundational)
**Goal:** `DescriptorFaissRelocalizer.localize() → LowRateMeasurement` is the
single live path; a thin pipeline adapter rebuilds today's `FrameMatchOutput`
dict shape. No GUI/event-schema change.
- Cache ONE relocalizer on `MatcherBundle` (models load once, not per frame).
- Thread raw FAISS top-K through `LocalizerDebugInfo.details['retrieval_matches']`
  so Atlas candidate markers still show raw top-K.
- `_match_result_from_measurement()` reuses existing `_refined_match_from_candidate`
  to rebuild the rich best-dict; emit debug on held/rejected frames too.
- Preserve spatial gate behavior pipeline-side; strip non-JSON `lightglue_match`
  numpy before any serialization.
- **Acceptance:** Atlas flight shows IDENTICAL candidate tiles + verify table
  (accepted+held) before/after; matcher_debug crop/match-viz + refined
  estimated_position unchanged; `localize()` called once/frame; existing tests
  pass with no assertion relaxed; `to_dict` key set unchanged.
- **Risk:** top_k divergence (relocalizer default 10 vs live 5) or dropping raw
  top-K silently changes the candidate layer → pass `options.top_k` explicitly,
  diff against the golden oracle.

## Phase 2 — Per-fix uncertainty (precedes fusion)
**Goal:** produce a **calibrated** `sigma_m` + 2×2 covariance from geometric
evidence, populate `AbsolutePositionCandidate.uncertainty_m` /
`LowRateMeasurement.uncertainty_m+covariance`, and prove it tracks actual error.
- New pure `vns/localization/low_rate/uncertainty.py`:
  `predict_position_uncertainty(match, mosaic_gsd_m) -> (sigma_m, covariance)`.
  Phase-1 form is residual-free: `sigma_px = base_px * sqrt(k/max(n_inliers,1))`,
  back-convert to metres with `mosaic_gsd_m / gsd_scale`; clamp
  [floor≈gsd, ceiling<search_radius]. Isotropic first.
- Optionally expose homography reprojection RMS + keypoint spread as ADDITIVE
  scalar keys (never the numpy H).
- Inject at `lightglue_verifier._verified_candidate`; set measurement uncertainty
  in the relocalizer; surface predicted sigma into the event/record for validation.
- New `vns/evaluation/calibration.py` wired into `flight_compare` per_route:
  `mean_z2 = mean((error/sigma)^2)` (2D target ~2.0), coverage@50/90/95,
  `Spearman(sigma, error)`, reliability scatter.
- **Acceptance:** uncertainty finite/positive on accepted frames, monotonic in
  evidence (unit-tested); on ≥1 route `mean_z2 ∈ [1.5,2.5]` AND
  `Spearman > ~0.3` AND coverage@90 within ~10pp; covariance JSON-safe; verify
  gates still pass.
- **Risk:** sim optimism — same-mosaic crops give low error variance → weak
  signal-to-error coupling; document as dataset-conditional, ship isotropic first.

## Phase 3 — Route low-rate through fusion (depends on uncertainty)
**Goal:** `SimpleFusionEstimator` owns the final state that becomes the
GUI/benchmark estimate, with an **uncertainty-driven innovation gate** that
rejects outliers. Behind a `use_fusion` flag (default OFF) for raw-vs-fused A/B.
- Per-frame adapter: accepted → `AbsolutePositionCandidate` (with Phase-2
  uncertainty); held/skipped → non-accepted so fusion holds.
- Per-frame `HighRateMeasurement` from sim velocity (`vel*dt`, heading delta);
  isolated behind a protocol so a real high_rate tracker can replace it later.
- ONE fusion estimator across the loop, seeded from first state: per frame
  `predict(high_rate)` then `correct(low_rate)`; thread the SAME estimator
  through BOTH `test_flight.iter_events` AND `localization_loop`.
- Report fused state as `estimated_position`; recompute `error_m =
  haversine(true, fused)`. Candidates/footprint/matcher_debug stay raw.
- Innovation gate in `correct()`: reject when `haversine(prior, candidate) >
  k * effective_uncertainty`.
- **Acceptance:** flag OFF → byte-identical to today; flag ON → fused trajectory
  error ≤ raw verify error; a single injected 135 m outlier with tight
  uncertainty is **rejected** (stays near prior); existing fusion tests pass.
- **Risk:** two divergent loops (GUI vs headless) — thread fusion through both in
  one change; `error_m` meaning shifts (best-vs-truth → fused-vs-truth) → keep
  the A/B flag and document.

## Phase 4 — Low-rate scheduler (couples with fusion)
**Goal:** gate the expensive FAISS+LightGlue relocalizer behind a pure
`should_run` policy (every-N + start/uncertainty/loss triggers); coast on fusion
dead-reckoning between fixes; keep the one-event-per-frame Atlas contract.
Default every-frame (`low_rate_every_n=1`) → pure opt-in.
- `vns/localization/scheduler.py`: `LowRateScheduleOptions` +
  `should_run(frame, t, fused_state, last_status) -> (bool, reason)` (pure,
  no torch/IO) + `mark_ran()`.
- Coast via `fusion.predict`; extend `predict` to **inflate uncertainty during
  coasting** so the uncertainty trigger can actually fire.
- Wire into `iter_events`: if `should_run` False, skip the matcher and synthesize
  a `coast_predicted` FrameMatchOutput from fused state; still yield one event/frame.
- Classify `coast_predicted` as its own metric category (don't distort CEP/held).
- CLI flags (`--low-rate-every-n`, triggers); defaults reproduce every-frame.
- **Acceptance:** low-rate runs ~1/N + triggers; every frame still yields one
  event with non-null estimate on coast frames; runtime faster at N=5 vs N=1;
  localization still converges; track-loss forces an immediate fix; defaults
  reproduce current behavior.
- **Risk:** uncertainty trigger has no driver unless `predict` inflates
  uncertainty; first-fix bootstrap → `run_at_start` forces frame-0 relocalization.

---

## Cross-cutting risks (apply to all phases)
1. **GUI/benchmark contract** — diff every phase against the Phase-0 golden oracle
   (b64 blobs by presence+shape, not bytes).
2. **No numpy in JSON** — `lightglue_match`, homography H, raw covariance must be
   stripped before serialization; emit only plain-float scalars/tuples.
3. **Additive-only schema** — all new fields optional, defaulted, read via `.get()`.
4. **Two loops** — thread fusion+scheduler through both `iter_events` and
   `localization_loop`, or formally declare one legacy.
5. **Status-string taxonomy** — new statuses (`rejected_outlier`,
   `coast_predicted`, `held_low_rate`) must be mapped into skipped/held/valid or
   CEP/false-lock counts silently shift.
6. **Sim-only optimism compounds** — calibrated uncertainty, fused gains, coast
   quality all look better than real flights; label dataset-conditional.

## Decisions for the user (Phase 0 gate)
| # | Decision | Recommended default |
|---|----------|---------------------|
| 1 | `use_fusion` + `error_m` semantics | Permanent A/B flag, default **OFF**; report raw AND fused side-by-side |
| 2 | Held-frame position | **None** (preserve today's held metrics); coast frames get a distinct status |
| 3 | Uncertainty shape | **Isotropic** scalar sigma first; defer anisotropic; keep confidence heuristic independent |
| 4 | 135 m outlier gate | Derive as **k·sigma** (k≈3) once uncertainty exists, not a fixed metre value |
| 5 | Fusion scope | **faiss+verify path only** first (template/patch/lightglue later) |
| 6 | Scheduler default | `low_rate_every_n=1` (no behavior change) until tuned; `coast_predicted` = new metric category |
| 7 | Uncertainty trigger driver | Extend `fusion.predict` to inflate uncertainty during coasting |
| 8 | Legacy loop | Thread both loops; centralize new behavior in `iter_events` |
