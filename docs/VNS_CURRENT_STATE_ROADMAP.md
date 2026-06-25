# VNS Current State Analysis And Roadmap

Date: 2026-06-23

This report summarizes the current VNS state, the core missing pieces, and a
milestone roadmap with explicit test conditions and metrics. It is based on the
current repo state on branch `feature/datatest`, local docs, benchmark artifacts,
and a fresh full test-suite run.

Companion note: `ROADMAP-claude.md` is the Turkish phase-oriented roadmap. Read
that file as the manager/parallel-work view, and this file as the
acceptance-gate view. The phase numbers are not one-to-one, but the conclusions
should stay aligned.

> #claude: Onaylıyorum — iki doküman artık yakınsadı; çapraz-okudum ve aşağıya noktasal
> #claude notları ekledim. ROADMAP-claude tarafında da senin #codex önerilerini (Faz 1a/1b
> ayrımı, iki-kademeli low_rate imzası, somut belirsizlik kapıları, camera_realism
> düzeltmesi) gövdeye işledim.

## Executive Verdict

VNS is no longer just a loose matcher prototype. The core architecture exists:
`low_rate` relocalization, `high_rate` tracking, `fusion`, scheduler seams,
DataTest automation, Atlas integration, and MAVLink `GPS_INPUT` egress all have
real code and tests.

The system is validated as an offline prototype on trained geography. The main
open project blocker is still not Python wiring; it is localization signal on
unseen geography and real drone-to-satellite domain shift. Fusion can carry the
system when low-rate retrieval top-1 is about 80 percent, but it cannot rescue
P01/P09-like cases where top-1 stays around 27-34 percent.

The safe project stance is:

- Sign off `low_rate + fusion` only as an offline trained-geography prototype.
- Keep `low_rate` generalization, realistic-camera localization, and real
  autopilot injection unsigned.
- Treat fine-zoom verification, data diversity, and calibrated uncertainty as
  the next high-leverage work.

Fresh verification:

- Full suite: `525 passed, 1 skipped, 1 xfailed, 46 warnings` in `175.06s`.
- Targeted architecture/DataTest/MAVLink tests: `56 passed`.
- Targeted high-rate/fusion tests: `33 passed`.
- `python -m vns.cli.run_datatest_check --help` works and exposes the DataTest
  automation surface.

> #claude: Teyit/nüans: `pytest --collect-only` toplam **527 test** veriyor; "525 passed"
> = 525 geçti + 1 skipped + 1 xfailed (toplam 527). Sayı doğru; sadece toplanan/geçen ayrımı.

## System Model

Use these role labels consistently:

| Layer | Role | Current status |
|---|---|---|
| `camera=query` | UAV/drone frame to localize | Supported by synthetic runtime and DataTest real-frame replay. |
| `map=reference` | satellite/ortho tile database | Atlas/ESRI and dataset ortho flows exist; P09 multipart map guard/fix exists. |
| `low_rate` | global absolute relocalization against the map | Built, swappable, strong on trained geography, blocked on unseen geography. |
| `high_rate` | frame-to-frame relative motion between low-rate fixes | Built and tested, but drift/FPS/loss are not signed off as a standalone module. |
| `fusion` | final state owner: predict with high-rate, correct with low-rate | Built and validated on trained geography; inherits low-rate failures on unseen geography. |
| Atlas/DataTest | debug cockpit and reproducible replay/automation | Broadly built; Atlas live UI still needs human/browser verification after RunConfig migration. |
| autopilot egress | MAVLink `GPS_INPUT` output | Transport exists; no position-quality gate yet, so not safe for real injection. |

## Current Evidence Snapshot

### Test And Benchmark Health

The ordinary codebase health is strong. The full suite is green, and the recent
work is covered by targeted tests around `NavigationPipeline`, `RunConfig`,
fine-zoom verify wiring, DataTest automation, high-rate trackers, frame-source
sync, fusion gates, and MAVLink message building.

Controlled benchmark status is also green, but only in the controlled setting:

| Surface | Result | Interpretation |
|---|---:|---|
| `data/benchmarks/faiss_verify/result.json` | 11/11 verify routes passed | Wiring, coordinate math, FAISS+verify loop, JSON reporting work in synthetic same-mosaic conditions. |
| Max verify CEP90 | 5.40 m | Excellent in controlled benchmark. |
| Max verify held_rate | 14.5 percent | Below the 50 percent reject-everything limit. |
| Max verify false_lock_rate | 0.0 | Good controlled safety result. |
| `camera_realism` | `synthetic_same_mosaic` | Not field readiness; query and reference come from the same mosaic. |

Important wording guard: the current `faiss_verify` artifact is a controlled
same-mosaic benchmark, not a cross-domain real-camera proof. Any future
realistic-camera benchmark must emit a distinct artifact and a `camera_realism`
label that proves the query is a real drone frame and the reference is a separate
map/ortho source.

### Low-Rate Retrieval And Model Evidence

Latest compact comparison from DataTest artifacts:

| Model/run | Part | CEP50 | CEP90 | top-1 | top-k in-list | top-k <=500m |
|---|---:|---:|---:|---:|---:|---:|
| B3 low_rate | P01 unseen | 705 m | 2328 m | 29.2% | 81.8% | 92.2% |
| B3 low_rate | P03 trained | 210 m | 342 m | 81.8% | 99.5% | 100% |
| B3 low_rate | P09 unseen | 685 m | 5855 m | 33.9% | 70.3% | 80.7% |
| B4 low_rate | P01 unseen | 917 m | 2764 m | 30.2% | 72.4% | 83.3% |
| B4 low_rate | P03 trained | 207 m | 347 m | 80.2% | 100% | 100% |
| B4 low_rate | P09 unseen | 684 m | 5921 m | 32.8% | 70.8% | 84.4% |
| B5 low_rate | P01 unseen | 739 m | 2342 m | 26.6% | 77.6% | 90.1% |
| B5 low_rate | P03 trained | 212 m | 375 m | 75.5% | 100% | 100% |
| B5 low_rate | P09 unseen | 1000 m | 5932 m | 27.6% | 71.9% | 82.3% |

Interpretation:

- B3 remains the best candidate baseline overall.
- B4 and B5 did not break the unseen-geography top-1 ceiling.
- The correct answer is often somewhere in top-k, especially P01, so reranking
  and verification are still promising.
- AerialVL-only transfer underperformed on UAV-VisLoc in the current artifacts,
  so it should be used as data diversity or pretraining, not blindly promoted as
  the current production model.

> #claude: Bu tablonun asıl gücü top-k sütunları: top-1 ~%30 iken liste-içi P01 ~%82 /
> P09 ~%70 — doğrulanmış reranker (ince-zoom verify) kaldıracının doğrudan gerekçesi. Tek
> ekleme: buradaki CEP'ler **low_rate-tek**; aşağıdaki Fusion Evidence CEP'leri (P03 284 m)
> farklı yüzey. İmza tablolarında hangisinin raporlandığını etiketlemek "fusion regresyon
> mu yaptı?" yanılgısını önler.

### Fusion Evidence

F1b/F1c stride-1 fusion artifacts show a sharp split:

| Run | CEP50 | CEP90 | false_lock | held | Verdict |
|---|---:|---:|---:|---:|---|
| P03 no gate | 284 m | 521 m | 1.9% | 0% | Trained-geography prototype pass. |
| P03 margin gate | 258 m | 484 m | 0.7% | 6.4% | Best trained-geography operating point. |
| P01 no gate | 632 m | 2695 m | 34.1% | 0% | Fails unseen criteria. |
| P01 both gates | 891 m | 3447 m | 15.5% | 56.9% | False-lock improves but held/CEP are unacceptable. |
| P09 no gate | 682 m | 7014 m | 45.5% | 0% | Fails unseen criteria. |
| P09 both gates | 1610 m | 4548 m | 7.3% | 73.2% | Near false-lock target, but held and median explode. |

Interpretation:

- Fusion works when low-rate is good enough.
- Static gates redistribute failure; they do not create retrieval signal.
- Movement/innovation gates need calibrated uncertainty and reacquisition logic
  before they can be trusted.

### Runtime And Architecture State

Built:

- Protocols and measurement dataclasses under `vns/localization`.
- `NavigationPipeline` as a runtime-agnostic composition root.
- `RunConfig` grouped config split from the old flat `TestFlightOptions`.
- Scheduler-owned fusion/high-rate/scheduler seams in runtime.
- Fine-zoom LightGlue verify wiring, default off, with unit tests.
- DataTest automation CLI for camera -> low_rate -> high_rate -> fusion.
- MAVLink `GPS_INPUT` message builder and adapter.

Still open:

- The live low-rate path still goes through procedural `match_frame` so Atlas can
  keep rich overlays (`candidates`, `matcher_debug`, crops, b64 images). The
  pipeline derives `LowRateMeasurement` from that output. Replacing this cleanly
  requires an Atlas event/debug payload schema decision.
- `NavigationPipeline.step()` is the clean target loop, but the live runtime uses
  `step_with_measurements` while it computes low-rate output externally for Atlas
  event/debug compatibility. Also, `vns/pipeline/localization_loop.py` is a legacy
  matcher loop, not the full three-layer runtime stack.
- Atlas UI streaming after RunConfig migration needs browser-level verification.
- `docs/METRICS.md` still contains older wording saying fusion/high-rate are not
  wired; `docs/MODULE_STATUS.md` is the fresher status source.
- CLI defaults are not fully aligned: `DataTestConfig.use_gate` defaults false,
  but `python -m vns.datatest` sets `use_gate=True` unless `--no-gate` is passed.
  The automation CLI uses `--use-gate` opt-in. This should be normalized or at
  least documented as two different entry-point policies.

> #claude: Güçlü mutabakat — gerçek bir ayak-tuzağı. ROADMAP-claude §7'ye üç giriş
> noktasının üç farklı varsayılanını (dataclass False / datatest CLI True / datatest-check
> opt-in) açıkça yazdım; normalize edilmesi tercih edilir.
- "Default low_rate" must be named per entry point. `RunConfig.LowRateConfig`
  still defaults to `matcher="template"`; DataTest defaults to FAISS/DINOv3-style
  retrieval; the F-series signed numbers use the B3-FT/Game4Loc checkpoint.

## Core Missing Pieces

### 1. Unseen-Geography Retrieval Quality

This is the binding constraint. Current unseen top-1 stays around 27-34 percent;
usable fusion needs about 50-60 percent. Until this moves, the rest of the stack
can be architecturally clean but still not field useful.

### 2. Real Drone-To-Satellite Domain Shift

The controlled benchmark is green because query and reference are same-mosaic.
Real drone photos versus satellite/ortho imagery still fail or get over-held.
This is a research problem, not just a gate bug.

### 3. Verification And Gate Calibration

LightGlue verification on coarse rendered crops can hold nearly everything in
cross-domain runs. Fine-zoom verify is built but not yet GPU-benchmarked. Margin
and motion gates have evidence, but are insufficient on unseen parts.

### 4. Uncertainty Quality

Fusion gates need calibrated `uncertainty_m` and covariance. Without calibrated
uncertainty, innovation gates can reject good fixes after drift or accept bad
fixes during high-held regimes.

### 5. High-Rate Standalone Characterization

High-rate implementations exist, but current route comparison artifacts show
large drift fractions. The module needs standalone drift/loss/latency sign-off
before it can be trusted to coast for long gaps.

### 6. Runtime Low-Rate Path Unification

The clean `LowRateRelocalizerProtocol.localize()` path is not yet the only live
runtime path because Atlas debug overlays depend on the rich procedural
`FrameMatchOutput`. This is an architecture debt and schema-design task.

### 7. Autopilot Safety Gate

`GPS_INPUT` transport exists, but `_inject_autopilot` sends any event with
`estimated_position`. There is no final position-quality gate based on status,
uncertainty, false-lock risk, held/coast status, or route context. Also,
`status_to_fix_type()` currently treats `"held"` as a 3D fix. That may be
reasonable for some "held with prior fused estimate" semantics, but it is too
ambiguous for real autopilot injection without an explicit safety policy.

### 8. Closed-Loop SITL Evidence

SITL send tests exist, but a reproducible VNS -> SITL closed-loop acceptance test
is not part of the ordinary suite.

### 9. Documentation Drift

The docs are better than most prototypes, but they are not all synchronized.
`docs/MODULE_STATUS.md` should be the status source until `docs/METRICS.md` and
other older docs are refreshed.

## Roadmap

The roadmap is ordered to reduce risk before chasing new model work too far. The
first milestones lock contracts and measurement hygiene. The middle milestones
attack retrieval and verification. The final milestones move toward operational
and field readiness.

## Relationship To ROADMAP-claude Phases

`ROADMAP-claude.md` usefully groups the same work into broader phases and makes
parallelization explicit. This document keeps finer acceptance gates. The mapping
is:

| Claude phase | This roadmap | Meaning |
|---|---|---|
| Faz 0 - Mimari konsolidasyon | M0 + M1 + part of M7 | Freeze contracts, unify runtime path, verify Atlas stream. |
| Faz 1 - low_rate genelleme | M2 + M3 | Fine-zoom verify A/B plus data/model retrieval generalization. |
| Faz 2 - high_rate karakterizasyon | M5 | Standalone drift/loss/latency sign-off. |
| Faz 3 - fusion sağlamlaştırma | M4 + M6 | Calibrated uncertainty, gates, reacquisition, integrated offline nav. |
| Faz 4 - otopilot egress | M8 | Quality-gated `GPS_INPUT`. |
| Faz 5 - SITL kapalı-döngü | M8 | Reproducible VNS -> SITL closed loop. |
| Faz 6 - gerçekçi kamera benchmark | M9 plus M3 acceptance | Real drone query against separate map reference. |
| Faz 7 - validation/scoring modules | M4 + M9 follow-up | Confidence, verification, filtering ablations. |

Parallel work recommendation:

- Run M0/M1, M2/M3, and M5 in parallel if separate agents/worktrees are
  available.
- Keep M8 preparation limited to transport tests and policy design until M4/M6
  produce quality-gated fused states.
- Treat `vns/runtime/test_flight.py` and Atlas event schema as merge hotspots.

> #claude: Eşleme ve paralel-iş önerisi benimkiyle yakınsıyor — onaylıyorum. Tek nüans:
> M0'ın *sözleşme-dondurma* parçası model işinden önce gelsin, ama *runtime-birleştirme*
> (M1) M2/M3 ile paralel yürüyebilir; M2 fine-zoom A/B'yi M1 bitene kadar bekletmeye gerek
> yok.

Effort and risk view:

| Work | Rough effort | Risk |
|---|---:|---|
| M0/M1 contract and path unification | M | Schema/regression risk, mostly engineering. |
| M2 fine-zoom verify A/B | S-M | GPU/runtime cost; fastest architecture answer. |
| M3 retrieval generalization | L | Main research risk; may not reach 50-60% unseen top-1. |
| M5 high-rate characterization | M | Measurement work; likely bounded engineering. |
| M4/M6 fusion sign-off | M | Depends on retrieval and uncertainty quality. |
| M8 SITL/autopilot safety | M | Safety policy and closed-loop integration risk. |
| M9 field readiness | L | Requires external truth and representative flights. |

B-plan if M3 does not lift unseen top-1:

- Try a stronger cross-domain backbone/fine-tune path.
- Narrow the operational claim to trained or pre-surveyed geographies.
- Reframe VNS as GPS-support / integrity-monitoring rather than standalone
  GPS-denied navigation until real-camera metrics improve.

## Milestone M0 - Evidence And Contract Freeze

Goal: make the current working state reproducible and protect the Atlas/benchmark
event contract before deeper refactors.

Scope:

- Capture a golden event-stream oracle for `faiss + lightglue_verify` with at
  least one accepted and one held frame.
- Freeze the `TestFlightEvent.to_dict()` key set.
- Record entry-point defaults for `vns.datatest`, `vns-run-datatest-check`,
  Atlas DataTest, and `vns-run-test-flight`.
- Refresh status docs so they do not contradict module state.

Test conditions:

- Run full `pytest -q`.
- Run `vns-run-benchmark --suite golden`.
- Run a small `faiss_verify` route or compare existing result JSON if data is
  unchanged.
- Run `python -m vns.cli.run_datatest_check --help`.
- Run a DataTest smoke on sample data if available.

Required metrics and pass conditions:

| Metric | Pass condition |
|---|---|
| Unit/integration suite | No new failures; current baseline is 525 passed, 1 skipped, 1 xfailed. |
| Event schema | No key removal or incompatible type change. Additive optional fields only. |
| Golden event oracle | Candidate count, estimate, `matcher_debug`, status, `error_m`, and overlay fields unchanged unless explicitly approved. |
| CLI default matrix | Gate/default behavior documented for every entry point. |

Exit decision: proceed only when the event contract is frozen and the default
matrix is explicit.

## Milestone M1 - Runtime Low-Rate Path Unification

Goal: make `LowRateRelocalizerProtocol.localize()` the single live low-rate path
without losing Atlas overlays.

Scope:

- Add a debug payload channel to the low-rate measurement or pipeline result.
- Rebuild today's rich `FrameMatchOutput` shape from the protocol result.
- Preserve candidates, verify checks, refined lat/lon, crop bounds, and b64 debug
  assets.
- Ensure model/extractor/index objects are cached once per run, not rebuilt per
  frame.

Test conditions:

- Same route before/after with `faiss + lightglue_verify`, including accepted
  and held frames.
- Atlas route stream in browser/headless browser.
- Full pytest.
- DataTest low_rate and fusion modes.

Required metrics and pass conditions:

| Metric | Pass condition |
|---|---|
| `localize()` calls | Exactly one low-rate protocol call per low-rate frame. |
| Event oracle diff | No behavioral diff except approved additive debug fields. |
| Candidate overlay parity | Same raw top-k candidate locations and verify table on accepted and held frames. |
| Metrics parity | CEP50/CEP90/held/false-lock unchanged within floating tolerance. |
| Test suite | Full suite green. |

Exit decision: `match_frame` no longer owns the main low-rate runtime path.

## Milestone M2 - Fine-Zoom Verify A/B Validation

Goal: determine whether the built fine-zoom LightGlue verifier is a real
cross-domain gate, not just good plumbing.

Scope:

- Validate on `dataset_ortho` first, where full-res ortho exists.
- Run both low-rate every-frame and full fusion paths.
- Compare coarse verify versus fine-zoom verify with only one knob changed.
- Start with P03 trained and P01/P09 unseen.

Test conditions:

- Baseline: `lightglue_verify=True`, `verify_fine_zoom=False`.
- Treatment: same run plus `verify_fine_zoom=True`.
- Same model checkpoint, same top-k, same zoom, same sequence, same max frames.
- GPU run preferred because LightGlue cost matters.

Required metrics:

| Metric | Why |
|---|---|
| `held_rate` | Fine-zoom must not reject everything. |
| `false_lock_rate` | Main safety metric; compare over evaluated frames. |
| `false_commit_rate` | How risky accepted fixes are. |
| CEP50/CEP90 | Accuracy of accepted/fused estimates. |
| Accepted frame count | Catch fake success via holding. |
| Inlier count / verify score / homography quality | Determine whether fine texture actually helps. |
| Latency per frame | Decide if this can run online or only as debug/offline. |

Pass conditions:

| Dataset | Pass condition |
|---|---|
| P03 trained | CEP50 <= 300 m, false_lock <= 2%, held_rate <= 15%, no regression versus current margin-gated P03. |
| P01/P09 unseen experimental pass | False-lock reduced by at least 50% versus coarse verify while CEP50 does not worsen by more than 20% and held_rate stays below 50%. |
| P01/P09 promotion pass | false_lock < 5%, CEP50 < 500 m, held_rate < 35%. |

Exit decision: if M2 passes promotion criteria, move verify into the main fusion
candidate. If it only passes experimental criteria, keep it as a research lever.
If it holds everything or destroys latency, prioritize M3 data/model work.

Sign-off nuance: one unseen part passing is a candidate promotion, not global
low-rate sign-off. General sign-off requires P01 and P09 to pass together.

## Milestone M3 - Retrieval Generalization Program

Goal: lift unseen-geography top-1 from around 30 percent to at least 50 percent,
without damaging P03 trained performance.

Scope:

- Keep B3 as candidate baseline.
- Add date-mismatched training pairs and controlled AerialVL mixing.
- Use balanced part sampling.
- Preserve P01/P09 as holdout and add a reverse-fold check
  (`train=P01+P09`, `test=P03+P04`) to separate split bias from model weakness.
- Evaluate top-k reranking candidates, not only top-1 descriptor output.

Test conditions:

- Same DataTest protocol for B3 baseline and every new model.
- P03 trained, P01 unseen, P09 unseen required.
- At least one reverse-fold ablation.
- Fixed P09 mosaic only; old broken-map P09 rows are excluded.

Required metrics:

| Metric | Target |
|---|---|
| unseen top-1 | >= 50%; stretch >= 60%. |
| unseen top-k in-list | >= 85% on P01 and P09. |
| top-k geo recall <=500m | >= 90%. |
| CEP50 unseen | <= 500 m before fusion, or clearly moving toward it. |
| CEP90 unseen | Downward trend; no multi-km tail accepted as success. |
| P03 regression | CEP50 <= 300 m and top-1 >= 75%. |
| Per-part table | Required; no single averaged score can hide P09. |

Pass conditions:

- A model can replace B3 only if it improves P01/P09 without materially
  regressing P03.
- A model that improves top-k but not top-1 becomes a reranking/verification
  candidate, not the production low-rate model.
- A model that passes only one unseen part is a research candidate. A general
  low-rate model must pass both P01 and P09, plus the reverse-fold sanity check.

Exit decision: promote model only when unseen top-1 crosses the fusion viability
threshold or when top-k quality is high enough for a verified reranker to close
the gap.

> #claude: Reverse-fold (`train=P01+P09, test=P03+P04`) bu roadmap'in en iyi tek test
> fikri — "split yanlılığı mı, model zayıflığı mı?" ayrımını kesin yapıyor. Faz 1 test
> koşullarıma aynen aldım.

## Milestone M4 - Calibrated Uncertainty And Fusion Gate

Goal: make fusion decisions based on calibrated uncertainty, not fixed heuristics
or fragile confidence margins.

Scope:

- Populate `uncertainty_m` and covariance for low-rate candidates.
- Calibrate uncertainty against actual error.
- Make innovation gates use `k * sigma`.
- Define reacquisition behavior after consecutive rejected fixes.
- Clarify statuses: `accepted`, `held_low_rate`, `rejected_outlier`,
  `coast_predicted`, `lost`.

Test conditions:

- Synthetic same-mosaic routes for sanity.
- DataTest P03/P01/P09 with B3 baseline.
- Injected outlier test: tight-uncertainty bad fix must be rejected.
- Drift/reacquisition test: after K rejects, good fix can reacquire without
  admitting arbitrary bad fixes.

Required metrics:

| Metric | Target |
|---|---|
| finite positive sigma | 100% of accepted low-rate fixes. |
| `mean_z2` | 1.5 to 2.5 in controlled setting. |
| coverage@90 | within about 10 percentage points of 90%. |
| Spearman(sigma, error) | > 0.3 where dataset has enough signal. |
| false_lock_rate | < 5% for sign-off datasets. |
| held_rate | below 35-50% depending on dataset tier; cannot pass by holding everything. |
| jump95 | < 1 km for integrated fusion sign-off. |

Pass conditions:

- P03 remains at or better than current margin-gated operating point.
- P01/P09 are not signed off until false-lock and CEP targets both pass.

Exit decision: calibrated uncertainty becomes mandatory for autopilot egress.

> #claude: Somut kapılar (mean_z2 1,5–2,5, coverage@90, Spearman>0,3, jump95<1km) tam
> isabet. Okuyucu için: `mean_z2` = NEES (normalized estimation error squared). Bu kapıları
> Faz 3 tablomma ekledim.

## Milestone M5 - High-Rate Standalone Sign-Off

Goal: decide whether the current high-rate tracker can coast between low-rate
fixes, and for how long.

Scope:

- Benchmark `VisualFrameTracker` and `LightGlueFrameTracker` separately.
- Vary route shape, speed, altitude, FOV, turn rate, texture, and frame interval.
- Measure drift as a relative-motion module, not only final fused error.

Test conditions:

- Synthetic controlled route with known motion.
- DataTest route replay with real frames where possible.
- Dropout segments between low-rate fixes: 1s, 2s, 5s, 10s.
- Backend comparison with patch and LightGlue variants.

Required metrics:

| Metric | Target for sign-off |
|---|---|
| accepted/update rate | >= 90% on controlled routes. |
| loss rate | <= 10% controlled, characterized on real replay. |
| drift fraction over low-rate interval | <= 15% for 5s coast; stretch <= 10%. |
| drift m/s or m/min | Reported per route; threshold derived from low-rate cadence. |
| axis correlation | North/east correlation positive and stable. |
| mean update latency | <= 20 ms for online target, or documented as offline-only. |

Pass conditions:

- The tracker can be assigned a maximum safe coast duration.
- Fusion scheduler uses that duration and uncertainty growth, not a hand-wave.

Exit decision: high-rate is enabled by default only after drift limits are known.

## Milestone M6 - Integrated Offline Navigation Sign-Off

Goal: produce a reproducible offline VNS result that combines high-rate,
low-rate, fusion, scheduler, and selected verification/model choices.

Scope:

- Run full DataTest automation: camera -> low_rate -> high_rate -> fusion.
- Compare low-rate every frame versus scheduled low-rate every N frames.
- Include trained and unseen parts.
- Report raw low-rate and fused state side-by-side.

Test conditions:

- P03 trained: required.
- P01 and P09 unseen: required.
- At least one synthetic same-mosaic benchmark remains green.
- Run with current production candidate and one challenger.

Required metrics:

| Metric | Trained pass | Unseen pass |
|---|---:|---:|
| CEP50 | <= 300 m | <= 500 m |
| CEP90 | <= 600 m | <= 1500 m initially, tighten later |
| false_lock_rate | <= 2% | < 5% |
| held_rate | <= 15% | <= 35% |
| jump95 | < 1 km | < 1 km |
| low-rate run ratio | close to configured 1/N plus triggers | close to configured 1/N plus triggers |
| FPS / wall time | no worse than baseline by >25% unless justified | same |

Pass conditions:

- The same artifact format reports all metrics.
- P03 pass alone is a prototype milestone, not global sign-off.
- Global sign-off requires P01/P09 to pass too.

Exit decision: only after this milestone should VNS be described as an offline
navigation stack rather than a set of validated modules.

## Milestone M7 - Atlas And Operator Workflow Sign-Off

Goal: make the debug cockpit a trustworthy validation surface, not a manual demo.

Scope:

- Verify Atlas route streaming after RunConfig migration.
- Add headless browser smoke for DataTest/test-flight page if practical.
- Surface per-mode DataTest automation report in Atlas.
- Preserve candidate overlays, verify table, fused/raw state, scheduler reason,
  and uncertainty.

Test conditions:

- Launch Atlas.
- Draw/load route.
- Run low_rate, high_rate, and fusion modes.
- Run DataTest automation from the backend path and inspect report.
- Exercise held and accepted frames.

Required metrics:

| Metric | Pass condition |
|---|---|
| JS console errors | None during route stream. |
| Event stream | One event per frame; no dropped websocket bursts under nominal route. |
| Overlay parity | Candidate, footprint, crop, and match-viz remain present where expected. |
| Report link/output | JSON report path exists and contains per-mode CEP/held/pass. |
| UI latency | No user-visible stall beyond accepted model load/first-run costs. |

Pass conditions:

- Atlas can be used to reproduce a failed DataTest run without reading raw JSON.
- Automated browser smoke catches schema breaks.

Exit decision: Atlas becomes an official validation interface.

## Milestone M8 - Safe SITL And Autopilot Egress

Goal: prove VNS can send only quality-gated position estimates into SITL before
any real autopilot use.

Scope:

- Add an explicit position-quality gate before `_inject_autopilot`.
- Define which statuses produce `GPS_INPUT` fix types.
- Do not send/coerce `held`, `rejected_outlier`, `coast_predicted`, or high-sigma
  states as usable GPS unless explicitly allowed by policy.
- Add a VNS -> ArduPlane SITL closed-loop test.

Test conditions:

- Unit tests for every status/fix_type mapping.
- Adapter send tests for accepted, held, rejected, coasted, high-uncertainty.
- SITL consumes `GPS_INPUT` in a reproducible script.
- Bad localization run must not inject usable GPS.

Required metrics:

| Metric | Pass condition |
|---|---|
| send eligibility | Only `accepted/corrected` states below uncertainty threshold are sent as usable fixes. |
| `horiz_accuracy` | Derived from calibrated uncertainty or explicit error estimate. |
| no-fix behavior | Unsafe statuses map to no-fix or no-send. |
| SITL duration | >= 5 minutes stable dry-run before hardware consideration. |
| autopilot innovation/log health | No repeated GPS jumps or mode instability in SITL logs. |

Pass conditions:

- A disconnected adapter remains a safe no-op.
- A connected adapter cannot inject an estimate that fails the quality gate.

Exit decision: only after this milestone can autopilot injection move from
transport prototype to operational candidate.

> #claude: Bu milestone'un ilk somut işi `status_to_fix_type`'ın `held`i 3D fix (=3)
> sayması bug'ını düzeltmek olmalı (madde #7'de de işaret etmişsin) — aksi halde "held"
> otopilota geçerli sabit gibi gider. Faz 4 tablomma bunu açık güvenlik kapısı olarak ekledim.

## Milestone M9 - Field Readiness With External Truth

Goal: validate against real flight data with independent truth and a separate map
reference.

Scope:

- Use RTK-GPS or another independent truth source for scoring.
- Use real drone imagery as query and separate satellite/ortho as reference.
- Start passive: log-only, no autopilot injection.
- Move to assisted/SITL/HIL only after passive metrics pass.

Test conditions:

- Multiple flights, altitudes, headings, lighting/season conditions.
- At least one route overlapping trained-like geography and one unseen area.
- No same-mosaic synthetic shortcut for final scoring.

Required metrics:

| Metric | Initial passive target | Operational target |
|---|---:|---:|
| CEP50 | <= 100 m exploratory | <= 50 m or mission-specific |
| CEP90 | <= 250 m exploratory | <= 100 m or mission-specific |
| false_lock_rate | < 5% | < 1-2% |
| held_rate | Characterized, not hidden | Mission-dependent |
| reacquisition time | Reported after loss | Mission-dependent cap |
| end-to-end latency | Reported | Must fit control-loop budget |

Pass conditions:

- Passive logs pass before any autopilot egress.
- Field claims are tied to independent truth, not visual inspection.

Exit decision: VNS can be called field-ready only after M9 operational targets
pass under representative conditions.

## Recommended Next 3 Actions

1. Complete M0/M1 contract and path-unification work before changing model
   behavior. The Atlas event schema is the fragile seam.
2. Run M2 fine-zoom verify A/B on GPU for P03/P01/P09 using `dataset_ortho`.
   This is the fastest way to know whether the built architecture lever has real
   value.
3. Start M3 retrieval generalization in parallel only after B3/B4/B5 baselines
   are frozen as the comparison table. Treat top-1 >= 50 percent on unseen
   geography as the headline gate.
