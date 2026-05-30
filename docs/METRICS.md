# VNS Metrics — what we measure, and how to read it

This document explains **every metric the VNS benchmarks report**, in plain
language, for someone who has never seen this project. It also shows how to read
a benchmark result and decide whether a module is producing good output.

If you only remember one thing: **almost everything is built from a single
per-frame number — `error_m`, the distance between where we *really* were and
where the system *thought* we were.** Every other metric is a way of summarizing
many `error_m` values, or of counting how often the system answered at all.

---

## 1. The one core measurement: `error_m`

For each camera frame the benchmark knows two positions:

- **truth** — where the (simulated) aircraft actually was. In simulation we know
  this exactly; that is why we can score the system.
- **estimate** — the latitude/longitude the localization module produced for that
  frame.

```
error_m = great-circle distance(truth, estimate)   # metres
```

It is computed with the haversine formula (`vns/core/geo.py:haversine_m`,
called in `vns/pipeline/frame_matcher.py`). Smaller is better. `error_m = 7` means
the estimate was 7 metres from the true position on that frame.

> ⚠️ Truth comes from the simulator. On real hardware there is no perfect truth,
> so these metrics need a reference (e.g. RTK-GPS log) to be computed. The numbers
> here describe the **simulated** system.

---

## 2. Which module is measured by which metric

The navigation stack has three layers. Today only **low_rate** is benchmarked;
the other two are listed so you know where they will plug in.

| Module | What it does | Measured by |
|--------|--------------|-------------|
| **low_rate** (relocalizer: DINOv3/VLAD + FAISS + LightGlue verify) | absolute "where am I on the map" fix from one camera frame | **all metrics in this doc** — `error_m` + the rates below. This is the `faiss_verify` benchmark. |
| **high_rate** (relative tracker) | frame-to-frame motion (Δ north/east), high frequency | not yet benchmarked; would be measured by drift over a dead-reckoned segment, not absolute `error_m`. |
| **fusion** (owns the final state) | combines low_rate fixes + high_rate motion into one trajectory | not yet wired; would be measured by final fused-trajectory `error_m` and consistency of its reported uncertainty. |

So "is the module producing good output?" today means: **does the low_rate
relocalizer return positions that are close to truth, and does it know when to
stay quiet instead of guessing wrong?**

---

## 3. Every frame has one outcome (the denominators)

Before averaging errors, you must know *which* frames count. Each recorded frame
falls into exactly one bucket:

```
                       total_events  (every recorded frame)
                       /            \
                 skipped             evaluated_frames = total_events - skipped
            (frame not rendered)     /                \
                              accepted_frames          held
                          (module gave a fix)     (module gave NO fix on purpose)
                            /          \
                     good fix       false_lock
                  (error ≤ thr)   (accepted but error > threshold)
```

- **`total_events`** — number of recorded frames.
- **`skipped`** — frames where the camera view could not be rendered (e.g. off the
  map). These are *not* the module's fault, so they are excluded from rates.
- **`evaluated_frames`** = `total_events − skipped`. **This is the denominator for
  all rates.** It is the number of frames the module actually had a fair chance to
  localize.
- **`accepted_frames`** — frames where the module committed to a position.
- **`held`** = `evaluated_frames − accepted_frames` — frames where the module
  *declined* to answer (the verifier rejected every candidate → `held_verifier`).
  Holding is good behaviour when the module is unsure: a "no answer" is far safer
  than a confident wrong answer.
- **`false_locks`** — accepted frames whose `error_m` exceeds
  `false_lock_threshold_m` (default **200 m**). A false lock is the dangerous case:
  the module was *confident but wrong*.

---

## 4. Error metrics (computed over accepted frames)

These summarize the `error_m` values of the frames the module committed to.
(`vns/evaluation/metrics.py:summarize_errors`.)

| Metric | Meaning | Good value (in-band, synthetic) |
|--------|---------|-------------------------------|
| `mean_error_m` | average error | a few metres |
| `cep50_m` | **CEP50** — median error: half of all fixes are *closer* than this | small |
| `cep90_m` | **CEP90** — 90% of fixes are closer than this | the headline number, **≤ 50 m** to pass |
| `cep95_m` | 95% of fixes are closer than this | small |
| `max_error_m` | worst single fix | watch for spikes |
| `under_100m_pct` | % of fixes within 100 m | higher is better |
| `under_300m_pct` | % of fixes within 300 m | higher is better |

**What is CEP?** *Circular Error Probable.* "CEP90 = 12 m" means: draw a circle of
radius 12 m around the true position; 90% of the estimates land inside it. It is
the standard way navigation/targeting systems report accuracy because it answers
"how tight is the cluster of my fixes," not just the average. We lean on **CEP90**
because the average can hide a few bad outliers, while CEP90 says "almost all of
my fixes are at least this good."

> Mean is sensitive to outliers; CEP50/CEP90 are robust percentiles. Prefer the
> percentiles when judging quality.

---

## 5. Rate metrics (computed over `evaluated_frames`)

These describe *how often* the module behaves each way. All three use the explicit
`evaluated_frames` denominator (kept separate from the error counts above).

| Metric | Formula | Reads as |
|--------|---------|----------|
| `held_rate` | `held / evaluated_frames` | how often the module declined to answer |
| `false_lock_rate` | `false_locks / evaluated_frames` | **how often it was confidently wrong** (the key safety number) |
| `false_commit_rate` | `false_locks / accepted_frames` | secondary: *when it does commit*, how often is it wrong |

### Why `false_lock_rate` is the metric to compare, not mean error

The raw and verified runs are **not** scored on the same frames:

- **raw** commits on *every* frame (no verifier) → its errors include the huge
  false-lock distances.
- **verify** commits *selectively* — it drops bad candidates to `held_verifier` →
  its errors are only the frames it chose to trust.

So `mean_error_m` for raw vs verify lives on different denominators and is **not a
fair comparison** (it is reported as an informational delta only). The clean
comparison is **`false_lock_rate`**, because both runs measure it over the same
`evaluated_frames`. A good verifier turns a high raw `false_lock_rate` into a low
one (e.g. raw 1.0 → verify 0.0) without holding everything.

---

## 6. `fps`

`valid_frames / elapsed_seconds` — throughput of the run. Informational; it tells
you speed, not accuracy.

---

## 7. How the `faiss_verify` benchmark grades a route

For **each route** the benchmark flies two passes and emits two cases:

- **`faiss_raw[<route>]`** — FAISS retrieval only (tile-center, no verifier).
  **Informational baseline; always `passed=True`.** Raw being bad (false locks) is
  the *input* the verifier must fix, not a failure.
- **`faiss_verify[<route>]`** — FAISS + LightGlue geometric verify/refine.
  **Graded.** Passes only when *all* of these hold:
  1. `cep90_m ≤ 50` — in-band sanity floor (catches out-of-band / broken runs).
  2. `held_rate ≤ 0.5` — cannot "reject everything" to fake success.
  3. `false_lock_rate ≤ raw.false_lock_rate` — must not be worse than raw.
  4. `evaluated_frames > 0` — must have actually flown.

The whole suite passes only if **every route's verify case passes**
(`BenchmarkSuiteResult.passed = all(case.passed)`; raw cases are always green). The
`sweep-*` routes tile the entire indexed area, so a green suite literally means
"we localize correctly everywhere we flew." See [BENCHMARKS.md](BENCHMARKS.md) for
how to run it.

---

## 8. Reading a result

Run it:

```bash
vns-run-benchmark --suite faiss_verify                 # all routes
vns-run-benchmark --suite faiss_verify --route-file data/benchmarks/faiss_verify/routes/sweep-1.json  # one route, fast
```

Terminal summary (one line per route):

```text
Routes: 11  verify passed: 11/11
Passed (ALL verify cases): True
- sweep-1: verify passed=True cep90=4.200 m false_lock=0.000 (raw 1.000) held=0.000 n=24
- ...
Result JSON: data/benchmarks/faiss_verify/result.json
```

How to read that line: route `sweep-1` was evaluated on 24 frames; after verify,
90% of fixes were within 4.2 m, it never false-locked (raw would have, 100% of the
time), and it never had to hold. That is a healthy route.

The full record is `data/benchmarks/faiss_verify/result.json`:
- `metadata.summary` → `n_routes`, `verify_passed`/`verify_total`, `all_passed`,
  `failed_routes` (which routes failed, if any).
- `metadata.per_route` → each route's `verify_passed`, `verify_cep90_m`,
  `verify_false_lock_rate`, `verify_held_rate`, `raw_false_lock_rate`,
  `evaluated_frames`, and the raw→verify `delta`.
- `cases[]` → the `faiss_raw[...]`/`faiss_verify[...]` cases with full metrics and
  the per-gate `checks`.

### What `passed=True` does and does not prove

- ✅ It proves the low_rate pipeline localizes correctly across the flown area
  *in the controlled setting*.
- ⚠️ It is **optimistic**: the camera frame is cropped from the *same* satellite
  mosaic the verifier matches against (`metadata.camera_realism =
  "synthetic_same_mosaic"`). Real drone imagery (different sensor, season, light,
  angle) will be harder. Treat a green suite as "pipeline correct," not
  "field-ready." The next benchmark layer should add synthetic perturbations, then
  real imagery.

### Quick triage of a failing route

| Symptom | Likely cause |
|---------|--------------|
| `cep90` huge, `false_lock_rate` high | wrong tiles retrieved / out of GSD band (check altitude vs zoom) |
| `held_rate` near 1.0 | verifier rejecting everything (thresholds too strict, or imagery mismatch) |
| `evaluated_frames` ≈ 0 | route off the indexed coverage, or render skipped |

---

## 9. Glossary of every JSON metric key

| Key | Denominator | One-liner |
|-----|-------------|-----------|
| `total_events` | — | recorded frames (flight_metrics name) |
| `total_frames` | — | recorded frames (summarize_errors name; equals `total_events`) |
| `skipped_frames` | — | frames not rendered |
| `evaluated_frames` | — | `total − skipped`; the rate denominator |
| `accepted_frames` | — | frames with a committed fix |
| `held` / `held_frames` | — | frames the module declined |
| `false_locks` | — | accepted frames with `error_m > false_lock_threshold_m` |
| `valid_frames` | — | frames with a usable `error_m` (≈ accepted) |
| `mean_error_m` | accepted | average error |
| `cep50_m` / `cep90_m` / `cep95_m` | accepted | 50/90/95th percentile error |
| `max_error_m` | accepted | worst error |
| `under_100m_pct` / `under_300m_pct` | accepted | % within 100 m / 300 m |
| `held_rate` | evaluated | declined / evaluated |
| `false_lock_rate` | evaluated | confidently-wrong / evaluated **(key comparison)** |
| `false_commit_rate` | accepted | confidently-wrong / committed |
| `false_lock_threshold_m` | — | error above which an accepted fix is a false lock (200 m) |
| `fps` | — | throughput |
