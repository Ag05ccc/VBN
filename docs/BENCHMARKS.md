# VBN Benchmarks

The first benchmark suite is intentionally simple. It does not try to model a
real camera. It proves that the VBN module can localize when the camera frame
and the map come from the same image source.

## Golden Controlled Suite

Run:

```bash
vns-run-benchmark --suite golden
```

Output:

```text
data/benchmarks/golden/fixture/
data/benchmarks/golden/result.json
```

Render a visual HTML report:

```bash
vns-view-benchmark data/benchmarks/golden/result.json
```

This writes:

```text
data/benchmarks/golden/result.html
```

You can also serve it locally:

```bash
vns-view-benchmark data/benchmarks/golden/result.json --serve
```

Cases:

- `exact_tile`: query one generated tile against the generated mosaic
- `crop_from_mosaic`: query a known raw crop against the generated mosaic
- `short_route_template`: render a short route from the mosaic and localize it

The suite uses `TemplateMatcher`, not DINO/FAISS. This is deliberate: it checks
pipeline correctness before model performance.

## Flight Compare Suite (`faiss_verify`)

A flight-level benchmark that, **for every route in a route set**, drives the
real `TestFlightRunner` twice and compares **raw FAISS retrieval** against
**FAISS + LightGlue verify** (geometric reject + sub-tile refinement).

```bash
vns-run-benchmark --suite faiss_verify                       # all routes in routes/
vns-run-benchmark --suite faiss_verify --route-file <one.json>  # quick: a single route
```

Output:

```text
data/benchmarks/faiss_verify/result.json
```

Locked scenario (defaults): dataset `eskisehir_z15_dinov3_vlad`, route set
`data/benchmarks/faiss_verify/routes/*.json`, altitude 2400 ft (z15 GSD band),
FOV 60, top-k 10, `no_gate`. The route set is: the `sweep-*` whole-area coverage
routes, **produced by `routes/generate_routes.py`** (deterministic; re-running
reproduces them), plus `sivri1.json`, a separately **hand-frozen** real route
that the generator does not emit. All are frozen for reproducibility.

### Cases: two per route, only the verify ones are graded

For each route `R` the suite emits `faiss_raw[R]` and `faiss_verify[R]`:

- `faiss_raw[R]` — **informational baseline**, `passed=True` always. Raw being bad
  (false locks) is the expected input, not a failure.
- `faiss_verify[R]` — **graded**. Passes only when all hold:
  1. `cep90_m <= 50` (in-band sanity floor),
  2. `held_rate <= 0.5` (must not "reject everything" to fake success),
  3. `false_lock_rate <= raw.false_lock_rate` (must not be worse than raw).

`BenchmarkSuiteResult.passed = all(case.passed)`, so the suite is green only when
**every** route's verify case passes. With the `sweep-*` coverage routes tiling
the whole AOI, a green suite means "we can localize anywhere we flew."
`metadata.summary` reports `n_routes`, `verify_passed/verify_total`, and
`failed_routes`; `metadata.per_route` holds each route's cep90 / false_lock / held.

### Metrics and denominators

Rates use an explicit `evaluated_frames` denominator, kept separate from
`summarize_errors` counts:

```text
total_events     = len(events)
skipped          = render-skipped frames
evaluated_frames = total_events - skipped
held_rate        = held        / evaluated_frames
false_lock_rate  = false_locks / evaluated_frames   # false_locks = accepted & error_m > threshold
false_commit_rate= false_locks / accepted_frames    # secondary: "when it commits, how often wrong"
```

Note: raw commits on every frame while verify commits selectively (it drops
false locks to `held_verifier`). So `mean_error_m` lives on different
denominators across the two configs and is reported as an **informational delta
only** — the clean comparison is `false_lock_rate` (same denominator for both).

The numbers are optimistic: camera frames are cropped from the same mosaic the
verifier matches against (`camera_realism: synthetic_same_mosaic`).

The real run needs the DINOv3/VLAD index + GPU, so its test is guarded — set
`VNS_FLIGHT_BENCHMARK=1` to run `test_faiss_verify_flight_benchmark_real` (it
flies a single `sweep-1` route to stay bounded). Note: running the full route set
is heavy (each route = 2 flights); DINOv3 + LightGlue run on GPU while the small
FAISS flat index search runs on CPU (faiss-cpu build) — not a bottleneck at this
tile count.

## Reading Results

The JSON result records:

- pass/fail per case
- total/valid/skipped/held frames
- mean error
- CEP50/CEP90/CEP95
- max error
- FPS
- per-case records

## Current Meaning

If this benchmark fails, the basic VBN wiring is broken.

If this benchmark passes, it does not prove real-world readiness. It only proves
the controlled simple-world pipeline works. The next benchmark layer should add
synthetic perturbations before using external replay datasets or heavy simulators.
