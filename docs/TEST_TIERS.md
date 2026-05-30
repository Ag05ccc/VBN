# VBN Test Tiers

The project uses test tiers so we can grow validation without making every edit slow.
Markers are available in `pyproject.toml`; existing tests can be tagged into
these tiers incrementally as the suite grows.

## Tier 0: Compile And Imports

Purpose: catch broken Python files and import errors.

```bash
.venv/bin/python -m compileall -q vns scripts tests Atlas/atlas Atlas/scripts Atlas/tests
.venv/bin/python -m pytest tests/test_cli_smoke.py -q
```

## Tier 1: Unit

Purpose: test one small function or class.

Examples:

- geo math
- tile coordinate math
- config/profile loading
- metrics summaries
- route builders

Run:

```bash
.venv/bin/python -m pytest -m unit -q
```

## Tier 2: Integration

Purpose: test multiple modules together without real model/runtime cost.

Examples:

- dataset inspection
- dry-run dataset preparation
- frame matcher with fake matchers
- localization loop with fake or template matchers

Run:

```bash
.venv/bin/python -m pytest -m integration -q
```

## Tier 3: Controlled Benchmark

Purpose: prove the VBN pipeline works in a simple world.

This tier uses deterministic synthetic satellite-style tiles. Camera frames are
the same image source as the map. There is no realism yet. This answers:

```text
Is the module wiring, coordinate math, matching loop, metrics, and JSON reporting correct?
```

Run:

```bash
vns-run-benchmark --suite golden
```

The current golden benchmark includes:

- exact tile query
- known crop from mosaic
- short route replay with template matching

## Tier 4: Synthetic Degradation Benchmark

Purpose: make the controlled world harder one variable at a time.

Future perturbations:

- blur
- noise
- JPEG compression
- brightness/contrast shifts
- crop offsets
- scale/FOV mismatch
- heading/rotation mismatch

This tier should evaluate both individual candidates and combined localization
systems:

```text
high-rate tracker + low-rate relocalizer + fusion estimator
```

See `docs/LOCALIZATION_ARCHITECTURE.md`.

## Tier 5: External Replay

Purpose: test against open-source datasets or simulator-generated logs.

This comes after Tier 3 is stable. It should use the same benchmark result
format so synthetic, simulator, and real/replay results can be compared.
