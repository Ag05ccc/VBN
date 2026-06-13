# VNS Concepts FAQ

Plain-language answers to the recurring conceptual questions about how the
Visual Navigation System works. Every answer is derived from the actual code,
not invented. File paths point at the real implementation so you can check.

---

## What is FAISS and why do we use it?

**FAISS** (Facebook AI Similarity Search) is a library for *approximate
nearest-neighbor* search over large sets of vectors. Given a query vector, it
quickly finds the most similar stored vectors without comparing against every
single one by brute force.

**In VNS:** every satellite tile in the map database is turned into one
descriptor vector (an embedding from the DINOv2/DINOv3 backbone — see
`vns/features/`). All tile embeddings are stored in a FAISS index
(`vns/matching/faiss_index.py`). At flight time we embed the current camera
frame the same way and ask FAISS: *"which stored tile embeddings are closest to
this one?"* It returns the top-K closest tiles, each carrying the GPS
coordinates of its tile center. That is our absolute position estimate before
any verification.

- **Why FAISS:** with thousands of tiles, brute-force cosine comparison every
  frame is too slow. FAISS makes the retrieval fast and scalable.
- **What it gives back:** a ranked list (top-K) of candidate tiles, each with a
  similarity distance and a tile-center lat/lon. See
  `DescriptorFaissRelocalizer.localize` in
  `vns/localization/low_rate/descriptor_faiss_relocalizer.py`.
- **Limitation:** FAISS only finds the most *similar embedding*. If the camera
  view and the satellite tile look different (different season, lighting, sensor,
  or the area was never seen in training), the closest embedding may be the wrong
  tile. This is exactly the cross-domain blocker described in
  `docs/MODULE_STATUS.md`.

---

## What are the "yellow dots"?

The yellow dots on the map are the **candidate tile centers** returned by FAISS
retrieval — the GPS coordinate at the middle of each of the top-K tiles that
FAISS thought looked most like the current camera frame. (In the Atlas debug
panels these are the raw `retrieval_matches`; the runtime keeps them as
`MatchResult.candidates`, see `vns/pipeline/frame_matcher.py`.)

**Why "clustered around the truth is good":** if the dots are scattered all over
the map, retrieval is confused — the top candidates point to unrelated places,
so the system has no consistent signal. If the dots **cluster tightly around
your true position**, it means several of the top retrieved tiles all agree on
roughly the same area. That consistency is the evidence that retrieval is
working: multiple independent candidates pointing at the same place is much
stronger than a single guess. A tight cluster around truth is what a usable
low-rate fix looks like.

---

## Why does the estimate land in a *range* around my position instead of
## exactly on it — even when the camera image is a crop of the same map?

This is a natural consequence of how the localization works, not a bug. Two
reasons:

1. **Retrieval + verification produces a distribution, not a single point.**
   FAISS returns several candidate tiles (the yellow dots). Even a perfect
   retrieval gives you a *cluster* of plausible positions, and the fusion layer
   has to settle on one estimate from that cluster. The spread of the cluster is
   the "range" you see.

2. **Tile-center granularity is a hard floor.** The map is divided into discrete
   tiles. Plain FAISS retrieval can only ever return the **center** of a tile,
   not your exact sub-tile position. So even when the right tile is retrieved,
   the raw estimate is quantized to that tile's center — your true position is
   somewhere inside the tile, offset from its center. That offset is a built-in
   floor on accuracy for retrieval alone.

   The **LightGlue verifier** exists precisely to beat this floor: it does
   keypoint matching between the camera frame and the candidate tile crop and
   refines the estimate to a *continuous sub-tile* lat/lon (see
   `_refined_match_from_candidate` in `vns/pipeline/frame_matcher.py` and
   `vns/localization/low_rate/lightglue_verifier.py`). With the verifier on, the
   estimate is no longer pinned to tile centers.

**On the "but the camera image is an exact crop of the map" intuition:** when we
test by cropping the satellite mosaic itself as the "camera" view, you'd expect
near-perfect matching. It works much better than the real-camera case, but it is
still not pixel-exact: the descriptor compresses a whole tile into one vector
(so nearby tiles look similar), and the answer is still tile-center-quantized
until the verifier refines it. The real-world case is harder still, because the
real camera photo is **not** an exact crop of the satellite — different sensor,
date, lighting, and viewpoint. That gap is the project's core research problem
(`docs/MODULE_STATUS.md`).

---

## Why does LightGlue match against the *map* instead of the previous frame —
## and the high-rate vs map confusion

There are **two different jobs** that can both use LightGlue, and mixing them up
is the source of the confusion:

1. **Low-rate (absolute) — frame-to-MAP.** This is the path that runs today. The
   camera frame is matched against a satellite **map** crop to get an *absolute*
   GPS position. This is correct for the low-rate relocalizer's job: it answers
   *"where on Earth am I?"* The downside you noticed — *"if LightGlue can't
   match, it can't recover"* — is real: a single frame-to-map match that fails
   leaves you with no fix for that frame. That is why the low-rate path is meant
   to run *occasionally* and be backed by a high-rate tracker that coasts.

2. **High-rate (relative) — frame-to-FRAME.** This is the role the high-rate
   tracker is *meant* to play: match the current frame against the *previous
   camera frame* to estimate how far the camera moved (a relative
   displacement/velocity), **not** an absolute position. See
   `vns/localization/high_rate/visual_frame_tracker.py` (and
   `lightglue_frame_tracker.py`). It correlates consecutive frames to get a
   patch shift, converts that to metres, and emits a `HighRateMeasurement`
   (delta north/east/heading + velocity).

**The key idea — high-rate is a bridge, not an absolute localizer.** The
high-rate tracker does not know where on Earth you are. It only knows *how you
moved since the last frame*. Its job is to keep position and velocity smooth and
continuous **between** the slower absolute low-rate fixes, and to provide
short-term continuity when place recognition is too slow or fails. It
accumulates drift over time (that's expected for relative tracking), and the
low-rate absolute fixes periodically correct that drift. Fusion owns the final
state and combines the two: *high-rate predicts, low-rate corrects.* See the
runtime flow in `docs/LOCALIZATION_ARCHITECTURE.md`.

So: low-rate matches the map because its job is absolute position; high-rate is
supposed to match frame-to-frame because its job is relative motion. They are
complementary, not redundant.

---

## What are the experiment presets? (quick_faiss, template_smoke,
## patch_matcher, lightglue_test, no_gate_baseline)

These are **experiment profiles** — small YAML files in `experiments/` that
configure one short localization run with a specific matcher backend. They exist
so you can A/B compare the different matching approaches under the same flight
conditions (same route, altitude, FOV). You run them via
`vns/cli/run_experiment.py` (`--experiment <name>`). Each one is a saved set of
parameters fed to the run loop; the matcher is chosen by the flags inside.

- **`quick_faiss`** — the default. A short headless run of the **FAISS retrieval
  baseline** (DINOv2/DINOv3 embedding → FAISS top-K tile lookup). This is the
  primary low-rate path and the smoke test for a freshly prepared dataset.
  - *Why:* it is the real intended low-rate method, and fast to sanity-check.
  - *Pro:* scalable, gives ranked absolute candidates with GPS.
  - *Con:* quantized to tile centers; quality depends entirely on whether the
    area is in the trained embedding space.

- **`template_smoke`** — a **template-matching** run (`template: true`), no deep
  model. Classic OpenCV-style cross-correlation of the raw camera crop against
  the map (`vns/matching/template_matcher.py`).
  - *Why:* a model-free baseline to confirm the whole Atlas-backed pipeline runs
    end to end without loading any network.
  - *Pro:* trivial, fast, no GPU, good for plumbing checks.
  - *Con:* brittle to rotation/scale/appearance changes; not a serious
    localizer, just a smoke test.

- **`patch_matcher`** — a **DINOv2 patch-token spatial matching** run
  (`patch: true`). Instead of one descriptor per tile, it correlates the
  per-patch feature grid of the frame against the map's patch feature map
  (`vns/matching/patch_matcher.py`).
  - *Why:* tests a spatially-aware deep matcher (keeps within-tile structure,
    unlike the single-vector FAISS descriptor).
  - *Pro:* more spatial detail than a single CLS vector.
  - *Con:* heavier to compute and cache; an alternative low/mid-rate candidate,
    not the chosen default.

- **`lightglue_test`** — a **SuperPoint + LightGlue** run (`lightglue: true`).
  Keypoint detection and learned matching of the camera frame against a map crop
  (`vns/matching/lightglue_matcher.py`).
  - *Why:* tests the strong geometric matcher that also powers the low-rate
    verifier and the high-rate frame-to-frame tracker.
  - *Pro:* precise, sub-tile geometric alignment when it matches.
  - *Con:* needs camera GSD ≈ map GSD or it finds 0 matches; sensitive to scale,
    and if it fails on a frame there is no fix for that frame (the "can't
    recover" issue above).

- **`no_gate_baseline`** — a **raw FAISS retrieval run with the spatial gate
  disabled** (`no_gate: true`). Same FAISS backend as `quick_faiss`, but the
  spatial gate (`vns/matching/spatial_gate.py`) that normally rejects
  geographically implausible jumps is turned off.
  - *Why:* a reference to measure how much the spatial gate actually helps. It
    shows the raw, ungated retrieval behavior so gating can be evaluated against
    it (the F-Series ablations compare gated vs ungated false-lock rates).
  - *Pro:* honest view of raw retrieval quality and its false-lock rate.
  - *Con:* no protection against wild position jumps — by design, this is a
    measurement baseline, not an operating mode.

**How to read them together:** `quick_faiss` is the default low-rate method;
`template_smoke` / `patch_matcher` / `lightglue_test` are alternative matcher
backends to compare against it; `no_gate_baseline` isolates the effect of the
spatial gate. This is the comparison harness the architecture calls for
(`docs/LOCALIZATION_ARCHITECTURE.md` "Benchmark Strategy").
