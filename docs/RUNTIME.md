# VBN Runtime Boundary

VBN must be able to run without Atlas.

```text
VBN runtime = headless localization engine
Atlas       = optional debug/frontend cockpit
```

Atlas may call VBN and visualize VBN events. VBN should not import Atlas UI or
depend on a browser.

The current runtime selects one matcher backend per run. The target runtime will
combine high-frequency relative tracking, low-frequency absolute relocalization,
and fusion/state estimation. See `docs/LOCALIZATION_ARCHITECTURE.md`.

## Headless Test Flight

Run a simulated test flight without Atlas:

```bash
vns-run-test-flight --config atlas_local --matcher template
```

Run a custom route from a JSON waypoint file:

```bash
vns-run-test-flight --config atlas_local --matcher template --route-file route.json
```

Run until the simulated aircraft completes the route instead of stopping at a
fixed duration:

```bash
vns-run-test-flight --config atlas_local --matcher template --route-file route.json --route-until-complete
```

Accepted route shapes:

```json
[
  {"lat": 38.6621, "lon": 34.8522},
  {"lat": 38.6660, "lng": 34.8600}
]
```

Default outputs:

```text
data/test_flights/latest.json
data/test_flights/latest.jsonl
```

The JSON summary contains aggregate metrics. The JSONL file contains one event
per frame.

## Event Shape

Each frame event contains:

- true position
- estimated position, if matched
- camera footprint polygon
- matcher status
- error in meters
- candidate matches
- optional base64 camera frame

The camera frame is omitted by default to keep logs small. Include it with:

```bash
vns-run-test-flight --config atlas_local --matcher template --include-frames
```

## Frontend Rule

Atlas should visualize these events and send debug commands. The core
localization and matching logic stays in VBN runtime/pipeline modules.

Atlas now exposes a realtime debug cockpit:

```bash
vns-atlas-viewer --port 8765
```

Draw a route polyline, press Start, and Atlas will call the VBN runtime. The
map shows the camera footprint, truth position, VBN estimate, candidate matches,
and the live camera frame.

Atlas keeps a small named route library in:

```text
Atlas/data/routes.json
```

It also creates an automatic `Default Line` route across the largest downloaded
tile region. Saved routes can be loaded from the Atlas panel or started through
the API with `route_name`.

Atlas also has an optional LightGlue debug overlay. Enable `LightGlue Viz`
before starting a LightGlue run to include keypoint/match stats and draw matched
query keypoints over the camera frame.

This keeps future Jetson/onboard usage clean:

```text
camera/autopilot input -> VBN runtime -> estimates/events/logs
```

Target onboard shape:

```text
camera/autopilot input
  -> high-rate tracker measurements
  -> fusion/state estimator
  <- low-rate relocalizer corrections
  -> estimates/events/logs
```

No Atlas process is required for the final onboard product.
