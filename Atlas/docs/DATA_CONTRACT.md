# Atlas To VNS Data Contract

Atlas prepares map data. VNS consumes prepared map data for localization.

The runtime boundary stays file/database based: Atlas prepares map data, and VNS consumes those files for localization.

Shared tile coordinate math and the SQLite tile database class now live in `vns.tiles`. Atlas re-exports them from `atlas.tiles` for compatibility, so tile schema/math changes have one implementation source.

## Atlas Owns

Atlas owns:

- interactive map browsing
- drawing/selecting download areas
- drawing debug test-flight routes
- realtime visualization of VNS runtime events
- tile download from imagery providers
- local tile image cache
- SQLite tile metadata index

Atlas does not own:

- feature extraction
- FAISS index building
- simulation
- localization
- autopilot communication
- benchmark metrics

## VNS Owns

VNS owns:

- feature extraction from tiles
- feature stores
- FAISS/crop/patch index building
- camera and simulator models
- frame matching
- localization loop
- evaluation metrics and plots
- future autopilot integration

VNS should read Atlas outputs, not import Atlas GUI code.

## Files Atlas Produces

Default Atlas paths:

```text
Atlas/data/tile_db.sqlite
Atlas/data/tiles/{zoom}/{x}/{y}.png
```

The SQLite database contains a `tiles` table with:

| Column | Meaning |
| --- | --- |
| `id` | internal tile row id |
| `zoom` | XYZ zoom level |
| `tx` | XYZ tile x |
| `ty` | XYZ tile y |
| `lat_center` | tile center latitude |
| `lon_center` | tile center longitude |
| `image_path` | path to tile image |
| `has_features` | whether feature extraction has processed this tile |

## VNS Config Values

To consume an Atlas dataset from VNS, point config fields at Atlas outputs:

```yaml
tiles:
  output_dir: "Atlas/data/tiles"

database:
  path: "Atlas/data/tile_db.sqlite"
```

Feature and matcher outputs can stay in VNS-owned paths:

```yaml
features:
  store_path: "data/features_atlas.h5"

matching:
  index_path: "data/faiss_atlas.index"
  metadata_path: "data/faiss_atlas_metadata.npy"
```

## Workflow

1. Open Atlas.

```bash
vns-atlas-viewer
```

The old VNS command also works as a compatibility launcher:

```bash
.venv/bin/python scripts/tile_viewer.py --port 8765
```

2. Draw a region and download tiles.

3. Return to VNS and build navigation artifacts.

```bash
vns-prepare-dataset --config atlas_local
vns-run-jsbsim --config atlas_local
```

## Rule Of Thumb

If a feature helps a human choose, inspect, or download map tiles, put it in Atlas.

If a feature helps a human visually debug VNS output, Atlas may display it, but
the computation should still happen in VNS.

If a feature helps the vehicle localize itself, put it in VNS.
