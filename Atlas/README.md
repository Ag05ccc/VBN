# Atlas — Satellite Tile Viewer & Downloader

A standalone interactive map GUI for downloading and browsing satellite imagery
tiles. Extracted from the VNS (Visual Navigation System) prototype.

It runs a small built-in web server that renders a [Leaflet](https://leafletjs.com/)
map in your browser. You can:

- Browse satellite tiles you've already downloaded, overlaid on an OpenStreetMap base
- See the regions in your local database as clickable zoom-to buttons
- **Draw a rectangle on the map to download new tiles** for that area (Esri World
  Imagery by default), with live estimates of tile count, size and time

There is no desktop GUI framework involved — the interface is plain HTML/JS
(Leaflet + leaflet-draw, loaded from a CDN) served by Python's stdlib
`http.server`.

## Layout

```
Atlas/
├── atlas/                  # the package
│   ├── __init__.py
│   └── tiles/
│       ├── __init__.py
│       ├── utils.py        # XYZ tile <-> lat/lon math
│       ├── database.py     # SQLite tile-metadata index (TileDatabase)
│       └── downloader.py   # Esri/OSM/Stadia tile downloader
├── scripts/
│   └── tile_viewer.py      # the map GUI (entry point)
├── data/
│   ├── tile_db.sqlite      # tile index (copied from VNS)
│   └── tiles/              # downloaded tile images land here (initially empty)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

```bash
cd Atlas
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Only two third-party dependencies are needed (`requests`, `Pillow`); everything
else is in the Python standard library.

## Run

```bash
.venv/bin/python scripts/tile_viewer.py            # opens a browser at http://localhost:8765
.venv/bin/python scripts/tile_viewer.py --port 8080 --no-browser
```

Options:

- `--port N` — port to serve on (default `8765`)
- `--db PATH` — tile database to read (default `data/tile_db.sqlite`)
- `--no-browser` — don't auto-open a browser

> **Note on data:** this project ships with the tile *index* (`data/tile_db.sqlite`)
> but not the imagery, so existing regions appear as markers while the overlay
> images stay blank until re-downloaded. Draw a rectangle on the map to fetch
> tiles into `data/tiles/`.

## Relationship to VNS

Atlas is the map-data preparation app. VNS should consume Atlas outputs instead
of owning map GUI and download logic.

Atlas produces:

```text
Atlas/data/tile_db.sqlite
Atlas/data/tiles/{zoom}/{x}/{y}.png
```

VNS consumes those paths through its config:

```yaml
tiles:
  output_dir: "Atlas/data/tiles"

database:
  path: "Atlas/data/tile_db.sqlite"
```

See `docs/DATA_CONTRACT.md` for the full handoff contract.

## Test

From the repository root:

```bash
.venv/bin/python -m pytest Atlas/tests -q
```

## Tile sources

Defined in `atlas/tiles/downloader.py`:

| key                | imagery                          | API key |
|--------------------|----------------------------------|---------|
| `esri` (default)   | Esri World Imagery (satellite)   | no      |
| `osm`              | OpenStreetMap (road map)         | no      |
| `stadia_satellite` | Stadia satellite                 | yes (prod) |
