# Verici

A **standalone** UAV-VisLoc dataset inspector. Browse the drone photos, the
GPS ground-truth flight track, the per-frame metadata, and (optionally) the
region's satellite ortho — all in the browser.

> **Independent by design.** Verici has *nothing to do* with the VBN/VNS
> project. It imports no project code and only reads the UAV-VisLoc files from
> disk. You can copy this folder anywhere and run it on its own.

## Run

```bash
python3 Verici/verici.py                       # auto-detects the dataset
# or point it at any UAV-VisLoc "extracted" root (the dir holding 01/ 02/ …):
python3 Verici/verici.py --port 8900 --data-root /path/to/uav_visloc/extracted
```

Then open <http://127.0.0.1:8900>.

## What you get

- **Region selector** — every UAV-VisLoc region (01–11) with its place name
  and frame count, read from `satellite_*coordinates_range.csv`.
- **Map** (Leaflet + Esri satellite basemap): the full GT track, a moving
  marker for the current frame, the traveled trail, and the region bbox.
- **Drone photo** for the current frame (downscaled thumbnails when Pillow is
  available, so scrubbing is fast).
- **`camera footprint`** overlay — projects the current camera frame onto the
  map at the ground footprint it is looking at, so you can compare the drone
  view against the satellite basemap at the same spot. Footprint size comes
  from the frame's altitude + an adjustable **FOV** slider; it is oriented by
  the track-derived heading (UAV-VisLoc ships no compass heading) with a manual
  **rot** nudge, plus an **opacity** slider to fade between camera and map.
- **Metadata**: filename, timestamp, lat/lon, altitude, and the photogrammetric
  angles (Ω/Κ/Φ).
- **Altitude profile** sparkline with a cursor.
- **Play / scrub / prev-next** through the flight.
- **`dataset ortho`** toggle — lazily renders the region's huge `satellite*.tif`
  into a small cached preview overlay (needs Pillow; first toggle is slow).

## Requirements

- Python 3 (standard library only — `http.server`).
- Leaflet is loaded from a CDN (needs internet for the map tiles + library).
- **Pillow is optional**: with it you get fast thumbnails and the ortho
  preview; without it the app still works and serves full-size photos.

## Notes

- Caches (thumbnails, ortho previews) live in `/tmp/verici_cache/` — nothing is
  written inside this folder or any repo.
- Expected dataset layout per region: `NN/NN.csv`, `NN/drone/NN_XXXX.JPG`,
  `NN/satelliteNN.tif`.
