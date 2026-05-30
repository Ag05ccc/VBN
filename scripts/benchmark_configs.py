#!/usr/bin/env python3
"""Test different parameter configurations to find optimal matching settings."""

import sys, logging
from pathlib import Path
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.WARNING)

from vns.tiles.database import TileDatabase
from vns.simulation.mosaic import TileMosaic
from vns.features.extractor import DINOv2Extractor
from vns.matching.faiss_index import FaissIndex
from vns.simulation.camera_model import CameraModel
from vns.simulation.jsbsim_runner import KinematicRunner
from vns.simulation.routes import rectangular_route
from vns.matching.spatial_gate import SpatialGate
from vns.core.geo import haversine_m


with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

aoi = cfg["area_of_interest"]
db = TileDatabase(cfg["database"]["path"])
mosaic = TileMosaic.build(db, zoom=cfg["tiles"]["zoom"])
extractor = DINOv2Extractor(model_name=cfg["features"]["model"],
                            device=cfg["features"]["device"], batch_size=1)
faiss_idx = FaissIndex(use_gpu=True)
faiss_idx.load(cfg["matching"]["index_path"], cfg["matching"]["metadata_path"])

wps = rectangular_route(aoi["lat_min"], aoi["lat_max"],
                        aoi["lon_min"], aoi["lon_max"], margin=0.15)
center = ((aoi["lat_min"]+aoi["lat_max"])/2, (aoi["lon_min"]+aoi["lon_max"])/2)
waypoints = [center] + wps

configs = [
    # No gating — raw FAISS accuracy
    {"alt_ft":  500, "fov": 60,  "conf": None, "warp": False},
    {"alt_ft":  500, "fov": 90,  "conf": None, "warp": False},
    {"alt_ft": 1000, "fov": 60,  "conf": None, "warp": False},
    {"alt_ft": 1000, "fov": 90,  "conf": None, "warp": False},
    {"alt_ft": 1500, "fov": 60,  "conf": None, "warp": False},
    {"alt_ft": 1500, "fov": 90,  "conf": None, "warp": False},
    {"alt_ft": 2000, "fov": 90,  "conf": None, "warp": False},
    # With gating at proper thresholds for normalized embeddings
    {"alt_ft":  500, "fov": 60,  "conf": 0.20, "warp": False},
    {"alt_ft": 1000, "fov": 60,  "conf": 0.20, "warp": False},
    {"alt_ft": 1000, "fov": 60,  "conf": 0.25, "warp": False},
    {"alt_ft": 1000, "fov": 90,  "conf": 0.20, "warp": False},
    {"alt_ft": 1500, "fov": 90,  "conf": 0.25, "warp": False},
]

header = (f"{'Config':<45s} {'Frames':>6s} {'Skip':>5s} {'Held':>5s} "
          f"{'Mean':>7s} {'CEP50':>7s} {'CEP90':>7s} {'<100m':>6s} {'<300m':>6s}")
print(header)
print("-" * len(header))

for c in configs:
    alt_m = c["alt_ft"] * 0.3048
    camera = CameraModel(fov_deg=c["fov"], output_size=224,
                         apply_attitude_warp=c["warp"])
    runner = KinematicRunner(dt=0.1, cruise_ms=36.0, alt_agl_m=alt_m,
                             waypoint_radius_m=80.0)
    gate = None
    if c["conf"] is not None:
        gate = SpatialGate(max_speed_ms=80.0, margin=1.5,
                           conf_threshold=c["conf"], conf_ratio=0.95)
        gate.init(waypoints[0][0], waypoints[0][1], t_sec=0.0)

    trajectory = runner.run_route(waypoints, max_duration_s=600.0,
                                  record_every_n=5)

    errors = []
    skipped = 0
    held = 0
    for state in trajectory:
        frame = camera.render(mosaic, state.lat, state.lon, state.alt_m,
                              state.heading_deg, state.pitch_deg, state.roll_deg)
        if frame is None:
            skipped += 1
            continue
        emb = extractor.extract_one(frame)
        matches = faiss_idx.query(emb, top_k=5)
        if gate is not None:
            best, _, status = gate.filter(matches, t_sec=state.t_sec)
        else:
            best = matches[0] if matches else None
        if best is not None:
            err = haversine_m(state.lat, state.lon,
                              best["lat_center"], best["lon_center"])
            errors.append(err)
        else:
            held += 1

    errs = np.array(errors) if errors else np.array([9999.0])
    conf_str = "%.2f" % c["conf"] if c["conf"] is not None else "none"
    label = "alt=%dft fov=%d conf=%s warp=%s" % (
        c["alt_ft"], c["fov"], conf_str, c["warp"])
    pct100 = (errs < 100).mean() * 100
    pct300 = (errs < 300).mean() * 100
    print(f"{label:<45s} {len(errors):>6d} {skipped:>5d} {held:>5d} "
          f"{errs.mean():>7.1f} {np.percentile(errs,50):>7.1f} "
          f"{np.percentile(errs,90):>7.1f} {pct100:>5.1f}% {pct300:>5.1f}%")
