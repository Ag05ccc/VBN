#!/usr/bin/env python3
"""
Test DINOv2 matching accuracy: take each of the 80 satellite tiles,
extract its embedding, query FAISS, and check if it matches back to itself.

Shows a live OpenCV visualization:
  Left:   query tile image
  Center: best matching tile image
  Right:  mosaic with true position (green), estimated (red), top-5 candidates

Press any key to advance. Press 'q' to quit.
"""

import sys, logging
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

import yaml
from vns.core.geo import haversine_m
from vns.tiles.database import TileDatabase
from vns.simulation.mosaic import TileMosaic
from vns.features.extractor import DINOv2Extractor
from vns.matching.faiss_index import FaissIndex


with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

db = TileDatabase(cfg["database"]["path"])
mosaic = TileMosaic.build(db, zoom=cfg["tiles"]["zoom"])
extractor = DINOv2Extractor(
    model_name=cfg["features"]["model"],
    device=cfg["features"]["device"],
    batch_size=1,
)
faiss_idx = FaissIndex(use_gpu=True)
faiss_idx.load(cfg["matching"]["index_path"], cfg["matching"]["metadata_path"])

tiles = db.get_all_tiles(zoom=cfg["tiles"]["zoom"])
logger.info("Testing %d tiles against FAISS index...", len(tiles))

# Precompute mosaic mini for overview panel
VIZ = 300
h, w = mosaic.image.shape[:2]
scale = VIZ / max(h, w)
mini_w, mini_h = int(w * scale), int(h * scale)
mosaic_bgr = cv2.cvtColor(mosaic.image, cv2.COLOR_RGB2BGR)
mosaic_mini = cv2.resize(mosaic_bgr, (mini_w, mini_h), interpolation=cv2.INTER_AREA)

cv2.namedWindow("Tile Matching Test", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Tile Matching Test", VIZ * 3, VIZ + 90)

rank1_correct = 0
top5_correct = 0
errors = []

for idx, tile in enumerate(tiles):
    tile_id = tile["id"]
    true_lat = tile["lat_center"]
    true_lon = tile["lon_center"]
    img_path = tile["image_path"]

    if not Path(img_path).exists():
        continue

    img = Image.open(img_path).convert("RGB")
    emb = extractor.extract_one(img)
    matches = faiss_idx.query(emb, top_k=5)

    best = matches[0]
    est_lat = best["lat_center"]
    est_lon = best["lon_center"]
    err = haversine_m(true_lat, true_lon, est_lat, est_lon)
    errors.append(err)

    self_match = best["tile_id"] == tile_id
    if self_match:
        rank1_correct += 1

    top5_ids = [m["tile_id"] for m in matches]
    in_top5 = tile_id in top5_ids
    if in_top5:
        top5_correct += 1

    # --- Panel 1: Query tile ---
    query_img = cv2.imread(img_path)
    query_img = cv2.resize(query_img, (VIZ, VIZ), interpolation=cv2.INTER_LINEAR)
    # Green border = self match, red = wrong
    border_color = (0, 255, 0) if self_match else (0, 0, 255)
    cv2.rectangle(query_img, (0, 0), (VIZ-1, VIZ-1), border_color, 3)
    cv2.putText(query_img, f"Query: tile {tile_id}", (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(query_img, f"({true_lat:.5f}, {true_lon:.5f})", (5, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # --- Panel 2: Best match tile ---
    match_info = db.get_tile_by_id(best["tile_id"])
    if match_info and Path(match_info["image_path"]).exists():
        match_img = cv2.imread(match_info["image_path"])
        match_img = cv2.resize(match_img, (VIZ, VIZ), interpolation=cv2.INTER_LINEAR)
    else:
        match_img = np.zeros((VIZ, VIZ, 3), dtype=np.uint8)
    cv2.rectangle(match_img, (0, 0), (VIZ-1, VIZ-1), border_color, 3)
    cv2.putText(match_img, f"Match: tile {best['tile_id']}", (5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(match_img, f"dist={best['distance']:.4f}  err={err:.0f}m", (5, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    label = "CORRECT" if self_match else "WRONG"
    label_col = (0, 255, 0) if self_match else (0, 0, 255)
    cv2.putText(match_img, label, (VIZ - 100, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_col, 2)

    # --- Panel 3: Mosaic overview ---
    overview = np.zeros((VIZ, VIZ, 3), dtype=np.uint8)
    oy = (VIZ - mini_h) // 2
    ox = (VIZ - mini_w) // 2
    overview[oy:oy + mini_h, ox:ox + mini_w] = mosaic_mini.copy()

    # Draw all tile grid (faint)
    for t in tiles:
        tpx, tpy = mosaic.latlon_to_pixel(t["lat_center"], t["lon_center"])
        px = int(tpx * scale) + ox
        py = int(tpy * scale) + oy
        cv2.circle(overview, (px, py), 2, (60, 60, 60), -1)

    # Draw top-5 candidates (orange circles with rank)
    for m in matches[:5]:
        mpx, mpy = mosaic.latlon_to_pixel(m["lat_center"], m["lon_center"])
        mx = int(mpx * scale) + ox
        my = int(mpy * scale) + oy
        rank = m["rank"]
        if rank == 0:
            col = (0, 0, 255)
            r = 8
        else:
            fade = max(100, 200 - rank * 30)
            col = (0, fade, 255)
            r = 5
        cv2.circle(overview, (mx, my), r, col, 2)
        cv2.putText(overview, str(rank + 1), (mx + 7, my - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

    # Draw true position (green filled)
    tpx, tpy = mosaic.latlon_to_pixel(true_lat, true_lon)
    px_true = int(tpx * scale) + ox
    py_true = int(tpy * scale) + oy
    cv2.circle(overview, (px_true, py_true), 7, (0, 255, 0), -1)

    # Draw estimated position (red filled) and line
    epx, epy = mosaic.latlon_to_pixel(est_lat, est_lon)
    px_est = int(epx * scale) + ox
    py_est = int(epy * scale) + oy
    if not self_match:
        cv2.circle(overview, (px_est, py_est), 7, (0, 0, 255), -1)
        cv2.line(overview, (px_true, py_true), (px_est, py_est), (0, 255, 255), 1)

    cv2.putText(overview, "green=true  red=#1  orange=#2-5", (5, VIZ - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)

    # --- Combine ---
    top_row = np.hstack([query_img, match_img, overview])

    # --- Info bar ---
    bar_h = 70
    bar = np.zeros((bar_h, top_row.shape[1], 3), dtype=np.uint8)

    progress = f"Tile {idx + 1}/{len(tiles)}"
    score = f"Rank-1 correct: {rank1_correct}/{idx + 1} ({100*rank1_correct/(idx+1):.0f}%)"
    top5_str = f"Top-5 correct: {top5_correct}/{idx + 1} ({100*top5_correct/(idx+1):.0f}%)"

    cv2.putText(bar, progress, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(bar, score, (200, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(bar, top5_str, (500, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

    # Top-5 distances
    dists_str = "  ".join([f"#{m['rank']+1}:t{m['tile_id']}({m['distance']:.3f})" for m in matches])
    cv2.putText(bar, dists_str, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.putText(bar, "Press SPACE=next  Q=quit  A=auto", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    frame = np.vstack([top_row, bar])
    cv2.imshow("Tile Matching Test", frame)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('a'):
        # Auto mode — run through remaining with 200ms delay
        for idx2, tile2 in enumerate(tiles[idx+1:], start=idx+1):
            tile_id2 = tile2["id"]
            true_lat2 = tile2["lat_center"]
            true_lon2 = tile2["lon_center"]
            img_path2 = tile2["image_path"]
            if not Path(img_path2).exists():
                continue

            img2 = Image.open(img_path2).convert("RGB")
            emb2 = extractor.extract_one(img2)
            matches2 = faiss_idx.query(emb2, top_k=5)
            best2 = matches2[0]
            err2 = haversine_m(true_lat2, true_lon2, best2["lat_center"], best2["lon_center"])
            errors.append(err2)
            sm2 = best2["tile_id"] == tile_id2
            if sm2:
                rank1_correct += 1
            if tile_id2 in [m["tile_id"] for m in matches2]:
                top5_correct += 1

            # Rebuild viz (same layout)
            q2 = cv2.resize(cv2.imread(img_path2), (VIZ, VIZ))
            bc2 = (0, 255, 0) if sm2 else (0, 0, 255)
            cv2.rectangle(q2, (0, 0), (VIZ-1, VIZ-1), bc2, 3)
            cv2.putText(q2, f"Query: tile {tile_id2}", (5, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            mi2 = db.get_tile_by_id(best2["tile_id"])
            if mi2 and Path(mi2["image_path"]).exists():
                m2_img = cv2.resize(cv2.imread(mi2["image_path"]), (VIZ, VIZ))
            else:
                m2_img = np.zeros((VIZ, VIZ, 3), dtype=np.uint8)
            cv2.rectangle(m2_img, (0, 0), (VIZ-1, VIZ-1), bc2, 3)
            cv2.putText(m2_img, f"Match: tile {best2['tile_id']}", (5, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            lb2 = "CORRECT" if sm2 else "WRONG"
            cv2.putText(m2_img, lb2, (VIZ-100, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bc2, 2)

            ov2 = np.zeros((VIZ, VIZ, 3), dtype=np.uint8)
            ov2[oy:oy+mini_h, ox:ox+mini_w] = mosaic_mini.copy()
            for t in tiles:
                tpx, tpy = mosaic.latlon_to_pixel(t["lat_center"], t["lon_center"])
                cv2.circle(ov2, (int(tpx*scale)+ox, int(tpy*scale)+oy), 2, (60,60,60), -1)
            for m in matches2[:5]:
                mpx, mpy = mosaic.latlon_to_pixel(m["lat_center"], m["lon_center"])
                mx, my = int(mpx*scale)+ox, int(mpy*scale)+oy
                rk = m["rank"]
                c = (0,0,255) if rk==0 else (0, max(100,200-rk*30), 255)
                cv2.circle(ov2, (mx,my), 8 if rk==0 else 5, c, 2)
                cv2.putText(ov2, str(rk+1), (mx+7,my-4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
            tpx2, tpy2 = mosaic.latlon_to_pixel(true_lat2, true_lon2)
            cv2.circle(ov2, (int(tpx2*scale)+ox, int(tpy2*scale)+oy), 7, (0,255,0), -1)
            if not sm2:
                epx2, epy2 = mosaic.latlon_to_pixel(best2["lat_center"], best2["lon_center"])
                cv2.circle(ov2, (int(epx2*scale)+ox, int(epy2*scale)+oy), 7, (0,0,255), -1)

            tr2 = np.hstack([q2, m2_img, ov2])
            b2 = np.zeros((bar_h, tr2.shape[1], 3), dtype=np.uint8)
            cv2.putText(b2, f"Tile {idx2+1}/{len(tiles)}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
            cv2.putText(b2, f"Rank-1: {rank1_correct}/{idx2+1} ({100*rank1_correct/(idx2+1):.0f}%)",
                        (200, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.imshow("Tile Matching Test", np.vstack([tr2, b2]))
            k2 = cv2.waitKey(200) & 0xFF
            if k2 == ord('q'):
                break
        break

# Final summary
errs = np.array(errors) if errors else np.array([0.0])
summary = np.zeros((250, 900, 3), dtype=np.uint8)
cv2.putText(summary, "TILE MATCHING TEST COMPLETE", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
lines = [
    f"Total tiles:     {len(tiles)}",
    f"Rank-1 correct:  {rank1_correct}/{len(tiles)} ({100*rank1_correct/max(1,len(tiles)):.1f}%)",
    f"Top-5 correct:   {top5_correct}/{len(tiles)} ({100*top5_correct/max(1,len(tiles)):.1f}%)",
    f"Mean error:      {errs.mean():.1f} m",
    f"Max error:       {errs.max():.1f} m",
    f"Exact self-match:{(errs == 0).sum()}/{len(tiles)}",
    "",
    "Press any key to exit...",
]
for i, line in enumerate(lines):
    cv2.putText(summary, line, (20, 80 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
cv2.imshow("Tile Matching Test", summary)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Print to terminal too
print(f"\nRank-1: {rank1_correct}/{len(tiles)}  Top-5: {top5_correct}/{len(tiles)}  "
      f"Mean err: {errs.mean():.1f}m")
