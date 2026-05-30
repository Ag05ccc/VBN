#!/usr/bin/env python3
"""
Dedicated flight path visualisation — ground truth vs DINOv2 prediction.

Panels
------
A (large, left)  : Satellite mosaic with ground-truth path, predicted positions,
                   error lines and waypoint markers.
B (top-right)    : lat error and lon error over time (separate components).
C (mid-right)    : Total position error over time with CEP50/CEP90 lines.
D (bottom-right) : Cumulative error distribution (CDF).

Saved → results/09_flight_path_result.png
"""

import sys
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib import cm
import matplotlib.patheffects as pe

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from vns.simulation.mosaic import TileMosaic
from vns.tiles.database import TileDatabase
from vns.simulation.routes import rectangular_route

# ── Load data ────────────────────────────────────────────────────────────────
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

traj_raw = np.load("data/jsbsim_trajectory.npy", allow_pickle=True)
ests_raw = np.load("data/jsbsim_estimates.npy",  allow_pickle=True)

t_sec      = np.array([r["t_sec"]     for r in ests_raw])
true_lats  = np.array([r["true_lat"]  for r in ests_raw])
true_lons  = np.array([r["true_lon"]  for r in ests_raw])
est_lats   = np.array([r["est_lat"]   for r in ests_raw])
est_lons   = np.array([r["est_lon"]   for r in ests_raw])
errors_m   = np.array([r["error_m"]   for r in ests_raw])
headings   = np.array([r["heading"]   for r in ests_raw])

# Full trajectory (all states, for smooth path drawing)
all_lats = np.array([s["lat"] for s in traj_raw])
all_lons = np.array([s["lon"] for s in traj_raw])

# ── Load mosaic ───────────────────────────────────────────────────────────────
db     = TileDatabase(cfg["database"]["path"])
mosaic = TileMosaic.build(db, zoom=cfg["tiles"]["zoom"])

def to_px(lat, lon):
    return mosaic.latlon_to_pixel(lat, lon)

# Convert all coords to mosaic pixels
all_px   = np.array([to_px(la, lo) for la, lo in zip(all_lats, all_lons)])
true_px  = np.array([to_px(la, lo) for la, lo in zip(true_lats, true_lons)])
est_px   = np.array([to_px(la, lo) for la, lo in zip(est_lats,  est_lons)])

aoi = cfg["area_of_interest"]
wps = rectangular_route(aoi["lat_min"], aoi["lat_max"],
                        aoi["lon_min"], aoi["lon_max"], margin=0.15)
wp_px = [to_px(la, lo) for la, lo in wps[:4]]

# Lat/lon component errors (approx metres)
EARTH_R = 6_371_000.0
dlat_m = (est_lats - true_lats) * (math.pi / 180) * EARTH_R
dlon_m = (est_lons - true_lons) * (math.pi / 180) * EARTH_R * np.cos(np.radians(true_lats.mean()))

cep50 = np.percentile(errors_m, 50)
cep90 = np.percentile(errors_m, 90)
cep95 = np.percentile(errors_m, 95)

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 16), facecolor="#1a1a2e")
fig.suptitle(
    "VNS Day 7-8 — Fixed-Wing Flight: Ground Truth vs DINOv2 Prediction",
    fontsize=16, color="white", fontweight="bold", y=0.98,
)

gs = gridspec.GridSpec(
    3, 2,
    figure=fig,
    left=0.04, right=0.97,
    top=0.94, bottom=0.05,
    hspace=0.38, wspace=0.28,
    width_ratios=[1.6, 1.0],
    height_ratios=[1, 1, 1],
)

DARK_BG = "#0f0f23"
GRID_C  = "#333355"

# ── Panel A: Satellite mosaic + paths ────────────────────────────────────────
ax_map = fig.add_subplot(gs[:, 0])
ax_map.set_facecolor(DARK_BG)

# Mosaic background (slightly darkened to improve overlay contrast)
ax_map.imshow(mosaic.image, origin="upper",
              extent=[0, mosaic.width, mosaic.height, 0],
              alpha=0.75, aspect="equal")

# Error norm and colormaps (defined early — used for error lines too)
err_norm = Normalize(vmin=0, vmax=min(2000, np.percentile(errors_m, 97)))
cmap_err = cm.get_cmap("RdYlGn_r")

# ── Full ground-truth flight path — thick dark halo + bright white line
stroke = [pe.withStroke(linewidth=5, foreground="black")]
ax_map.plot(all_px[:, 0], all_px[:, 1],
            color="white", linewidth=2.5, alpha=0.9, zorder=2,
            path_effects=stroke, label="_nolegend_")

# ── Ground-truth path segments coloured by time — dark outline for contrast
norm_t = Normalize(vmin=t_sec.min(), vmax=t_sec.max())
cmap_t = cm.get_cmap("spring")   # bright magenta→yellow, pops on satellite
for i in range(len(true_px) - 1):
    c = cmap_t(norm_t(t_sec[i]))
    ax_map.plot(true_px[i:i+2, 0], true_px[i:i+2, 1],
                color=c, linewidth=4.5, alpha=1.0, zorder=3,
                solid_capstyle="round",
                path_effects=[pe.withStroke(linewidth=7, foreground="black")])

# ── Error lines: true → predicted (bright, with dark halo)
step = max(1, len(true_px) // 35)
for i in range(0, len(true_px), step):
    col = cmap_err(err_norm(errors_m[i]))
    ax_map.plot(
        [true_px[i, 0], est_px[i, 0]],
        [true_px[i, 1], est_px[i, 1]],
        color=col, linewidth=1.8, alpha=0.9, zorder=4,
        path_effects=[pe.withStroke(linewidth=3.5, foreground="black")],
    )

# ── Predicted positions — larger markers with white edge and dark shadow
sc = ax_map.scatter(
    est_px[:, 0], est_px[:, 1],
    c=errors_m, cmap=cmap_err, norm=err_norm,
    s=55, alpha=1.0, zorder=5,
    edgecolors="white", linewidths=0.8,
)

# ── Waypoints — large stars with strong outline
for k, (wx, wy) in enumerate(wp_px):
    ax_map.plot(wx, wy, marker="*", color="#00ffff", markersize=24, zorder=8,
                markeredgecolor="black", markeredgewidth=2.0,
                path_effects=[pe.withStroke(linewidth=4, foreground="black")])
    ax_map.annotate(
        f" WP{k}", (wx, wy), color="white", fontsize=10,
        fontweight="bold", zorder=9,
        xytext=(10, 5), textcoords="offset points",
        path_effects=[pe.withStroke(linewidth=3, foreground="black")],
    )

# ── Start marker
ax_map.plot(true_px[0, 0], true_px[0, 1], "o", color="#00ff44",
            markersize=16, zorder=9,
            markeredgecolor="black", markeredgewidth=2.5,
            path_effects=[pe.withStroke(linewidth=5, foreground="black")],
            label="Start")

# ── Colourbar (error scale)
cbar = fig.colorbar(sc, ax=ax_map, fraction=0.025, pad=0.01)
cbar.set_label("Position error (m)", color="white", fontsize=10)
cbar.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
cbar.outline.set_edgecolor("white")

# ── Legend
legend_elements = [
    Line2D([0], [0], color="white",      linewidth=2.5, label="Full flight path"),
    Line2D([0], [0], color=cmap_t(0.5),  linewidth=4.5, label="Ground truth (colour=time)"),
    Line2D([0], [0], marker="o", color=cmap_err(0.6), markersize=9,
           markeredgecolor="white", markeredgewidth=0.8, linewidth=0,
           label="DINOv2 prediction (colour=error)"),
    Line2D([0], [0], color="#aaaaaa", linewidth=1.8,    label="Error line (true→pred)"),
    Line2D([0], [0], marker="*", color="#00ffff", markersize=14,
           markeredgecolor="black", markeredgewidth=1.5, linewidth=0, label="Waypoint"),
    Line2D([0], [0], marker="o", color="#00ff44", markersize=11,
           markeredgecolor="black", markeredgewidth=1.5, linewidth=0, label="Start position"),
]
ax_map.legend(handles=legend_elements, loc="lower right", fontsize=9,
              facecolor="#111133", edgecolor="#aaaacc", labelcolor="white",
              framealpha=0.92)

ax_map.set_title("Satellite Mosaic — Flight Path & Position Estimates", color="white",
                 fontsize=11, pad=8)
ax_map.set_xlabel("Mosaic pixel (west → east)", color="white", fontsize=9)
ax_map.set_ylabel("Mosaic pixel (north → south)", color="white", fontsize=9)
ax_map.tick_params(colors="white")
for spine in ax_map.spines.values():
    spine.set_edgecolor("#333366")

# ── Panel B: Lat/Lon component errors ────────────────────────────────────────
ax_comp = fig.add_subplot(gs[0, 1])
ax_comp.set_facecolor(DARK_BG)
ax_comp.plot(t_sec, dlat_m, color="#4fc3f7", linewidth=1.2, alpha=0.85,
             label="North error (m)")
ax_comp.plot(t_sec, dlon_m, color="#f48fb1", linewidth=1.2, alpha=0.85,
             label="East error (m)")
ax_comp.axhline(0, color="white", linewidth=0.5, linestyle="--", alpha=0.3)
ax_comp.set_xlabel("Time (s)", color="white", fontsize=9)
ax_comp.set_ylabel("Component error (m)", color="white", fontsize=9)
ax_comp.set_title("North / East Error Components", color="white", fontsize=10)
ax_comp.legend(fontsize=8.5, facecolor="#111133", edgecolor="#444466", labelcolor="white")
ax_comp.tick_params(colors="white"); ax_comp.grid(color=GRID_C, linewidth=0.5)
for spine in ax_comp.spines.values(): spine.set_edgecolor("#333366")

# ── Panel C: Total error over time ───────────────────────────────────────────
ax_err = fig.add_subplot(gs[1, 1])
ax_err.set_facecolor(DARK_BG)

# Fill under curve, coloured by error
ax_err.fill_between(t_sec, 0, errors_m, alpha=0.25, color="#ff6b6b")
ax_err.plot(t_sec, errors_m, color="#ff6b6b", linewidth=1.4, label="Position error")

# Rolling mean (window = 10 frames)
window = 10
roll_mean = np.convolve(errors_m, np.ones(window)/window, mode="valid")
t_roll    = t_sec[window-1:]
ax_err.plot(t_roll, roll_mean, color="white", linewidth=2.0, alpha=0.85,
            label=f"Rolling mean ({window}-frame)")

ax_err.axhline(cep50, color="#ffd700", linewidth=1.8, linestyle="--",
               label=f"CEP50 = {cep50:.0f} m")
ax_err.axhline(cep90, color="#ff4500", linewidth=1.8, linestyle="--",
               label=f"CEP90 = {cep90:.0f} m")
ax_err.set_xlabel("Time (s)", color="white", fontsize=9)
ax_err.set_ylabel("Position error (m)", color="white", fontsize=9)
ax_err.set_title("Total Position Error vs Time", color="white", fontsize=10)
ax_err.legend(fontsize=8.5, facecolor="#111133", edgecolor="#444466", labelcolor="white")
ax_err.tick_params(colors="white"); ax_err.grid(color=GRID_C, linewidth=0.5)
ax_err.set_xlim(t_sec[0], t_sec[-1])
ax_err.set_ylim(bottom=0)
for spine in ax_err.spines.values(): spine.set_edgecolor("#333366")

# ── Panel D: CDF ─────────────────────────────────────────────────────────────
ax_cdf = fig.add_subplot(gs[2, 1])
ax_cdf.set_facecolor(DARK_BG)

sorted_e = np.sort(errors_m)
cdf_y    = np.linspace(0, 100, len(sorted_e))

# Colour the CDF line by error magnitude
for i in range(len(sorted_e) - 1):
    c = cmap_err(err_norm(sorted_e[i]))
    ax_cdf.plot(sorted_e[i:i+2], cdf_y[i:i+2], color=c, linewidth=2.5)

# CEP markers
for pct, val, col, lbl in [
    (50, cep50, "#ffd700", f"CEP50 = {cep50:.0f} m"),
    (90, cep90, "#ff4500", f"CEP90 = {cep90:.0f} m"),
    (95, cep95, "#cc0000", f"CEP95 = {cep95:.0f} m"),
]:
    ax_cdf.axvline(val, color=col, linewidth=1.8, linestyle="--")
    ax_cdf.axhline(pct, color=col, linewidth=0.8, linestyle=":", alpha=0.5)
    ax_cdf.scatter([val], [pct], color=col, s=60, zorder=5)
    ax_cdf.annotate(lbl, (val, pct),
                    xytext=(10, -12), textcoords="offset points",
                    color=col, fontsize=8.5, fontweight="bold")

ax_cdf.set_xlabel("Position error (m)", color="white", fontsize=9)
ax_cdf.set_ylabel("Cumulative frames (%)", color="white", fontsize=9)
ax_cdf.set_title("Cumulative Error Distribution (CDF)", color="white", fontsize=10)
ax_cdf.set_ylim(0, 100); ax_cdf.set_xlim(left=0)
ax_cdf.tick_params(colors="white"); ax_cdf.grid(color=GRID_C, linewidth=0.5)
for spine in ax_cdf.spines.values(): spine.set_edgecolor("#333366")

# ── Stats annotation on CDF panel ────────────────────────────────────────────
stats = (
    f"Frames:  {len(errors_m)}\n"
    f"Mean:    {errors_m.mean():.0f} m\n"
    f"Std:     {errors_m.std():.0f} m\n"
    f"CEP50:   {cep50:.0f} m\n"
    f"CEP90:   {cep90:.0f} m\n"
    f"< 100m:  {(errors_m < 100).mean()*100:.1f}%\n"
    f"< 300m:  {(errors_m < 300).mean()*100:.1f}%"
)
ax_cdf.text(0.98, 0.04, stats, transform=ax_cdf.transAxes,
            fontsize=8.5, family="monospace", color="white",
            verticalalignment="bottom", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#111133",
                      edgecolor="#555577", alpha=0.9))

# ── Save ──────────────────────────────────────────────────────────────────────
out = Path("results/09_flight_path_result.png")
plt.savefig(out, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved → {out}")
