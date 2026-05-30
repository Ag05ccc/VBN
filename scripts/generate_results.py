#!/usr/bin/env python3
"""
Generate visualizations for Days 1-4 prototype results.
Saves figures to results/.
"""

import sys
import logging
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent.parent))

from vns.tiles.database import TileDatabase
from vns.core.geo import haversine_m
from vns.features.extractor import DINOv2Extractor
from vns.features.store import FeatureStore
from vns.matching.faiss_index import FaissIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Tile grid — show a 5x4 sample of downloaded tiles
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Generating tile grid ...")

db = TileDatabase(cfg["database"]["path"])
all_tiles = db.get_all_tiles()

# pick a 5x4 grid from the tiles (sorted by tx, ty)
all_tiles_sorted = sorted(all_tiles, key=lambda t: (t["tx"], t["ty"]))
sample = all_tiles_sorted[:20]

fig, axes = plt.subplots(4, 5, figsize=(15, 12))
fig.suptitle(
    f"Satellite Tile Database — {len(all_tiles)} tiles  |  Zoom 17 (~0.9 m/px)  |  Esri World Imagery\n"
    f"Area: San Francisco  |  lat [{cfg['area_of_interest']['lat_min']:.4f}, {cfg['area_of_interest']['lat_max']:.4f}]  "
    f"lon [{cfg['area_of_interest']['lon_min']:.4f}, {cfg['area_of_interest']['lon_max']:.4f}]",
    fontsize=11,
)
for ax, tile in zip(axes.flat, sample):
    img = Image.open(tile["image_path"])
    ax.imshow(img)
    ax.set_title(
        f"({tile['tx']}, {tile['ty']})\n{tile['lat_center']:.4f}, {tile['lon_center']:.4f}",
        fontsize=7,
    )
    ax.axis("off")
for ax in axes.flat[len(sample):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS / "01_tile_grid.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/01_tile_grid.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tile coverage map (lat/lon scatter)
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Generating coverage map ...")

lats = [t["lat_center"] for t in all_tiles]
lons = [t["lon_center"] for t in all_tiles]
has_feat = [t["has_features"] for t in all_tiles]

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["royalblue" if h else "lightgray" for h in has_feat]
sc = ax.scatter(lons, lats, c=colors, s=80, edgecolors="black", linewidths=0.3, zorder=3)
ax.set_xlabel("Longitude", fontsize=11)
ax.set_ylabel("Latitude", fontsize=11)
ax.set_title(
    f"Tile Coverage Map — {sum(has_feat)}/{len(all_tiles)} tiles with DINOv2 features extracted",
    fontsize=11,
)
ax.grid(True, linestyle="--", alpha=0.4)
patch_feat = mpatches.Patch(color="royalblue", label="Features extracted")
patch_none = mpatches.Patch(color="lightgray", label="No features")
ax.legend(handles=[patch_feat, patch_none], fontsize=9)
ax.invert_yaxis()  # north-up
plt.tight_layout()
plt.savefig(RESULTS / "02_coverage_map.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/02_coverage_map.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Top-k retrieval result — run 4 different query tiles
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Loading extractor and index for retrieval visualization ...")

store = FeatureStore(cfg["features"]["store_path"])
embeddings, tile_ids = store.load()

faiss_idx = FaissIndex(use_gpu=True)
faiss_idx.load(cfg["matching"]["index_path"], cfg["matching"]["metadata_path"])

extractor = DINOv2Extractor(
    model_name=cfg["features"]["model"],
    device=cfg["features"]["device"],
    batch_size=cfg["features"]["batch_size"],
)

id_to_tile = {t["id"]: t for t in all_tiles}

# Pick 4 evenly-spaced query tiles
step = len(all_tiles_sorted) // 4
query_tiles = [all_tiles_sorted[i * step] for i in range(4)]

TOP_K = 5
fig = plt.figure(figsize=(18, 5 * len(query_tiles)))
fig.suptitle("DINOv2 + FAISS Retrieval Results — Top-5 Matches per Query\n(tile database: San Francisco, 80 tiles, zoom 17)", fontsize=13, y=1.01)

for row, qt in enumerate(query_tiles):
    query_img = Image.open(qt["image_path"]).convert("RGB")
    q_emb = extractor.extract_one(query_img)
    matches = faiss_idx.query(q_emb, top_k=TOP_K)

    # Query tile
    ax_q = fig.add_subplot(len(query_tiles), TOP_K + 1, row * (TOP_K + 1) + 1)
    ax_q.imshow(query_img)
    ax_q.set_title(f"QUERY\n({qt['tx']},{qt['ty']})\n{qt['lat_center']:.5f}\n{qt['lon_center']:.5f}", fontsize=7, color="crimson")
    ax_q.axis("off")
    for spine in ax_q.spines.values():
        spine.set_edgecolor("crimson")
        spine.set_linewidth(3)
    ax_q.set_visible(True)
    [ax_q.spines[s].set_visible(True) for s in ax_q.spines]

    for col, m in enumerate(matches):
        ax = fig.add_subplot(len(query_tiles), TOP_K + 1, row * (TOP_K + 1) + col + 2)
        mt = id_to_tile.get(m["tile_id"])
        if mt:
            match_img = Image.open(mt["image_path"]).convert("RGB")
            ax.imshow(match_img)
            err_m = haversine_m(qt["lat_center"], qt["lon_center"], m["lat_center"], m["lon_center"])
            correct = m["tile_id"] == qt["id"]
            border_color = "green" if correct else ("orange" if err_m < 300 else "gray")
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3)
            ax.set_title(
                f"Rank {m['rank']+1}  {'✓' if correct else f'{err_m:.0f}m'}\ndist={m['distance']:.1f}\n{m['lat_center']:.5f}\n{m['lon_center']:.5f}",
                fontsize=7,
                color="green" if correct else "black",
            )
        ax.axis("off")

plt.tight_layout()
plt.savefig(RESULTS / "03_retrieval_results.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/03_retrieval_results.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Full self-retrieval accuracy — query every tile, measure rank-1 error
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Running full self-retrieval benchmark ...")

errors_m = []
ranks = []

for tile in all_tiles:
    tid = tile["id"]
    idx_in_store = np.where(tile_ids == tid)[0]
    if len(idx_in_store) == 0:
        continue
    q_emb = embeddings[idx_in_store[0]]
    matches = faiss_idx.query(q_emb, top_k=5)
    if not matches:
        continue
    best = matches[0]
    err = haversine_m(tile["lat_center"], tile["lon_center"], best["lat_center"], best["lon_center"])
    errors_m.append(err)
    # find rank of correct tile
    correct_rank = next((m["rank"] for m in matches if m["tile_id"] == tid), 5)
    ranks.append(correct_rank)

errors_m = np.array(errors_m)
ranks = np.array(ranks)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Self-Retrieval Accuracy — 80 Tiles, DINOv2 vitb14 + FAISS (flat, L2)", fontsize=12)

# Error distribution
axes[0].hist(errors_m, bins=20, color="steelblue", edgecolor="white", linewidth=0.5)
axes[0].axvline(np.percentile(errors_m, 50), color="orange", linestyle="--", label=f"CEP50={np.percentile(errors_m,50):.1f}m")
axes[0].axvline(np.percentile(errors_m, 90), color="red",    linestyle="--", label=f"CEP90={np.percentile(errors_m,90):.1f}m")
axes[0].set_xlabel("Error (m)")
axes[0].set_ylabel("Count")
axes[0].set_title("Rank-1 Position Error Distribution")
axes[0].legend(fontsize=9)

# Rank distribution
rank_counts = [np.sum(ranks == r) for r in range(6)]
bar_colors = ["green" if r == 0 else "steelblue" if r < 3 else "lightgray" for r in range(6)]
axes[1].bar(range(6), rank_counts, color=bar_colors, edgecolor="white")
axes[1].set_xticks(range(6))
axes[1].set_xticklabels(["Rank 1", "2", "3", "4", "5", "Not\nin top5"])
axes[1].set_ylabel("Count")
axes[1].set_title(f"Correct Tile Rank  (Rank-1 accuracy: {rank_counts[0]/len(ranks)*100:.1f}%)")

# Summary table
stats = {
    "N tiles": len(errors_m),
    "Mean error": f"{errors_m.mean():.2f} m",
    "Median (CEP50)": f"{np.percentile(errors_m,50):.2f} m",
    "CEP90": f"{np.percentile(errors_m,90):.2f} m",
    "Max error": f"{errors_m.max():.2f} m",
    "Rank-1 accuracy": f"{rank_counts[0]/len(ranks)*100:.1f}%",
    "Top-5 accuracy": f"{(len(ranks)-rank_counts[-1])/len(ranks)*100:.1f}%",
    "Embedding dim": "768 (vitb14 CLS)",
    "FAISS index": "IndexFlatL2 (GPU)",
}
axes[2].axis("off")
table_data = [[k, v] for k, v in stats.items()]
tbl = axes[2].table(
    cellText=table_data,
    colLabels=["Metric", "Value"],
    loc="center",
    cellLoc="left",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.8)
axes[2].set_title("Pipeline Summary")

plt.tight_layout()
plt.savefig(RESULTS / "04_accuracy_benchmark.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/04_accuracy_benchmark.png")
logger.info("  Rank-1 accuracy: %.1f%%  CEP50: %.1f m  CEP90: %.1f m",
            rank_counts[0]/len(ranks)*100,
            np.percentile(errors_m,50),
            np.percentile(errors_m,90))


# ─────────────────────────────────────────────────────────────────────────────
# 5. PCA projection of all tile embeddings
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Generating PCA embedding projection ...")

from sklearn.decomposition import PCA  # lightweight, no extra install needed via scipy

pca = PCA(n_components=2)
proj = pca.fit_transform(embeddings)  # (N, 2)

fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(
    proj[:, 0], proj[:, 1],
    c=[id_to_tile[tid]["lat_center"] for tid in tile_ids],
    cmap="plasma", s=80, edgecolors="k", linewidths=0.3, zorder=3,
)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Tile Latitude", fontsize=10)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10)
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=10)
ax.set_title("PCA of DINOv2 Tile Embeddings (768→2D)\nColour = latitude (north=high)", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(RESULTS / "05_pca_embeddings.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/05_pca_embeddings.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Single-tile detail: query image + top-5 with distance heatmap
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Generating single-tile detail plot ...")

qt = all_tiles_sorted[len(all_tiles_sorted) // 2]
q_emb = extractor.extract_one(Image.open(qt["image_path"]).convert("RGB"))
matches = faiss_idx.query(q_emb, top_k=5)

# Compute distances from this query to every tile in the DB (for heatmap)
all_embs_for_qt = embeddings
dists_all = np.sum((all_embs_for_qt - q_emb) ** 2, axis=1)

fig = plt.figure(figsize=(16, 8))
gs = gridspec.GridSpec(2, 7, figure=fig)
fig.suptitle(
    f"Query: tile ({qt['tx']}, {qt['ty']})  lat={qt['lat_center']:.5f}  lon={qt['lon_center']:.5f}",
    fontsize=12,
)

# Query image (left big panel)
ax_q = fig.add_subplot(gs[:, 0:2])
ax_q.imshow(Image.open(qt["image_path"]))
ax_q.set_title("Query tile", fontsize=10, color="crimson", fontweight="bold")
ax_q.axis("off")

# Top-5 matches
for i, m in enumerate(matches):
    row, col = divmod(i, 3)
    ax = fig.add_subplot(gs[row, col + 2])
    mt = id_to_tile[m["tile_id"]]
    ax.imshow(Image.open(mt["image_path"]))
    correct = m["tile_id"] == qt["id"]
    err = haversine_m(qt["lat_center"], qt["lon_center"], m["lat_center"], m["lon_center"])
    ax.set_title(
        f"#{m['rank']+1} {'✓ EXACT' if correct else f'{err:.0f}m off'}\nL2={m['distance']:.2f}",
        fontsize=8,
        color="green" if correct else "black",
    )
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_edgecolor("green" if correct else "steelblue")
        spine.set_linewidth(2.5)
        spine.set_visible(True)

# Distance heatmap over the AOI
ax_heat = fig.add_subplot(gs[1, 5:7])
tile_lats_all = np.array([id_to_tile[tid]["lat_center"] for tid in tile_ids])
tile_lons_all = np.array([id_to_tile[tid]["lon_center"] for tid in tile_ids])
sc2 = ax_heat.scatter(tile_lons_all, tile_lats_all, c=dists_all, cmap="RdYlGn_r", s=100, edgecolors="k", linewidths=0.3)
ax_heat.scatter([qt["lon_center"]], [qt["lat_center"]], c="crimson", s=200, marker="*", zorder=5, label="Query")
cbar2 = plt.colorbar(sc2, ax=ax_heat)
cbar2.set_label("L2 dist to query", fontsize=8)
ax_heat.set_title("Distance from query\n(green=similar, red=dissimilar)", fontsize=8)
ax_heat.set_xlabel("Lon", fontsize=8)
ax_heat.set_ylabel("Lat", fontsize=8)
ax_heat.legend(fontsize=7)

plt.tight_layout()
plt.savefig(RESULTS / "06_query_detail.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("  → results/06_query_detail.png")

# ─────────────────────────────────────────────────────────────────────────────
logger.info("\nAll results saved to results/")
logger.info("\nSummary:")
logger.info("  Tiles downloaded : %d", len(all_tiles))
logger.info("  Embedding dim    : 768 (dinov2_vitb14 CLS)")
logger.info("  FAISS index size : %d", faiss_idx.ntotal)
logger.info("  Rank-1 accuracy  : %.1f%%", rank_counts[0]/len(ranks)*100)
logger.info("  CEP50            : %.2f m", np.percentile(errors_m, 50))
logger.info("  CEP90            : %.2f m", np.percentile(errors_m, 90))
