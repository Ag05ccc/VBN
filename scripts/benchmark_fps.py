#!/usr/bin/env python3
"""
FPS / latency benchmark for the VNS pipeline.

Measures:
  1. DINOv2 inference FPS — various batch sizes and image resolutions
  2. FAISS query FPS — single and batched queries
  3. End-to-end latency — image load → DINOv2 → FAISS → GPS result
  4. GPU memory usage per batch size

Saves:
  results/07_fps_benchmark.png  — charts
  results/fps_results.txt       — raw numbers
"""

import sys
import time
import gc
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARMUP_REPS   = 20
BENCH_REPS    = 100
BATCH_SIZES   = [1, 2, 4, 8, 16, 32]
IMAGE_SIZES   = [224, 336, 518]   # 224 = standard; 518 = hi-res DINOv2

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def gpu_memory_mb() -> float:
    if DEVICE.type == "cuda":
        return torch.cuda.memory_allocated() / 1024 ** 2
    return 0.0

def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

def timed_run(fn, reps: int) -> tuple[float, float]:
    """Return (mean_ms, std_ms) over `reps` calls."""
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return arr.mean(), arr.std()

def ms_to_fps(ms: float) -> float:
    return 1000.0 / ms if ms > 0 else float("inf")

# ─────────────────────────────────────────────────────────────────────────────
# Load model and index once
# ─────────────────────────────────────────────────────────────────────────────
logger.info("Loading DINOv2 model ...")
from vns.features.extractor import DINOv2Extractor
extractor = DINOv2Extractor(model_name=cfg["features"]["model"], device="auto", batch_size=32)
model = extractor.model

logger.info("Loading FAISS index ...")
from vns.matching.faiss_index import FaissIndex
faiss_idx = FaissIndex(use_gpu=(DEVICE.type == "cuda"))
faiss_idx.load(cfg["matching"]["index_path"], cfg["matching"]["metadata_path"])

logger.info("Loading tile DB ...")
from vns.tiles.database import TileDatabase
from vns.features.store import FeatureStore
db = TileDatabase(cfg["database"]["path"])
all_tiles = db.get_all_tiles()
store = FeatureStore(cfg["features"]["store_path"])
embeddings, tile_ids = store.load()

from torchvision import transforms
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

results_lines: list[str] = []
def log_result(line: str):
    logger.info(line)
    results_lines.append(line)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DINOv2 inference FPS vs batch size and image size
# ─────────────────────────────────────────────────────────────────────────────
log_result("\n" + "="*70)
log_result("SECTION 1: DINOv2 Inference FPS")
log_result("="*70)
log_result(f"  Device : {DEVICE}  ({torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU'})")
log_result(f"  Model  : {cfg['features']['model']}  (embed_dim={extractor.embed_dim})")
log_result(f"  Warmup : {WARMUP_REPS} reps   Bench : {BENCH_REPS} reps")

dinov2_fps_table: dict[int, dict[int, float]] = {}  # [img_size][batch_size] -> fps

for img_size in IMAGE_SIZES:
    log_result(f"\n  --- Image size {img_size}×{img_size} ---")
    log_result(f"  {'Batch':>6}  {'Mean ms':>10}  {'Std ms':>8}  {'FPS':>8}  {'FPS/img':>9}  {'VRAM MB':>9}")

    dinov2_fps_table[img_size] = {}

    for bs in BATCH_SIZES:
        dummy = torch.randn(bs, 3, img_size, img_size, device=DEVICE)
        dummy = normalize(dummy.view(-1, 3, img_size, img_size))
        dummy = dummy.to(DEVICE)

        torch.cuda.reset_peak_memory_stats()
        # warmup
        for _ in range(WARMUP_REPS):
            with torch.no_grad():
                _ = model(dummy)
        sync()

        mem_before = torch.cuda.memory_allocated() / 1024**2

        def _infer():
            with torch.no_grad():
                model(dummy)

        mean_ms, std_ms = timed_run(_infer, BENCH_REPS)
        fps_batch = ms_to_fps(mean_ms)
        fps_per_img = fps_batch * bs
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2

        dinov2_fps_table[img_size][bs] = fps_per_img

        log_result(
            f"  {bs:>6}  {mean_ms:>10.2f}  {std_ms:>8.2f}  {fps_batch:>8.1f}  {fps_per_img:>9.1f}  {peak_mem:>9.0f}"
        )
        del dummy
        torch.cuda.empty_cache()
        gc.collect()

# ─────────────────────────────────────────────────────────────────────────────
# 2. FAISS query FPS
# ─────────────────────────────────────────────────────────────────────────────
log_result("\n" + "="*70)
log_result("SECTION 2: FAISS Query FPS")
log_result("="*70)
log_result(f"  Index: {faiss_idx.ntotal} vectors, dim={extractor.embed_dim}, type=flat, gpu={DEVICE.type=='cuda'}")

faiss_fps_list: list[tuple[int, float]] = []

# Single query
rng = np.random.default_rng(42)
log_result(f"\n  {'Batch':>6}  {'Mean ms':>10}  {'Std ms':>8}  {'Queries/s':>12}")

for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    q = rng.standard_normal((bs, extractor.embed_dim)).astype(np.float32)

    def _query():
        faiss_idx.query_batch(q, top_k=5)

    # warmup
    for _ in range(WARMUP_REPS):
        _query()

    mean_ms, std_ms = timed_run(_query, BENCH_REPS)
    qps = (bs / mean_ms) * 1000
    faiss_fps_list.append((bs, qps))
    log_result(f"  {bs:>6}  {mean_ms:>10.3f}  {std_ms:>8.3f}  {qps:>12.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. End-to-end pipeline latency (single frame, real tile images)
# ─────────────────────────────────────────────────────────────────────────────
log_result("\n" + "="*70)
log_result("SECTION 3: End-to-End Pipeline Latency (single UAV frame)")
log_result("="*70)
log_result("  Path: load image → resize/normalise → DINOv2 → FAISS → GPS result")

from PIL import Image

sample_paths = [t["image_path"] for t in all_tiles[:32]]

# Pre-load images into RAM (eliminate disk I/O from timing — UAV streams from camera)
pil_images = [Image.open(p).convert("RGB") for p in sample_paths]

transform_224 = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize,
])

e2e_breakdown: dict[str, float] = {}

log_result(f"\n  {'Stage':<35}  {'Mean ms':>10}  {'FPS':>8}")

# a) Preprocess only
def _preprocess():
    img = pil_images[0]
    t = transform_224(img).unsqueeze(0).to(DEVICE)
    return t

for _ in range(WARMUP_REPS): _preprocess()
m, s = timed_run(_preprocess, BENCH_REPS)
e2e_breakdown["Preprocess (CPU→GPU)"] = m
log_result(f"  {'Preprocess (CPU→GPU)':<35}  {m:>10.2f}  {ms_to_fps(m):>8.1f}")

# b) DINOv2 only (tensor already on GPU)
_t = _preprocess()
def _dinov2_only():
    with torch.no_grad():
        model(_t)

for _ in range(WARMUP_REPS): _dinov2_only()
m, s = timed_run(_dinov2_only, BENCH_REPS)
e2e_breakdown["DINOv2 inference"] = m
log_result(f"  {'DINOv2 inference':<35}  {m:>10.2f}  {ms_to_fps(m):>8.1f}")

# c) FAISS single query only
q1 = rng.standard_normal((1, extractor.embed_dim)).astype(np.float32)
def _faiss_only():
    faiss_idx.query(q1[0], top_k=5)

for _ in range(WARMUP_REPS): _faiss_only()
m, s = timed_run(_faiss_only, BENCH_REPS)
e2e_breakdown["FAISS query (top-5)"] = m
log_result(f"  {'FAISS query (top-5)':<35}  {m:>10.2f}  {ms_to_fps(m):>8.1f}")

# d) Full end-to-end (CPU preprocess + GPU infer + FAISS + result extraction)
def _end_to_end():
    img = pil_images[0]
    t = transform_224(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = model(t)
    emb = feat.squeeze(0).cpu().float().numpy()
    matches = faiss_idx.query(emb, top_k=5)
    return matches[0]["lat_center"], matches[0]["lon_center"]

for _ in range(WARMUP_REPS): _end_to_end()
m, s = timed_run(_end_to_end, BENCH_REPS)
e2e_breakdown["End-to-end (full pipeline)"] = m
log_result(f"  {'End-to-end (full pipeline)':<35}  {m:>10.2f}  {ms_to_fps(m):>8.1f}")

total_e2e = sum(e2e_breakdown.values())
log_result(f"\n  End-to-end FPS: {ms_to_fps(e2e_breakdown['End-to-end (full pipeline)']):.1f} Hz")
log_result(f"  Bottleneck: {max(e2e_breakdown, key=e2e_breakdown.get)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Throughput vs. DB size (simulated — scale embeddings)
# ─────────────────────────────────────────────────────────────────────────────
log_result("\n" + "="*70)
log_result("SECTION 4: FAISS Query FPS vs DB Size (simulated scale-up)")
log_result("="*70)

db_sizes = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]
scale_fps: list[tuple[int, float]] = []

import faiss as _faiss

log_result(f"  {'DB Size':>10}  {'Mean ms':>10}  {'FPS':>8}")
for n in db_sizes:
    fake_emb = rng.standard_normal((n, extractor.embed_dim)).astype(np.float32)
    idx_tmp = _faiss.IndexFlatL2(extractor.embed_dim)
    if DEVICE.type == "cuda":
        res = _faiss.StandardGpuResources()
        idx_tmp = _faiss.index_cpu_to_gpu(res, 0, idx_tmp)
    idx_tmp.add(fake_emb)

    q_single = rng.standard_normal((1, extractor.embed_dim)).astype(np.float32)
    def _q():
        idx_tmp.search(q_single, 5)

    for _ in range(10): _q()
    m, s = timed_run(_q, 50)
    scale_fps.append((n, ms_to_fps(m)))
    log_result(f"  {n:>10,}  {m:>10.3f}  {ms_to_fps(m):>8.1f}")

    del idx_tmp, fake_emb
    torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────────────────────
# Save results text
# ─────────────────────────────────────────────────────────────────────────────
with open(RESULTS / "fps_results.txt", "w") as f:
    f.write("\n".join(results_lines))
logger.info("Saved → results/fps_results.txt")

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    f"VNS Pipeline FPS Benchmark — {torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU'}\n"
    f"DINOv2 {cfg['features']['model']} | FAISS IndexFlatL2 GPU | Python 3.10 | PyTorch {torch.__version__}",
    fontsize=13,
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.35)

# ── Panel 1: DINOv2 FPS/image vs batch size (per image resolution)
ax1 = fig.add_subplot(gs[0, 0])
markers = ["o", "s", "^"]
colors  = ["steelblue", "darkorange", "seagreen"]
for (img_size, fps_by_bs), mk, col in zip(dinov2_fps_table.items(), markers, colors):
    xs = list(fps_by_bs.keys())
    ys = list(fps_by_bs.values())
    ax1.plot(xs, ys, marker=mk, color=col, linewidth=2, label=f"{img_size}×{img_size}px")
ax1.axhline(y=10, color="red",    linestyle="--", linewidth=1, label="10 Hz target")
ax1.axhline(y=1,  color="orange", linestyle="--", linewidth=1, label="1 Hz minimum")
ax1.set_xlabel("Batch size")
ax1.set_ylabel("Throughput (images / second)")
ax1.set_title("DINOv2 Throughput vs Batch Size")
ax1.legend(fontsize=8)
ax1.set_xticks(BATCH_SIZES)
ax1.grid(True, linestyle="--", alpha=0.4)

# ── Panel 2: DINOv2 latency for batch=1 (per image resolution) — bar
ax2 = fig.add_subplot(gs[0, 1])
latencies_bs1 = [1000 / dinov2_fps_table[sz][1] for sz in IMAGE_SIZES]
bars = ax2.bar([f"{s}×{s}" for s in IMAGE_SIZES], latencies_bs1,
               color=colors, edgecolor="white", linewidth=0.5)
for bar, ms in zip(bars, latencies_bs1):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f"{ms:.1f}ms\n{ms_to_fps(ms):.1f}Hz", ha="center", va="bottom", fontsize=9)
ax2.axhline(y=100, color="orange", linestyle="--", linewidth=1, label="100ms (10 Hz)")
ax2.set_ylabel("Latency (ms)  [batch=1]")
ax2.set_title("DINOv2 Single-Frame Latency\nvs Image Resolution")
ax2.legend(fontsize=8)
ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

# ── Panel 3: FAISS queries/sec vs batch size
ax3 = fig.add_subplot(gs[0, 2])
faiss_bs  = [x[0] for x in faiss_fps_list]
faiss_qps = [x[1] for x in faiss_fps_list]
ax3.plot(faiss_bs, faiss_qps, marker="o", color="purple", linewidth=2)
for x, y in zip(faiss_bs, faiss_qps):
    ax3.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax3.set_xlabel("Batch size (queries)")
ax3.set_ylabel("Queries / second")
ax3.set_title(f"FAISS Query Throughput\n(index size={faiss_idx.ntotal}, top-5)")
ax3.set_xscale("log", base=2)
ax3.grid(True, linestyle="--", alpha=0.4)

# ── Panel 4: End-to-end breakdown (stacked bar)
ax4 = fig.add_subplot(gs[1, 0])
stage_names = list(e2e_breakdown.keys())
stage_ms    = list(e2e_breakdown.values())
bar_colors_e2e = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]
bars = ax4.barh(stage_names, stage_ms, color=bar_colors_e2e, edgecolor="white")
for bar, ms in zip(bars, stage_ms):
    ax4.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
             f"{ms:.2f}ms  ({ms_to_fps(ms):.1f}Hz)", va="center", fontsize=8)
ax4.set_xlabel("Latency (ms)")
ax4.set_title("End-to-End Pipeline Breakdown\n(single frame, 224×224)")
ax4.grid(True, axis="x", linestyle="--", alpha=0.4)
ax4.set_xlim(0, max(stage_ms) * 1.5)

# ── Panel 5: FAISS FPS vs DB scale
ax5 = fig.add_subplot(gs[1, 1])
scale_n   = [x[0] for x in scale_fps]
scale_qps = [x[1] for x in scale_fps]
ax5.plot(scale_n, scale_qps, marker="s", color="teal", linewidth=2)
for x, y in zip(scale_n, scale_qps):
    ax5.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax5.set_xscale("log")
ax5.set_xlabel("DB size (# tiles in index)")
ax5.set_ylabel("Queries / second")
ax5.set_title("FAISS Single-Query FPS vs DB Scale\n(IndexFlatL2 GPU, top-5)")
ax5.axvline(x=80, color="green", linestyle="--", linewidth=1.2, label="current DB (80)")
ax5.axhline(y=10, color="red", linestyle="--", linewidth=1, label="10 Hz")
ax5.legend(fontsize=8)
ax5.grid(True, linestyle="--", alpha=0.4)

# ── Panel 6: Summary table
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")
e2e_fps = ms_to_fps(e2e_breakdown["End-to-end (full pipeline)"])
bottleneck = max(e2e_breakdown, key=e2e_breakdown.get)
summary_data = [
    ["GPU", torch.cuda.get_device_name(0) if DEVICE.type=="cuda" else "CPU"],
    ["Model", cfg["features"]["model"]],
    ["Embed dim", str(extractor.embed_dim)],
    ["Image size", "224×224 (inference)"],
    ["", ""],
    ["DINOv2 FPS (bs=1,224px)", f"{dinov2_fps_table[224][1]:.1f} Hz"],
    ["DINOv2 FPS (bs=1,518px)", f"{dinov2_fps_table[518][1]:.1f} Hz"],
    ["DINOv2 FPS (bs=32,224px)", f"{dinov2_fps_table[224][32]:.1f} img/s"],
    ["", ""],
    ["FAISS single query", f"{faiss_fps_list[0][1]:.0f} queries/s"],
    ["FAISS batch=32", f"{faiss_fps_list[5][1]:.0f} queries/s"],
    ["", ""],
    ["E2E latency (full)", f"{e2e_breakdown['End-to-end (full pipeline)']:.2f} ms"],
    ["E2E FPS", f"{e2e_fps:.1f} Hz"],
    ["Bottleneck stage", bottleneck.split("(")[0].strip()],
    ["", ""],
    ["FAISS @ 100k tiles", f"{scale_fps[-1][1]:.0f} Hz (still real-time)"],
]
tbl = ax6.table(
    cellText=summary_data,
    colLabels=["Metric", "Value"],
    loc="center",
    cellLoc="left",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.55)
ax6.set_title("Benchmark Summary", fontsize=10, pad=10)

plt.savefig(RESULTS / "07_fps_benchmark.png", dpi=150, bbox_inches="tight")
plt.close()
logger.info("Saved → results/07_fps_benchmark.png")

# Print final summary to console
logger.info("\n" + "="*50)
logger.info("FINAL SUMMARY")
logger.info("="*50)
logger.info("  DINOv2 @ 224px, bs=1  : %6.1f Hz", dinov2_fps_table[224][1])
logger.info("  DINOv2 @ 518px, bs=1  : %6.1f Hz", dinov2_fps_table[518][1])
logger.info("  DINOv2 @ 224px, bs=32 : %6.1f img/s", dinov2_fps_table[224][32])
logger.info("  FAISS single query     : %6.0f queries/s", faiss_fps_list[0][1])
logger.info("  End-to-end latency     : %6.2f ms  →  %.1f Hz",
            e2e_breakdown["End-to-end (full pipeline)"], e2e_fps)
logger.info("  Bottleneck             : %s", bottleneck)
