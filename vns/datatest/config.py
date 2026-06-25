"""DataTest configuration.

A single, self-contained config object describing one "real flight" replay:
which dataset/sequence to fly, what zoom to build the reference DB at, and the
matcher/eval knobs. :meth:`DataTestConfig.build_cfg` emits the nested ``dict``
the EXISTING synthetic pipeline already consumes (a programmatic clone of
``configs/real_data_template.yaml`` with this AOI's bbox + per-run paths filled
in) -- so DataTest adds NOTHING to the synthetic pipeline or ``test_flight.py``;
it only *calls* the proven functions with a config it generates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["DataTestConfig", "Bbox"]

# (lat_min, lat_max, lon_min, lon_max)
Bbox = tuple[float, float, float, float]

# Repo-default DINOv3 SAT-493M VLAD codebook (already on disk, 262 KB) -- reused
# so feature extraction never triggers the expensive auto-train.
_DEFAULT_VLAD_CODEBOOK = "data/vlad/dinov3_sat493m_k64.npy"


@dataclass
class DataTestConfig:
    """One real-flight DataTest run.

    Parameters
    ----------
    dataset       : adapter key -- "uav_visloc" or "aerial_vl".
    dataset_root  : the extracted dataset root the adapter parses.
    sequence_id   : which sequence/AOI to fly (e.g. "03"); ``None`` -> first.
    zoom          : Web-Mercator zoom to slice the reference ortho into. z15 is
                    the matcher's documented sweet spot (~4 m/px).
    work_dir      : where the reusable reference DB artifacts live; defaults to
                    ``data/datatest/<dataset>_<seq>_z<zoom>/``.
    result_dir    : where the per-run replay/result JSON is written. Defaults
                    to ``work_dir`` for CLI/backward compatibility.
    rebuild       : force re-tile + re-extract + re-index (else reuse cache).

    Smoke / subset knobs (prove the path end-to-end fast, before the full run):
    bbox_subwindow : restrict tiling to a small (lat_min,lat_max,lon_min,lon_max)
                     window; frames outside it are dropped.
    max_frames     : cap the number of query frames replayed.
    frame_stride   : replay every Nth frame.
    """

    dataset: str = "uav_visloc"
    dataset_root: Path = Path("data/datasets/uav_visloc_sample/extracted")
    sequence_id: str | None = None
    zoom: int = 15
    work_dir: Path | None = None
    result_dir: Path | None = None
    # Reference imagery used by the matcher:
    #   dataset_ortho -> UAV-VisLoc/AerialVL shipped satellite map
    #   atlas_esri    -> public Esri tiles downloaded by Atlas-style XYZ tiling
    reference_source: str = "dataset_ortho"
    tile_source: str = "esri"

    # -- feature/descriptor stack -------------------------------------------
    # Default low_rate descriptor = Game4Loc B3-FT (UAV-VisLoc fine-tuned), the
    # strongest MEASURED retrieval on real drone->satellite (top-1 P03 0.82 /
    # P09 0.34 / P01 0.29) vs the previous DINOv3-VLAD default (0.06 / 0.01 /
    # 0.14). To restore DINOv3-VLAD: backbone="dinov3",
    # model="dinov3_vitl16_sat493m", descriptor="vlad", checkpoint=None,
    # input_size=256. AnyLoc (backbone="anyloc", descriptor="vlad",
    # model="dinov2_vitg14", checkpoint=<c_centers.pt>, input_size=320) is the
    # best zero-shot option but collapses on P09.
    backbone: str = "game4loc"
    model: str = "vit_base_patch16_rope_reg1_gap_256.sbb_in1k"
    descriptor: str = "global"
    # Model asset: Game4Loc/Sample4Geo fine-tuned checkpoint (.pth) or the AnyLoc
    # VLAD vocabulary (cluster centers). REQUIRED for game4loc/anyloc backbones;
    # this is the B3-FT UAV-VisLoc checkpoint (portability: relocate as needed).
    checkpoint: Path | None = Path("data/models/game4loc/visloc_b3ft_e13.pth")
    input_size: int = 384
    batch_size: int = 4
    device: str = "auto"
    vlad_clusters: int = 64
    vlad_codebook: Path = Path(_DEFAULT_VLAD_CODEBOOK)
    vlad_max_descriptors: int = 100_000

    # -- matcher + per-frame eval --------------------------------------------
    matcher: str = "faiss"
    fov_deg: float = 60.0
    default_alt_m: float = 466.0
    search_radius_m: float = 2000.0
    max_search_radius_m: float | None = None
    top_k: int = 10
    false_lock_threshold_m: float = 200.0
    max_cep90_m: float | None = None  # None -> sanity-only grading (finite CEP)
    lightglue_verify: bool = False
    # Fusion fix gating (F2): margin gate threshold on the top2-top1 FAISS
    # distance gap, and the uncertainty fallback that arms the innovation gate.
    # Both None = OFF (pre-F2 behavior).
    fix_min_margin: float | None = None
    fix_uncertainty_m: float | None = None
    fix_reacquire_after: int | None = None
    include_match_debug: bool = True
    match_gsd: bool = False
    # Query-only preprocessing for real UAV photos before FAISS descriptor
    # extraction. Camera/debug panels still show the raw image.
    query_preprocess: bool = False
    query_square: bool = True
    query_match_gsd: bool = True
    query_north_up: bool = True
    query_canvas_px: int = 256
    # high_rate frame-to-frame tracker ground-sampling (m/px) for the real query
    # frame; None -> the tracker derives it. (Real drone-frame GSD differs from the
    # reference mosaic GSD -- a documented tuning knob.)
    high_rate_gsd_m: float | None = None
    high_rate_backend: str = "lightglue"
    high_rate_match_interval: int = 5
    fusion_gate_k: float = 8.0
    low_rate_every_n: int = 5
    low_rate_uncertainty_m: float | None = None
    low_rate_run_on_loss: bool = True
    # LightGlue-verify reranks the top-N FAISS candidates by geometric inliers and
    # refines the winner sub-tile. N must be deep enough to contain the correct
    # tile (recall@5 is low cross-domain) -> default 20, with a wider search radius.
    verify_max_candidates: int = 20
    verify_search_radius_m: float = 600.0
    verify_min_inliers: int = 8
    verify_min_score: float = 0.02
    # Fine-zoom verify gate (ADDITIVE, default OFF). FAISS still RETRIEVES at the
    # coarse ``zoom`` (footprint-matched), but each top candidate is VERIFIED by
    # rendering it from a FINER reference so SuperPoint/LightGlue has enough
    # texture to confirm/reject the cross-domain (real drone vs satellite ortho)
    # candidate. The finer reference is the dataset's own full-res ortho re-tiled
    # at ``verify_reference_zoom`` (defaults to ``zoom + 2``, ~4x finer GSD).
    # OFF -> verifier matches against the coarse retrieval mosaic, unchanged.
    # Only the ``dataset_ortho`` reference_source supports this (it ships the
    # native full-res ortho); for ``atlas_esri`` the finer zoom must be DOWNLOADED
    # first (see docs) and is otherwise a no-op fallback to the coarse mosaic.
    verify_fine_zoom: bool = False
    verify_reference_zoom: int | None = None
    # Derive a per-frame heading proxy from the GT TRACK (bearing between
    # consecutive frames) since UAV-VisLoc ships no clean compass yaw (Phi1/Phi2
    # are photogrammetric). Needed for the LightGlue-verify render to align with
    # the (yawed) real frame. Off-track for hovering/turns but a sound first proxy.
    derive_heading: bool = True
    # faiss runs CPU-only here (no faiss-gpu wheel); keep it explicit + deterministic.
    use_gpu_faiss: bool = False

    # -- spatial gating (tracking mode) --------------------------------------
    # DEFAULT OFF: empirically the self-tracking SpatialGate DIVERGES on this
    # data and is 2-8x WORSE than ungated -- it diverges even on SYNTHETIC
    # camera frames rendered from the reference map (real CEP50 ~2.5km ungated
    # -> ~5km gated; synth ~0.26km ungated -> ~5km gated, z16/2026-06-01). The
    # gate self-references (its centre jumps to the last selected TILE CENTRE,
    # with no motion/dead-reckoning anchor), so one bad cross-domain fix drags
    # it off-track with no recovery. It needs a velocity/IMU prior to anchor it
    # (a fusion redesign) before it helps. Leave OFF until then.
    use_gate: bool = False
    gate_max_speed_ms: float = 80.0
    gate_min_radius_m: float = 300.0
    gate_margin: float = 1.5
    # conf gate tuned for SAME-domain; relax for cross-domain (drone↔satellite)
    # so spatial gating -- not the embedding-distance threshold -- does the work.
    # High default ~ disabled (L2 on unit-norm VLAD is in [0,2]); tune down later.
    gate_conf_threshold: float = 10.0
    gate_conf_ratio: float = 1.0  # 1.0 -> ambiguity ratio test effectively off
    gate_select: str = "rank"
    # When gating, the gate must see the full local candidate set; retrieval depth
    # is bumped to at least this (capped at the tile count) so the correct tile is
    # in the pool for the spatial gate to pick.
    gate_top_k: int = 64

    # -- smoke / subset -------------------------------------------------------
    bbox_subwindow: Bbox | None = None
    max_frames: int | None = None
    frame_stride: int = 1
    rebuild: bool = False

    def __post_init__(self) -> None:
        self.dataset_root = Path(self.dataset_root)
        self.vlad_codebook = Path(self.vlad_codebook)
        if self.reference_source not in {"dataset_ortho", "atlas_esri"}:
            raise ValueError("reference_source must be 'dataset_ortho' or 'atlas_esri'")
        if self.gate_select not in {"rank", "nearest"}:
            raise ValueError("gate_select must be 'rank' or 'nearest'")
        if self.checkpoint is not None:
            self.checkpoint = Path(self.checkpoint)
        if self.work_dir is None:
            seq = self.sequence_id or "all"
            source_tag = "" if self.reference_source == "dataset_ortho" else f"_{self.reference_source}"
            # Non-default descriptors get their own work_dir: features.h5 /
            # faiss.index are per-model and must not clobber the dinov3 caches.
            # The checkpoint is part of the key too -- two game4loc checkpoints
            # (e.g. B3-FT vs cross-area) produce INCOMPATIBLE descriptors, so a
            # bare "_game4loc" cache would be silently reused with a mismatched
            # index. Tag by the checkpoint stem to keep them separate.
            backbone_tag = "" if self.backbone == "dinov3" else f"_{self.backbone}"
            ckpt_tag = f"_{Path(self.checkpoint).stem}" if self.checkpoint is not None else ""
            self.work_dir = Path("data/datatest") / f"{self.dataset}_{seq}_z{self.zoom}{source_tag}{backbone_tag}{ckpt_tag}"
        else:
            self.work_dir = Path(self.work_dir)
        self.result_dir = self.work_dir if self.result_dir is None else Path(self.result_dir)

    # -- paths ---------------------------------------------------------------

    @property
    def tiles_dir(self) -> Path:
        return self.work_dir / "tiles"

    @property
    def db_path(self) -> Path:
        return self.work_dir / "tile_db.sqlite"

    @property
    def store_path(self) -> Path:
        return self.work_dir / "features.h5"

    @property
    def index_path(self) -> Path:
        return self.work_dir / "faiss.index"

    @property
    def metadata_path(self) -> Path:
        return self.work_dir / "faiss_metadata.npy"

    @property
    def result_json(self) -> Path:
        return self.result_dir / "datatest_result.json"

    @property
    def replay_json(self) -> Path:
        return self.result_dir / "datatest_replay.json"

    # -- pipeline config dict -------------------------------------------------

    def build_cfg(self, bbox: Bbox) -> dict[str, Any]:
        """Emit the nested config dict the existing pipeline consumes.

        ``bbox`` is the reference ortho's geographic extent
        ``(lat_min, lat_max, lon_min, lon_max)`` (from the dataset's range CSV /
        map). It becomes both the ``area_of_interest`` AOI filter and the
        mosaic bounds. All paths land under :attr:`work_dir`.
        """
        lat_min, lat_max, lon_min, lon_max = bbox
        return {
            "area_of_interest": {
                "name": f"{self.dataset}_{self.sequence_id or 'all'}",
                "lat_min": float(lat_min),
                "lat_max": float(lat_max),
                "lon_min": float(lon_min),
                "lon_max": float(lon_max),
            },
            "tiles": {
                "zoom": int(self.zoom),
                "source": "offline",
                "output_dir": str(self.tiles_dir),
                "image_format": "png",
            },
            "database": {"path": str(self.db_path)},
            "features": {
                "backbone": self.backbone,
                "model": self.model,
                "descriptor": self.descriptor,
                "checkpoint": None if self.checkpoint is None else str(self.checkpoint),
                "input_size": int(self.input_size),
                "batch_size": int(self.batch_size),
                "device": self.device,
                "store_path": str(self.store_path),
            },
            "vlad": {
                "clusters": int(self.vlad_clusters),
                "codebook_path": str(self.vlad_codebook),
                "random_state": 0,
                "max_descriptors": int(self.vlad_max_descriptors),
            },
            "matching": {
                "index_type": "flat",
                "top_k": int(self.top_k),
                "index_path": str(self.index_path),
                "metadata_path": str(self.metadata_path),
            },
        }
