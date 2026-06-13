"""Factory for building localization matchers and their support objects."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vns.features.descriptor_factory import build_descriptor_extractor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatcherFactoryOptions:
    """Runtime options needed to assemble a matcher."""

    template: bool = False
    patch: bool = False
    lightglue: bool = False
    use_crops: bool = False
    search_radius_m: float = 500.0
    min_score: float = 0.3
    region_tag: str = "default"
    zoom_tag: int = 0
    distance_tag: str = ""
    use_gpu: bool = True
    lightglue_max_keypoints: int = 1024
    lightglue_min_matches: int = 10
    # Resample the map crop to the camera GSD before LightGlue matching. Off by
    # default: SuperPoint is already scale-robust on synthetic frames, so this
    # only helps for real imagery / extreme scale gaps. Opt-in.
    match_gsd: bool = False
    # FAISS + LightGlue geometric verification / sub-tile refinement.
    # When enabled, FAISS retrieval gives coarse tile-center candidates and a
    # LightGlueVerifier rejects weak ones and refines the accepted candidate to
    # a continuous (sub-tile) position.
    lightglue_verify: bool = False
    verify_min_inliers: int = 10
    verify_min_score: float = 0.02
    verify_search_radius_m: float = 300.0
    verify_max_candidates: int = 5
    verify_fov_deg: float = 60.0
    # Fine-zoom verify gate (additive, default OFF). When True, the LightGlue
    # verifier renders each candidate from a FINER reference mosaic (passed as
    # ``verify_mosaic`` to :func:`build_matcher_bundle`) instead of the coarse
    # retrieval mosaic, so SuperPoint/LightGlue has enough texture to confirm or
    # reject cross-domain (real drone vs satellite ortho) candidates. FAISS
    # retrieval still uses the coarse mosaic; only the verify render changes.
    # OFF -> the verifier matches against the coarse mosaic exactly as before.
    verify_fine_zoom: bool = False


@dataclass
class MatcherBundle:
    """
    Objects needed by the current localization loop.

    This intentionally mirrors the existing script variables so the first
    refactor can move construction logic without changing matching behavior.
    """

    mode: str
    template_matcher: Any = None
    patch_matcher: Any = None
    patch_extractor: Any = None
    lightglue_matcher: Any = None
    faiss_idx: Any = None
    extractor: Any = None
    crop_meta: dict | None = None
    # Optional low-rate candidate verifier (e.g. LightGlueVerifier). When set on
    # a FAISS bundle, retrieved candidates are geometrically verified/refined.
    verifier: Any = None
    # Unified low-rate relocalizer (DescriptorFaissRelocalizer). The single real
    # path the FAISS runtime drives: retrieval + optional verify -> LowRateMeasurement.
    relocalizer: Any = None
    # Optional query-only image transform. This is deliberately not a frame source
    # transform so live camera/debug views can keep showing the raw camera frame.
    query_preprocessor: Callable[[Any, Any], Any] | None = None


def build_matcher_bundle(
    cfg: dict[str, Any],
    mosaic: Any,
    db: Any,
    options: MatcherFactoryOptions,
    *,
    verify_mosaic: Any = None,
) -> MatcherBundle:
    """Create the requested matcher and any extractors, indexes, or caches it needs.

    ``verify_mosaic`` is an OPTIONAL finer reference mosaic the LightGlue verifier
    renders candidates from when ``options.verify_fine_zoom`` is set. It is only
    consulted on the FAISS+verify path; when ``None`` (the default) the verifier
    falls back to the coarse retrieval ``mosaic``, so the default path is
    byte-identical to before.
    """
    if options.template:
        return _build_template_matcher(mosaic, options)
    if options.patch:
        return _build_patch_matcher(cfg, mosaic, db, options)
    if options.lightglue:
        return _build_lightglue_matcher(cfg, mosaic, options)
    return _build_faiss_matcher(cfg, mosaic, options, verify_mosaic=verify_mosaic)


def _search_radius_or_none(radius_m: float) -> float | None:
    return radius_m if radius_m > 0 else None


def _build_template_matcher(mosaic: Any, options: MatcherFactoryOptions) -> MatcherBundle:
    logger.info("Setting up Template Matcher ...")
    from vns.matching.template_matcher import TemplateMatcher

    search_r = _search_radius_or_none(options.search_radius_m)
    matcher = TemplateMatcher(
        mosaic,
        search_radius_m=search_r,
        min_score=options.min_score,
    )
    logger.info(
        "Using TEMPLATE matching (search_radius=%.0f m, min_score=%.2f)",
        options.search_radius_m,
        options.min_score,
    )
    return MatcherBundle(mode="template", template_matcher=matcher)


def _build_patch_matcher(
    cfg: dict[str, Any],
    mosaic: Any,
    db: Any,
    options: MatcherFactoryOptions,
) -> MatcherBundle:
    logger.info("Setting up DINOv2 Patch Matcher ...")
    from vns.features.patch_extractor import DINOv2PatchExtractor
    from vns.matching.patch_matcher import PatchMatcher

    patch_extractor = DINOv2PatchExtractor(
        model_name=cfg["features"]["model"],
        device=cfg["features"]["device"],
    )

    data_dir = Path(cfg["database"]["path"]).parent
    search_r = _search_radius_or_none(options.search_radius_m)

    # Tiled mode scales better for long corridor mosaics.
    n_tiles_wide = mosaic.width // 256
    use_tiled = n_tiles_wide > 50

    if use_tiled:
        tile_cache_path = data_dir / (
            f"tile_patches_{options.region_tag}_z{options.zoom_tag}"
            f"{options.distance_tag}.npy"
        )
        if tile_cache_path.exists():
            logger.info("Loading cached tile patches ...")
            tile_patches = np.load(str(tile_cache_path), allow_pickle=True).item()
        else:
            logger.info("Extracting per-tile patches (first time) ...")
            tile_patches = PatchMatcher.build_tile_patches(
                mosaic,
                patch_extractor,
                db,
                zoom=cfg["tiles"]["zoom"],
            )
            np.save(str(tile_cache_path), tile_patches)
            logger.info("Cached tile patches -> %s", tile_cache_path)

        patch_matcher = PatchMatcher(
            mosaic,
            tile_patches=tile_patches,
            search_radius_m=search_r or 5000.0,
            min_score=options.min_score,
        )
        logger.info(
            "Using PATCH matching [tiled] (%d tiles, search_radius=%.0f m)",
            len(tile_patches),
            search_r or 5000.0,
        )
        return MatcherBundle(
            mode="patch",
            patch_matcher=patch_matcher,
            patch_extractor=patch_extractor,
        )

    feat_map_path = data_dir / (
        f"mosaic_patch_features_{options.region_tag}_z{options.zoom_tag}"
        f"{options.distance_tag}.npy"
    )
    if feat_map_path.exists():
        logger.info("Loading cached mosaic feature map ...")
        mosaic_feat_map = np.load(str(feat_map_path))
    else:
        logger.info("Building mosaic feature map (first time) ...")
        mosaic_feat_map = PatchMatcher.build_mosaic_feature_map(
            mosaic,
            patch_extractor,
            db,
            zoom=cfg["tiles"]["zoom"],
        )
        np.save(str(feat_map_path), mosaic_feat_map)
        logger.info("Saved mosaic feature map -> %s", feat_map_path)

    patch_matcher = PatchMatcher(
        mosaic,
        mosaic_feat_map,
        search_radius_m=search_r,
        min_score=options.min_score,
    )
    logger.info(
        "Using PATCH matching [monolithic] (search_radius=%.0f m)",
        options.search_radius_m,
    )
    return MatcherBundle(
        mode="patch",
        patch_matcher=patch_matcher,
        patch_extractor=patch_extractor,
    )


def _build_lightglue_matcher(
    cfg: dict[str, Any],
    mosaic: Any,
    options: MatcherFactoryOptions,
) -> MatcherBundle:
    logger.info("Setting up SuperPoint + LightGlue matcher ...")
    from vns.matching.lightglue_matcher import LightGlueMatcher

    matcher = LightGlueMatcher(
        mosaic,
        device=cfg["features"].get("device", "auto"),
        max_keypoints=options.lightglue_max_keypoints,
        search_radius_m=options.search_radius_m if options.search_radius_m > 0 else 2000.0,
        min_matches=options.lightglue_min_matches,
        match_gsd=options.match_gsd,
    )
    logger.info("Using SuperPoint+LightGlue matching (match_gsd=%s)", options.match_gsd)
    return MatcherBundle(mode="lightglue", lightglue_matcher=matcher)


def _build_faiss_matcher(
    cfg: dict[str, Any],
    mosaic: Any,
    options: MatcherFactoryOptions,
    *,
    verify_mosaic: Any = None,
) -> MatcherBundle:
    feat_cfg = cfg.get("features", {})
    backbone = str(feat_cfg.get("backbone", "dinov2"))
    descriptor = str(feat_cfg.get("descriptor", "cls"))
    logger.info("Loading descriptor extractor: backbone=%s descriptor=%s ...", backbone, descriptor)
    extractor = build_descriptor_extractor(cfg)

    logger.info("Loading FAISS index ...")
    from vns.matching.faiss_index import FaissIndex

    faiss_idx = FaissIndex(use_gpu=options.use_gpu)
    crop_meta = None
    if options.use_crops:
        faiss_idx.load("data/crop_faiss.index", "data/crop_faiss_metadata.npy")
        crop_meta = np.load("data/crop_metadata.npy", allow_pickle=True).item()
        logger.info("Using CROP index (%d entries)", faiss_idx.ntotal)
    else:
        faiss_idx.load(cfg["matching"]["index_path"], cfg["matching"]["metadata_path"])
        logger.info("Using TILE index (%d entries)", faiss_idx.ntotal)

    lightglue_matcher = None
    verifier = None
    if options.lightglue_verify:
        # Fine-zoom verify: render verify crops from the finer mosaic if one was
        # supplied and the flag is on; otherwise the coarse retrieval mosaic.
        verify_render_mosaic = mosaic
        if options.verify_fine_zoom and verify_mosaic is not None:
            verify_render_mosaic = verify_mosaic
            logger.info(
                "Fine-zoom verify ON: verifier renders from finer mosaic "
                "(gsd=%.3f m/px) vs coarse retrieval mosaic (gsd=%.3f m/px)",
                getattr(verify_mosaic, "gsd_m", float("nan")),
                getattr(mosaic, "gsd_m", float("nan")),
            )
        elif options.verify_fine_zoom and verify_mosaic is None:
            logger.warning(
                "verify_fine_zoom requested but no finer mosaic available; "
                "verifier falls back to the coarse retrieval mosaic."
            )
        lightglue_matcher, verifier = _build_lightglue_verifier(
            cfg, verify_render_mosaic, options
        )

    # Build the relocalizer ONCE (models already loaded above) so the runtime
    # drives a single localize() path. top_k is overridden per-frame from the
    # runtime FrameMatchOptions, so the build-time value is only a fallback.
    #
    # Go through the low-rate registry rather than importing a concrete class:
    # "swap the low-rate algorithm" = "select a different registered name", and
    # the runtime depends on LowRateRelocalizerProtocol, not on one class. The
    # default name reproduces the previously inlined DescriptorFaissRelocalizer
    # exactly (same args), so this is a pure path-unification, not a behavior
    # change. A future config field can plumb a non-default name through here.
    from vns.localization.low_rate.registry import build_low_rate_relocalizer

    relocalizer = build_low_rate_relocalizer(
        cfg.get("matching", {}).get("low_rate_relocalizer"),
        extractor=extractor,
        index=faiss_idx,
        verifier=verifier,
        top_k=10,
    )

    return MatcherBundle(
        mode="faiss",
        faiss_idx=faiss_idx,
        extractor=extractor,
        crop_meta=crop_meta,
        lightglue_matcher=lightglue_matcher,
        verifier=verifier,
        relocalizer=relocalizer,
    )


def _build_lightglue_verifier(
    cfg: dict[str, Any],
    mosaic: Any,
    options: MatcherFactoryOptions,
) -> tuple[Any, Any]:
    """Build a LightGlue matcher + verifier for second-stage geometric refinement."""
    logger.info("Setting up LightGlue verifier for FAISS retrieval ...")
    from vns.localization.low_rate.lightglue_verifier import LightGlueVerifier
    from vns.matching.lightglue_matcher import LightGlueMatcher

    matcher = LightGlueMatcher(
        mosaic,
        device=cfg["features"].get("device", "auto"),
        max_keypoints=options.lightglue_max_keypoints,
        search_radius_m=options.verify_search_radius_m,
        min_matches=options.verify_min_inliers,
        match_gsd=options.match_gsd,
    )
    verifier = LightGlueVerifier(
        matcher,
        search_radius_m=options.verify_search_radius_m,
        max_candidates=options.verify_max_candidates,
        min_inliers=options.verify_min_inliers,
        min_score=options.verify_min_score,
        fov_deg=options.verify_fov_deg,
    )
    logger.info(
        "FAISS + LightGlue verify: min_inliers=%d, min_score=%.3f, search_r=%.0fm, max_cand=%d",
        options.verify_min_inliers,
        options.verify_min_score,
        options.verify_search_radius_m,
        options.verify_max_candidates,
    )
    return matcher, verifier
