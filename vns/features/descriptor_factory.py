"""Factory for image descriptor extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vns.features.extractor import DINOv2Extractor


def build_descriptor_extractor(cfg: dict[str, Any]):
    """Build the configured image descriptor extractor."""
    feat_cfg = cfg.get("features", {})
    backbone = str(feat_cfg.get("backbone", "dinov2")).lower()
    descriptor = str(feat_cfg.get("descriptor", "cls")).lower()
    model_name = feat_cfg.get("model", "dinov2_vitb14")
    batch_size = int(feat_cfg.get("batch_size", 32))
    device = feat_cfg.get("device", "auto")

    if backbone == "dinov3" and descriptor == "vlad":
        from vns.features.dinov3_extractor import DINOv3VladExtractor

        vlad_cfg = cfg.get("vlad", {})
        return DINOv3VladExtractor(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            input_size=int(feat_cfg.get("input_size", 256)),
            vlad_clusters=int(vlad_cfg.get("clusters", 64)),
            codebook_path=Path(vlad_cfg.get("codebook_path", "data/vlad/dinov3_sat493m_k64.npy")),
            random_state=int(vlad_cfg.get("random_state", 0)),
            max_codebook_descriptors=int(vlad_cfg.get("max_descriptors", 100_000)),
        )

    if backbone == "dinov2" and descriptor == "cls":
        return DINOv2Extractor(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
        )

    if backbone in {"game4loc", "sample4geo"}:
        from vns.features.cvgl_extractor import TimmGlobalExtractor

        return TimmGlobalExtractor(
            model_name=model_name,
            checkpoint_path=feat_cfg.get("checkpoint"),
            device=device,
            batch_size=batch_size,
            input_size=int(feat_cfg.get("input_size", 384)),
            backbone_tag=backbone,
        )

    if backbone == "anyloc":
        from vns.features.cvgl_extractor import AnyLocVladExtractor

        return AnyLocVladExtractor(
            vocabulary_path=feat_cfg.get("checkpoint"),
            model_name=model_name,
            device=device,
            input_size=int(feat_cfg.get("input_size", 320)),
        )

    raise ValueError(
        f"Unsupported descriptor pipeline: backbone={backbone!r}, descriptor={descriptor!r}"
    )
