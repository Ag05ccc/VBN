"""Reality audit: does the reference map actually match the GT track and the
real camera frames?

The synthetic control only proves the map is SELF-consistent -- the P09
quadrant bug (one mosaic quarter silently stretched over the full bbox) passed
every synthetic check while every real-photo benchmark on that part scored
chance. This module is the standing counterpart check:

1. The sequence has a map and a georeference bbox.
2. GT containment: every frame's GT lat/lon falls inside the map bbox.
3. A photo<->map contact sheet: N sampled frames next to the map crop at their
   GT position (one z16-tile-sized footprint), for human eyeballing of
   geometry, season and land-use change.

Use whenever a new dataset/part/reference source is wired up, BEFORE trusting
benchmark numbers from it::

    python -m vns.datatest.reality_audit --dataset uav_visloc --seq 09
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from vns.datasets.base import DatasetSequence

logger = logging.getLogger(__name__)

_DEFAULT_FOOTPRINT_M = 516.0  # z16 tile ground size in the UAV-VisLoc AOIs
_CELL = 384


def audit_sequence(
    seq: DatasetSequence,
    *,
    n_samples: int = 8,
    footprint_m: float = _DEFAULT_FOOTPRINT_M,
    out_dir: Path | str = Path("data/datatest/_reality_audit"),
) -> dict[str, Any]:
    """Run the reality checks for one sequence; returns a summary dict.

    Never raises on audit FINDINGS (they are reported in the dict); raises only
    on unusable inputs (no frames).
    """
    from PIL import Image, ImageDraw

    Image.MAX_IMAGE_PIXELS = None

    if not seq.frames:
        raise ValueError(f"{seq.dataset_name}/{seq.sequence_id}: no frames to audit")

    out_dir = Path(out_dir)
    summary: dict[str, Any] = {
        "dataset": seq.dataset_name,
        "sequence": seq.sequence_id,
        "n_frames": len(seq.frames),
        "map": None if seq.satellite_map_path is None else str(seq.satellite_map_path),
        "bbox": None,
        "gt_containment": None,
        "sheet": None,
        "problems": [],
    }

    if seq.satellite_map_path is None or not Path(seq.satellite_map_path).exists():
        summary["problems"].append("map missing (adapter found no usable satellite file)")
        return summary

    bbox = seq.metadata.get("bbox")
    if not (isinstance(bbox, dict) and all(k in bbox for k in ("lat_min", "lat_max", "lon_min", "lon_max"))):
        summary["problems"].append("no georeference bbox in sequence metadata; cannot verify GT->map mapping")
        return summary
    summary["bbox"] = bbox

    inside = [
        f
        for f in seq.frames
        if bbox["lat_min"] <= f.lat <= bbox["lat_max"] and bbox["lon_min"] <= f.lon <= bbox["lon_max"]
    ]
    containment = len(inside) / len(seq.frames)
    summary["gt_containment"] = round(containment, 4)
    if containment < 0.99:
        summary["problems"].append(
            f"only {containment:.1%} of GT positions fall inside the map bbox -- "
            "wrong map, wrong bbox, or a track that leaves the reference area"
        )
    if not inside:
        return summary

    # --- contact sheet over evenly spaced in-bbox frames
    ortho = Image.open(seq.satellite_map_path).convert("RGB")
    W, H = ortho.size
    picks = [inside[i] for i in range(0, len(inside), max(1, len(inside) // n_samples))][:n_samples]

    sheet = Image.new("RGB", (_CELL * 2 + 30, (_CELL + 26) * len(picks) + 10), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for k, fr in enumerate(picks):
        x = (fr.lon - bbox["lon_min"]) / (bbox["lon_max"] - bbox["lon_min"]) * W
        y = (bbox["lat_max"] - fr.lat) / (bbox["lat_max"] - bbox["lat_min"]) * H
        deg_lat = footprint_m / 111_320.0
        deg_lon = footprint_m / (111_320.0 * math.cos(math.radians(fr.lat)))
        half_w = deg_lon / (bbox["lon_max"] - bbox["lon_min"]) * W / 2
        half_h = deg_lat / (bbox["lat_max"] - bbox["lat_min"]) * H / 2
        box = (
            max(0, int(x - half_w)), max(0, int(y - half_h)),
            min(W, int(x + half_w)), min(H, int(y + half_h)),
        )
        map_crop = ortho.crop(box).resize((_CELL, _CELL), Image.Resampling.LANCZOS)

        try:
            photo = Image.open(fr.image_path).convert("RGB")
            side = min(photo.size)
            pl = (photo.width - side) // 2
            pt = (photo.height - side) // 2
            photo = photo.crop((pl, pt, pl + side, pt + side)).resize((_CELL, _CELL), Image.Resampling.LANCZOS)
        except Exception as exc:
            photo = Image.new("RGB", (_CELL, _CELL), (60, 20, 20))
            summary["problems"].append(f"frame {fr.frame_id}: photo unreadable ({exc})")

        y0 = 10 + k * (_CELL + 26)
        sheet.paste(photo, (10, y0))
        sheet.paste(map_crop, (_CELL + 20, y0))
        draw.text(
            (10, y0 + _CELL + 4),
            f"{fr.frame_id}  |  left: camera frame   right: map @ GT ({footprint_m:.0f} m)",
            fill=(230, 230, 230),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"reality_audit_{seq.dataset_name}_{seq.sequence_id}.png"
    sheet.save(sheet_path)
    summary["sheet"] = str(sheet_path)
    logger.info(
        "reality audit %s/%s: containment=%.1f%% problems=%d sheet=%s",
        seq.dataset_name, seq.sequence_id, containment * 100, len(summary["problems"]), sheet_path,
    )
    return summary


def audit(dataset: str, sequence_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Registry-based entry point (same dataset keys as the DataTest tab)."""
    from vns.datatest.inspect import _find_sequence

    seq = _find_sequence(dataset, sequence_id)
    if seq is None:
        raise ValueError(f"unknown dataset/sequence: {dataset}/{sequence_id}")
    return audit_sequence(seq, **kwargs)


if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description="Map<->reality audit for a dataset part")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seq", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="data/datatest/_reality_audit")
    args = ap.parse_args()
    print(json.dumps(audit(args.dataset, args.seq, n_samples=args.n, out_dir=args.out), indent=2))
