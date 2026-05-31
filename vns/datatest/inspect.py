"""Dataset/part enumeration + raw inspect payload for the DataTest Atlas tab.

Pure dataset introspection — NO matcher, NO pipeline. Lets the Atlas tab (req 1-3):
  * list selectable datasets,
  * list a dataset's parts (UAV-VisLoc regions 01-11, AerialVL traj sequences),
  * play/scrub the RAW capture (per-frame GT track + the drone photo) without
    running any localization.

Server-resolved dataset roots: the UI passes only ``dataset`` + ``sequence_id``;
on-disk paths live here, never in the browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = [
    "DATASET_ROOTS",
    "list_datasets",
    "list_parts",
    "inspect_payload",
    "inspect_frame_path",
]

# dataset key -> {adapter, root, label}. Add a row to register a new dataset.
DATASET_ROOTS: dict[str, dict[str, str]] = {
    "uav_visloc": {
        "adapter": "uav_visloc",
        "root": "data/datasets/uav_visloc/extracted",
        "label": "UAV-VisLoc (full · 11 regions)",
    },
    "uav_visloc_sample": {
        "adapter": "uav_visloc",
        "root": "data/datasets/uav_visloc_sample/extracted",
        "label": "UAV-VisLoc (sample · region 03)",
    },
    "aerial_vl": {
        "adapter": "aerial_vl",
        "root": "data/datasets/aerial_vl/VAL_unzipped",
        "label": "AerialVL (VAL)",
    },
}

# Cache adapter.load_sequences() per dataset (datasets are static at runtime).
_seqs_cache: dict[str, list] = {}


def _build_adapter(adapter_key: str, root: str):
    if adapter_key == "uav_visloc":
        from vns.datasets.uav_visloc import UAVVisLocAdapter

        return UAVVisLocAdapter(root)
    if adapter_key == "aerial_vl":
        from vns.datasets.aerial_vl import AerialVLAdapter

        return AerialVLAdapter(root)
    raise ValueError(f"Unknown adapter {adapter_key!r}")


def _sequences(dataset: str) -> list:
    if dataset in _seqs_cache:
        return _seqs_cache[dataset]
    spec = DATASET_ROOTS.get(dataset)
    seqs: list = []
    if spec is not None and Path(spec["root"]).exists():
        try:
            seqs = _build_adapter(spec["adapter"], spec["root"]).load_sequences()
        except Exception:
            seqs = []
    _seqs_cache[dataset] = seqs
    return seqs


def _find_sequence(dataset: str, sequence_id: str | None):
    seqs = _sequences(dataset)
    if not seqs:
        return None
    if sequence_id:
        for s in seqs:
            if s.sequence_id == sequence_id:
                return s
    return seqs[0]


def list_datasets() -> dict:
    """Every registered dataset + whether its root is present on disk."""
    return {
        "datasets": [
            {"dataset": k, "label": v["label"], "available": Path(v["root"]).exists()}
            for k, v in DATASET_ROOTS.items()
        ]
    }


def list_parts(dataset: str) -> dict:
    """The selectable parts (sequences/regions) of one dataset."""
    spec = DATASET_ROOTS.get(dataset)
    if spec is None:
        return {"dataset": dataset, "parts": [], "error": "unknown dataset"}
    if not Path(spec["root"]).exists():
        return {"dataset": dataset, "parts": [], "error": "dataset root not found on disk"}
    parts = [
        {
            "sequence_id": s.sequence_id,
            "n_frames": len(s.frames),
            "has_map": s.satellite_map_path is not None,
        }
        for s in _sequences(dataset)
    ]
    return {"dataset": dataset, "label": spec["label"], "parts": parts}


def inspect_payload(dataset: str, sequence_id: str | None = None, max_points: int = 1500) -> dict:
    """Raw per-frame GT track for a part (no matching). Points are subsampled to
    ``max_points`` for the scrubber; ``stride`` tells the UI the frame step."""
    seq = _find_sequence(dataset, sequence_id)
    if seq is None:
        return {"error": "no parseable sequence for this dataset/part"}

    try:
        from vns.datatest.reference_db import bbox_from_sequence

        bbox = list(bbox_from_sequence(seq))
    except Exception:
        lats = [f.lat for f in seq.frames] or [0.0]
        lons = [f.lon for f in seq.frames] or [0.0]
        bbox = [min(lats), max(lats), min(lons), max(lons)]

    frames = list(seq.frames)
    n = len(frames)
    stride = max(1, (n + max_points - 1) // max_points)
    pts = []
    for i in range(0, n, stride):
        f = frames[i]
        pts.append({
            "i": i,
            "gt": [float(f.lat), float(f.lon)],
            "alt": (None if f.alt_m is None else float(f.alt_m)),
            "heading": (None if f.heading_deg is None else float(f.heading_deg)),
        })
    return {
        "dataset": dataset,
        "sequence_id": seq.sequence_id,
        "n_frames": n,
        "bbox": bbox,
        "stride": stride,
        "has_map": seq.satellite_map_path is not None,
        "points": pts,
    }


def config_for(dataset: str, sequence_id: str | None, **overrides: Any):
    """Build a DataTestConfig from a registry dataset key + part (for Atlas runs).

    Maps the UI's dataset key (e.g. ``uav_visloc_sample``) to the adapter + root,
    so the browser only ever passes ``dataset`` + ``seq`` + run knobs.
    """
    from vns.datatest.config import DataTestConfig

    spec = DATASET_ROOTS.get(dataset)
    if spec is None:
        raise ValueError(f"unknown dataset {dataset!r}")
    return DataTestConfig(
        dataset=spec["adapter"],
        dataset_root=spec["root"],
        sequence_id=sequence_id,
        **overrides,
    )


def inspect_frame_path(dataset: str, sequence_id: str | None, i: int) -> Path | None:
    """Resolve the i-th raw drone photo of a part (for the camera panel)."""
    seq = _find_sequence(dataset, sequence_id)
    if seq is None:
        return None
    frames = list(seq.frames)
    if i < 0 or i >= len(frames):
        return None
    p = Path(frames[i].image_path)
    return p if p.exists() else None
