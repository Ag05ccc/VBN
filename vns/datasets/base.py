"""Dataset-adapter contract + frozen boundary dataclasses for real captures.

A *real-data* benchmark needs three things that the synthetic pipeline gets for
free from the simulator:

1. a stream of captured frames with ground-truth pose (lat/lon/alt/heading);
2. an ordered grouping of those frames into *sequences* (one capture run); and
3. the shipped reference satellite map each sequence localizes against.

This module defines the small, frozen value objects for (1)+(2)
(:class:`RealDataFrame`, :class:`DatasetSequence`), the
:class:`DatasetAdapter` Protocol every dataset adapter satisfies, and the
:func:`frame_to_nav_state` helper that lifts a GT frame into the canonical
:class:`~vns.communication.messages.NavigationState` boundary message.

The helper builds ``NavigationState`` **directly from ground truth**, NOT via
``NavigationState.from_sim_state`` -- there is no simulator state here, the pose
*is* the dataset's recorded truth. ``RecordedPoseSource`` accepts ready-made
``NavigationState`` objects, so a sequence's poses drop straight into the proven
pose/frame harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

from vns.communication.messages import NavigationState

__all__ = [
    "RealDataFrame",
    "DatasetSequence",
    "DatasetAdapter",
    "frame_to_nav_state",
    "frames_to_nav_states",
]


@dataclass(frozen=True)
class RealDataFrame:
    """One ground-truthed query frame from a real capture.

    Parameters
    ----------
    image_path  : path to the captured frame on disk (loaded lazily).
    lat, lon    : WGS84 ground-truth position of the capture (degrees).
    alt_m       : above-ground / above-ellipsoid altitude in metres, or ``None``
                  when the dataset does not record it (the runner then falls back
                  to a config default so the camera GSD can still be reasoned
                  about).
    heading_deg : ground-truth heading (degrees, North=0, clockwise) or ``None``.
    timestamp_s : capture timestamp in seconds (monotonic within a sequence) or
                  ``None`` (then frame ordering / index is used).
    sequence_id : id of the sequence this frame belongs to.
    frame_id    : stable id of the frame within its sequence (e.g. the source
                  filename stem).
    """

    image_path: Path
    lat: float
    lon: float
    alt_m: float | None = None
    heading_deg: float | None = None
    timestamp_s: float | None = None
    sequence_id: str = ""
    frame_id: str = ""

    def __post_init__(self) -> None:
        # Normalise the path eagerly so adapters can pass strings.
        object.__setattr__(self, "image_path", Path(self.image_path))


@dataclass(frozen=True)
class DatasetSequence:
    """An ordered run of :class:`RealDataFrame` + its reference satellite map.

    Parameters
    ----------
    sequence_id   : id unique within the dataset (e.g. UAV-VisLoc AOI "03").
    dataset_name  : human/dataset name ("uav_visloc", "aerial_vl", ...).
    frames        : frames in capture order.
    satellite_map_path : path to the shipped ortho/GeoTIFF this sequence
                    localizes against, or ``None`` if the dataset ships a single
                    dataset-level map (then use ``DatasetAdapter.satellite_map_path``).
    metadata      : free-form provenance (bbox, gsd hint, source columns, ...).
    """

    sequence_id: str
    dataset_name: str
    frames: tuple[RealDataFrame, ...]
    satellite_map_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "frames", tuple(self.frames))
        if self.satellite_map_path is not None:
            object.__setattr__(self, "satellite_map_path", Path(self.satellite_map_path))

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)


@runtime_checkable
class DatasetAdapter(Protocol):
    """Turns a real dataset directory into :class:`DatasetSequence` objects.

    Implementations parse a dataset's on-disk layout (CSV/GeoTIFF/filenames) and
    expose it through a uniform, source-agnostic surface so the runner never has
    to know which dataset it is driving.
    """

    name: str

    def load_sequences(self) -> list[DatasetSequence]:
        """Discover and parse every sequence available under the dataset root."""
        ...

    def satellite_map_path(self, sequence: DatasetSequence | None = None) -> Path | None:
        """Return the reference satellite map for ``sequence`` (or the dataset
        default when ``sequence`` is ``None`` / ships one global map)."""
        ...


def frame_to_nav_state(
    frame: RealDataFrame,
    *,
    index: int = 0,
    default_alt_m: float = 500.0,
    source: str | None = None,
) -> NavigationState:
    """Lift a ground-truthed :class:`RealDataFrame` into a ``NavigationState``.

    Built DIRECTLY from GT -- there is no simulator state to convert. Missing
    optional fields fall back to sane defaults so the matcher/metrics stack can
    still run:

    * ``timestamp_s`` -> ``t_sec`` (falls back to the frame ``index``);
    * ``alt_m``       -> ``alt_m`` (falls back to ``default_alt_m`` so the camera
      GSD is still well-defined);
    * ``heading_deg`` -> ``heading_deg`` (falls back to ``0.0``).
    """
    t_sec = float(frame.timestamp_s) if frame.timestamp_s is not None else float(index)
    alt_m = float(frame.alt_m) if frame.alt_m is not None else float(default_alt_m)
    heading = float(frame.heading_deg) if frame.heading_deg is not None else 0.0
    return NavigationState(
        t_sec=t_sec,
        lat=float(frame.lat),
        lon=float(frame.lon),
        alt_m=alt_m,
        heading_deg=heading,
        source=source or f"dataset:{frame.sequence_id}" if frame.sequence_id else "dataset",
    )


def frames_to_nav_states(
    frames: Sequence[RealDataFrame],
    *,
    default_alt_m: float = 500.0,
    source: str | None = None,
) -> list[NavigationState]:
    """Vectorised :func:`frame_to_nav_state` over a sequence's frames (order
    preserved; index used as the timestamp fallback)."""
    return [
        frame_to_nav_state(f, index=i, default_alt_m=default_alt_m, source=source)
        for i, f in enumerate(frames)
    ]
