"""
Pose-driven, source-agnostic frame harness (M6).

This module is the heart of the M6 "fully realistic simulation test": it
decouples *where the camera is* (pose) from *how the frame is produced*
(frame source), so the same test/benchmark code can drive either a frame
rendered from the satellite mosaic or a pre-rendered frame coming out of an
external simulator (Gazebo / Unreal Engine / AirSim).

Two abstractions
----------------
``PoseSource``
    Yields :class:`~vns.communication.messages.NavigationState` poses (a full
    6-DOF pose: position + heading/pitch/roll, plus velocity for motion blur).
    ``NavigationState`` is reused deliberately: M4's telemetry layer emits the
    same type, so the live SITL/autopilot path (see ``LiveTelemetryPoseSource``
    below) plugs in later with no rework.

``FrameSource``
    ``get_frame(pose) -> PIL.Image | None``.  Given a pose, return the camera
    frame for it.  Two concrete implementations:

    * :class:`MapSynthFrameSource` — renders from the satellite mosaic via the
      existing ``CameraModel`` and applies optional realism (noise/blur) via
      the M6 ``CameraSynthesis`` composition helper.  This is the current path.
    * :class:`ExternalFrameSource` — loads PRE-RENDERED frames from a directory
      produced by an external simulator, keyed by frame index or by timestamp.
      Realism effects are optional (these frames may already be photoreal), so
      they are skipped by default.

Neither class modifies ``CameraModel`` — ``MapSynthFrameSource`` only *calls*
it (directly or through ``CameraSynthesis``).
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Protocol, Sequence, runtime_checkable

from PIL import Image

from vns.communication.messages import NavigationState

__all__ = [
    "PoseSource",
    "FrameSource",
    "RecordedPoseSource",
    "MapSynthFrameSource",
    "ExternalFrameSource",
    "RealImageFrameSource",
    "LiveTelemetryPoseSource",
]


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class PoseSource(Protocol):
    """A stream of 6-DOF poses as :class:`NavigationState` objects.

    Iterating a ``PoseSource`` yields poses in temporal order.  The same source
    abstraction covers recorded fixtures (now) and live telemetry (later) — see
    :class:`LiveTelemetryPoseSource`.
    """

    def __iter__(self) -> Iterator[NavigationState]: ...


@runtime_checkable
class FrameSource(Protocol):
    """Produces a camera frame for a given pose.

    Returns a ``PIL.Image`` (RGB) or ``None`` when no frame is available for
    that pose (e.g. the pose falls outside the mosaic, or no external frame
    matches the timestamp/index).
    """

    def get_frame(self, pose: NavigationState) -> Image.Image | None: ...


# ---------------------------------------------------------------------------
# Pose sources
# ---------------------------------------------------------------------------


class RecordedPoseSource:
    """Replay a fixed list of poses (a recorded/fixture trajectory).

    Accepts either ready-made :class:`NavigationState` objects or simulator
    state objects (e.g. ``UAVState``); the latter are converted via
    ``NavigationState.from_sim_state``.  Poses are yielded in the order given.

    Parameters
    ----------
    poses  : iterable of ``NavigationState`` or sim-state objects.
    source : ``source`` label used when converting sim states (ignored for
             objects that are already ``NavigationState``).
    """

    def __init__(self, poses: Iterable, source: str = "simulation") -> None:
        self._source = source
        self._poses: list[NavigationState] = [
            self._coerce(p, source) for p in poses
        ]

    @staticmethod
    def _coerce(pose, source: str) -> NavigationState:
        if isinstance(pose, NavigationState):
            return pose
        return NavigationState.from_sim_state(pose, source=source)

    @classmethod
    def from_sim_states(
        cls, states: Iterable, source: str = "simulation"
    ) -> "RecordedPoseSource":
        """Build directly from simulator states (e.g. a JSBSim trajectory)."""
        return cls(states, source=source)

    def __iter__(self) -> Iterator[NavigationState]:
        return iter(self._poses)

    def __len__(self) -> int:
        return len(self._poses)

    @property
    def poses(self) -> list[NavigationState]:
        return list(self._poses)


@dataclass
class LiveTelemetryPoseSource:
    """FUTURE SEAM — live pose stream fed by M4's ``TelemetryRouter``.

    This is an interface stub only; it is intentionally **not implemented**
    now.  When M4 lands, its telemetry layer will emit ``NavigationState``
    messages (same type as :class:`RecordedPoseSource` yields), so this class
    will subscribe to a ``TelemetryRouter`` and forward each received state as
    a pose.  Because both this and ``RecordedPoseSource`` satisfy the
    :class:`PoseSource` protocol, swapping recorded → live requires no change
    to :class:`MapSynthFrameSource` / :class:`ExternalFrameSource` or to the
    test harness driving them.

    Expected wiring (do not rely on this yet)::

        router = TelemetryRouter(...)          # from M4
        pose_src = LiveTelemetryPoseSource(router)
        frame_src = MapSynthFrameSource(mosaic, camera)
        for pose in pose_src:                  # blocks on live telemetry
            frame = frame_src.get_frame(pose)
            ...

    Parameters
    ----------
    router : the M4 ``TelemetryRouter`` instance (typed loosely as the M4
             module does not exist in this worktree).
    """

    router: object = None

    def __iter__(self) -> Iterator[NavigationState]:
        raise NotImplementedError(
            "LiveTelemetryPoseSource is a future seam for M4's TelemetryRouter "
            "and is not implemented yet. Use RecordedPoseSource for recorded "
            "or fixture trajectories."
        )


# ---------------------------------------------------------------------------
# Frame sources
# ---------------------------------------------------------------------------


class MapSynthFrameSource:
    """Render a frame from the satellite mosaic for a pose, with realism.

    Pipeline per pose::

        NavigationState -> CameraModel.render(lat, lon, alt, heading, pitch, roll)
                        -> [optional] CameraSynthesis (noise + effects)
                        -> PIL.Image

    The geometric render is delegated entirely to the existing
    ``CameraModel`` (never modified here).  Realism is opt-in: pass a
    pre-built ``CameraSynthesis``, or set ``synthesis=None`` (default) for a
    clean geometry-only frame.  When ``synthesis`` is callable-as-a-factory
    (a function ``pose -> CameraSynthesis``) a per-pose synthesis is built so
    motion blur can track the pose's instantaneous velocity.

    Parameters
    ----------
    mosaic   : a ``TileMosaic`` (duck-typed; only passed to ``CameraModel``).
    camera   : a ``CameraModel`` (duck-typed; must expose ``render(...)``).
    synthesis : optional realism. One of
                  * ``None``            — geometry only (no noise/effects),
                  * a ``CameraSynthesis`` — applied to every frame,
                  * a callable ``pose -> CameraSynthesis`` — built per pose
                    (e.g. ``make_synthesis_for_state`` bound with gsd/dt/seed).
    """

    def __init__(self, mosaic, camera, synthesis=None) -> None:
        self.mosaic = mosaic
        self.camera = camera
        self.synthesis = synthesis

    def get_frame(self, pose: NavigationState) -> Image.Image | None:
        rendered = self.camera.render(
            self.mosaic,
            pose.lat,
            pose.lon,
            pose.alt_m,
            pose.heading_deg,
            pose.pitch_deg,
            pose.roll_deg,
        )
        if rendered is None:
            return None

        synth = self.synthesis
        if synth is None:
            return rendered
        if callable(synth) and not hasattr(synth, "apply"):
            # A factory: build a pose-specific synthesis (velocity-aware blur).
            synth = synth(pose)
        return synth.apply(rendered)


# Recognised image extensions for external frame directories.
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
# Trailing integer at the end of a stem, e.g. "frame_0042" -> 42.
_TRAILING_INT_RE = re.compile(r"(\d+)\s*$")


class ExternalFrameSource:
    """Load PRE-RENDERED frames from an external simulator output directory.

    This realises "test with images from a sim environment" (Gazebo / Unreal
    Engine / AirSim): an external renderer writes one image per frame into a
    directory, and this source serves them back keyed by either the pose's
    frame index or its timestamp.

    Keying modes (``key``)
    ----------------------
    ``"index"`` (default)
        Frames are served by **sequential call order**: the *i*-th call to
        :meth:`get_frame` returns the *i*-th image (files are sorted by the
        trailing integer in their stem, falling back to lexicographic order).
        This is the simplest contract for a recorded trajectory replayed in
        lockstep with an external render of the same trajectory.

    ``"timestamp"``
        Each filename stem is parsed as a timestamp in seconds (e.g.
        ``"12.500.png"`` -> t = 12.5), and :meth:`get_frame` returns the frame
        whose timestamp is nearest to ``pose.t_sec`` (within ``tolerance_s`` if
        given; otherwise the nearest neighbour unconditionally).

    Realism effects are *optional* and skipped by default — external frames are
    assumed already realistic.  Pass a ``CameraSynthesis`` via ``synthesis`` to
    layer extra noise/effects on top.

    Parameters
    ----------
    directory  : directory containing the pre-rendered image files.
    key        : ``"index"`` or ``"timestamp"`` (see above).
    tolerance_s: for ``key="timestamp"``, max allowed |Δt| to accept a match;
                 ``None`` accepts the nearest frame regardless of distance.
    pattern    : optional glob to restrict which files are loaded
                 (default: every recognised image extension).
    synthesis  : optional ``CameraSynthesis`` applied to each loaded frame
                 (default ``None`` -> frames are returned unmodified).
    """

    def __init__(
        self,
        directory: str | Path,
        key: str = "index",
        tolerance_s: float | None = None,
        pattern: str | None = None,
        synthesis=None,
    ) -> None:
        if key not in ("index", "timestamp"):
            raise ValueError(f"key must be 'index' or 'timestamp', got {key!r}")
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"frame directory not found: {self.directory}")
        self.key = key
        self.tolerance_s = None if tolerance_s is None else float(tolerance_s)
        self.synthesis = synthesis

        self._files = self._discover(pattern)
        if not self._files:
            raise FileNotFoundError(
                f"no image frames found in {self.directory} "
                f"(pattern={pattern!r}, exts={_IMAGE_EXTS})"
            )

        self._cursor = 0  # for index keying
        if self.key == "timestamp":
            # Parse + sort by timestamp once; keep parallel arrays for bisect.
            stamped = sorted(
                (self._parse_timestamp(f), f) for f in self._files
            )
            self._timestamps = [t for t, _ in stamped]
            self._files = [f for _, f in stamped]

    # -- discovery -------------------------------------------------------

    def _discover(self, pattern: str | None) -> list[Path]:
        if pattern is not None:
            files = [p for p in self.directory.glob(pattern) if p.is_file()]
        else:
            files = [
                p
                for p in self.directory.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            ]
        # Sort by trailing integer in the stem when present, else lexicographic.
        def _sort_key(p: Path):
            m = _TRAILING_INT_RE.search(p.stem)
            return (0, int(m.group(1))) if m else (1, p.name)

        return sorted(files, key=_sort_key)

    @staticmethod
    def _parse_timestamp(path: Path) -> float:
        """Parse a float timestamp from a filename stem (e.g. '12.500')."""
        try:
            return float(path.stem)
        except ValueError as exc:
            raise ValueError(
                f"cannot parse a float timestamp from filename {path.name!r}; "
                "use key='index' or name files like '<seconds>.png'"
            ) from exc

    # -- protocol --------------------------------------------------------

    def __len__(self) -> int:
        return len(self._files)

    def reset(self) -> None:
        """Rewind the index cursor (for ``key='index'``)."""
        self._cursor = 0

    def get_frame(self, pose: NavigationState) -> Image.Image | None:
        if self.key == "index":
            path = self._frame_by_index()
        else:
            path = self._frame_by_timestamp(pose.t_sec)
        if path is None:
            return None
        return self._load(path)

    # -- keying ----------------------------------------------------------

    def _frame_by_index(self) -> Path | None:
        if self._cursor >= len(self._files):
            return None
        path = self._files[self._cursor]
        self._cursor += 1
        return path

    def _frame_by_timestamp(self, t_sec: float) -> Path | None:
        ts = self._timestamps
        # Nearest-neighbour search over sorted timestamps.
        pos = bisect.bisect_left(ts, t_sec)
        candidates = []
        if pos < len(ts):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)
        best = min(candidates, key=lambda i: abs(ts[i] - t_sec))
        if self.tolerance_s is not None and abs(ts[best] - t_sec) > self.tolerance_s:
            return None
        return self._files[best]

    # -- loading ---------------------------------------------------------

    def _load(self, path: Path) -> Image.Image:
        img = Image.open(path).convert("RGB")
        # Force the lazy PIL load so the file handle is released and the image
        # is fully materialised (matchers expect an in-memory frame).
        img.load()
        if self.synthesis is not None:
            out = self.synthesis.apply(img)
            if out is not None:
                return out
        return img


class RealImageFrameSource:
    """Serve REAL captured frames keyed by pose (Track-B real-data benchmark).

    A thin sibling of :class:`ExternalFrameSource`: instead of discovering files
    in a directory, it is handed an explicit, ordered list of image paths (one
    per ground-truthed pose, in the SAME order the matching ``RecordedPoseSource``
    yields poses).

    Two keying modes:

    * ``timestamps`` given (one ``t_sec`` per path, the SAME values the paired
      ``NavigationState`` trajectory carries): :meth:`get_frame` returns the
      frame whose timestamp is nearest ``pose.t_sec`` -- IDEMPOTENT per pose,
      independent of how many times or in what order consumers call it. This is
      REQUIRED for fusion/high_rate replays, where the matcher and the coast
      tracker both pull frames and the number of pulls per step varies (a
      self-advancing cursor desynchronises the stream by one step per fix --
      the F1 frame/pose sync bug).
    * no ``timestamps`` (legacy): the *i*-th call returns the *i*-th capture,
      valid ONLY when exactly one consumer pulls exactly once per pose.

    It satisfies the :class:`FrameSource` Protocol (``get_frame(pose) -> Image |
    None``) so it drops straight into ``match_frame(..., frame_source=...)`` and
    the proven matcher dispatch -- the frame is a real capture rather than a
    mosaic crop, everything downstream is unchanged.

    Unreadable / missing files yield ``None`` for that pose (the runner records a
    skipped frame) rather than aborting the whole sequence.

    Parameters
    ----------
    image_paths : ordered image paths, one per pose. Built by the runner from a
                  :class:`~vns.datasets.base.DatasetSequence`'s frames.
    synthesis   : optional ``CameraSynthesis`` applied to each loaded frame
                  (default ``None`` -> frames returned unmodified). Real captures
                  are already realistic, so this is rarely used.
    """

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        synthesis=None,
        timestamps: Sequence[float] | None = None,
    ) -> None:
        self._paths = [Path(p) for p in image_paths]
        self.synthesis = synthesis
        self._cursor = 0
        if timestamps is None:
            self._timestamps: list[float] | None = None
        else:
            if len(timestamps) != len(self._paths):
                raise ValueError(
                    f"timestamps ({len(timestamps)}) and image_paths ({len(self._paths)}) "
                    "must pair 1:1"
                )
            order = sorted(range(len(self._paths)), key=lambda i: float(timestamps[i]))
            self._paths = [self._paths[i] for i in order]
            self._timestamps = [float(timestamps[i]) for i in order]

    def __len__(self) -> int:
        return len(self._paths)

    def reset(self) -> None:
        """Rewind to the first frame (replay the sequence again)."""
        self._cursor = 0

    @property
    def paths(self) -> list[Path]:
        return list(self._paths)

    def get_frame(self, pose: NavigationState) -> Image.Image | None:
        path = self._path_for(pose)
        if path is None or not path.exists():
            return None
        try:
            img = Image.open(path).convert("RGB")
            img.load()
        except (OSError, ValueError):
            return None
        if self.synthesis is not None:
            out = self.synthesis.apply(img)
            if out is not None:
                return out
        return img

    def _path_for(self, pose: NavigationState) -> Path | None:
        t = getattr(pose, "t_sec", None)
        if self._timestamps is not None and t is not None:
            ts = self._timestamps
            pos = bisect.bisect_left(ts, float(t))
            candidates = [i for i in (pos, pos - 1) if 0 <= i < len(ts)]
            if not candidates:
                return None
            best = min(candidates, key=lambda i: abs(ts[i] - float(t)))
            return self._paths[best]
        # legacy lockstep cursor (single consumer, one pull per pose)
        if self._cursor >= len(self._paths):
            return None
        path = self._paths[self._cursor]
        self._cursor += 1
        return path
