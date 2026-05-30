"""Real-data dataset adapters for the Track-B real-image benchmark.

This package turns a *captured* aerial dataset (UAV-VisLoc, AerialVL, ...) into
the same boundary objects the synthetic pipeline already speaks:

* :class:`~vns.datasets.base.RealDataFrame`   -- one ground-truthed query frame.
* :class:`~vns.datasets.base.DatasetSequence` -- an ordered run of frames + its
  shipped reference satellite map.
* :func:`~vns.datasets.base.frame_to_nav_state` -- build a
  :class:`~vns.communication.messages.NavigationState` DIRECTLY from GT (not via
  ``from_sim_state``), so the proven matcher + metrics stack can be fed real
  captures instead of synthetic mosaic crops.

Adapters implement the :class:`~vns.datasets.base.DatasetAdapter` Protocol and
are intentionally tolerant: real archives vary, and the AerialVL layout in
particular is confirmed only on unzip (see :mod:`vns.datasets.aerial_vl`).
"""

from __future__ import annotations

from vns.datasets.base import (
    DatasetAdapter,
    DatasetSequence,
    RealDataFrame,
    frame_to_nav_state,
)

__all__ = [
    "DatasetAdapter",
    "DatasetSequence",
    "RealDataFrame",
    "frame_to_nav_state",
]
