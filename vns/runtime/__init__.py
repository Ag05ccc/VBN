"""Headless VBN runtime APIs.

Atlas and other debug frontends should consume this package instead of owning
localization logic.
"""

from .events import PositionEstimate, RuntimeCandidate, TestFlightEvent
from .footprint import camera_footprint_polygon
from .test_flight import TestFlightOptions, TestFlightRunner, TestFlightRunResult

__all__ = [
    "PositionEstimate",
    "RuntimeCandidate",
    "TestFlightEvent",
    "camera_footprint_polygon",
    "TestFlightOptions",
    "TestFlightRunner",
    "TestFlightRunResult",
]
