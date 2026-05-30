"""Simulation helpers with lazy imports for optional heavy dependencies."""

__all__ = [
    "TileMosaic",
    "CameraModel",
    "JSBSimRunner",
    "KinematicRunner",
    "UAVState",
    "ROUTE_BUILDERS",
    "rectangular_route",
    "diagonal_route",
    "lawnmower_route",
    "figure8_route",
    "cross_route",
]


def __getattr__(name):
    if name == "TileMosaic":
        from .mosaic import TileMosaic
        return TileMosaic
    if name == "CameraModel":
        from .camera_model import CameraModel
        return CameraModel
    if name in {"JSBSimRunner", "KinematicRunner", "UAVState"}:
        from .jsbsim_runner import JSBSimRunner, KinematicRunner, UAVState
        return {
            "JSBSimRunner": JSBSimRunner,
            "KinematicRunner": KinematicRunner,
            "UAVState": UAVState,
        }[name]
    if name in {
        "ROUTE_BUILDERS",
        "rectangular_route",
        "diagonal_route",
        "lawnmower_route",
        "figure8_route",
        "cross_route",
    }:
        from .routes import (
            ROUTE_BUILDERS,
            cross_route,
            diagonal_route,
            figure8_route,
            lawnmower_route,
            rectangular_route,
        )
        return {
            "ROUTE_BUILDERS": ROUTE_BUILDERS,
            "rectangular_route": rectangular_route,
            "diagonal_route": diagonal_route,
            "lawnmower_route": lawnmower_route,
            "figure8_route": figure8_route,
            "cross_route": cross_route,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
