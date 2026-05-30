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
    # M6 — realistic camera synthesis
    "GaussianNoiseModel",
    "PoissonNoiseModel",
    "MotionBlurEffect",
    "VignettingEffect",
    "CameraSynthesis",
    "synthesize_from_pil",
    "make_synthesis_for_state",
    "PoseSource",
    "FrameSource",
    "RecordedPoseSource",
    "MapSynthFrameSource",
    "ExternalFrameSource",
    "LiveTelemetryPoseSource",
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
    if name in {"GaussianNoiseModel", "PoissonNoiseModel"}:
        from .sensor_models import GaussianNoiseModel, PoissonNoiseModel
        return {
            "GaussianNoiseModel": GaussianNoiseModel,
            "PoissonNoiseModel": PoissonNoiseModel,
        }[name]
    if name in {"MotionBlurEffect", "VignettingEffect"}:
        from .image_effects import MotionBlurEffect, VignettingEffect
        return {
            "MotionBlurEffect": MotionBlurEffect,
            "VignettingEffect": VignettingEffect,
        }[name]
    if name in {
        "CameraSynthesis",
        "synthesize_from_pil",
        "make_synthesis_for_state",
    }:
        from .camera_synthesis import (
            CameraSynthesis,
            make_synthesis_for_state,
            synthesize_from_pil,
        )
        return {
            "CameraSynthesis": CameraSynthesis,
            "synthesize_from_pil": synthesize_from_pil,
            "make_synthesis_for_state": make_synthesis_for_state,
        }[name]
    if name in {
        "PoseSource",
        "FrameSource",
        "RecordedPoseSource",
        "MapSynthFrameSource",
        "ExternalFrameSource",
        "LiveTelemetryPoseSource",
    }:
        from .frame_source import (
            ExternalFrameSource,
            FrameSource,
            LiveTelemetryPoseSource,
            MapSynthFrameSource,
            PoseSource,
            RecordedPoseSource,
        )
        return {
            "PoseSource": PoseSource,
            "FrameSource": FrameSource,
            "RecordedPoseSource": RecordedPoseSource,
            "MapSynthFrameSource": MapSynthFrameSource,
            "ExternalFrameSource": ExternalFrameSource,
            "LiveTelemetryPoseSource": LiveTelemetryPoseSource,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
