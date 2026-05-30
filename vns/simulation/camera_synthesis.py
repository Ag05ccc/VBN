"""
Realistic synthetic-camera composition helper (M6).

This module wraps the existing ``CameraModel.render()`` (which returns a
pixel-perfect, geometry-only PIL Image) and chains *sensor realism* on top:

    render() -> PIL Image -> np.ndarray (H, W, 3 uint8)
              -> sensor noise model(s)          (opt-in)
              -> image effect(s)                (opt-in)
              -> PIL Image (same size/mode)

It does **not** modify ``CameraModel`` — it only consumes its output.  This
keeps matchers agnostic: the return value is still a PIL Image identical in
size/format to the geometry-only render.

Design
------
* Noise and effects are entirely opt-in.  With no models/effects configured the
  output is the unmodified render (still round-tripped through numpy so the
  contract is uniform).
* The same integer ``seed`` makes the whole pipeline deterministic.  Multiple
  noise models are decorrelated by deriving a per-model seed offset.
* Effects (motion blur, vignetting) are applied *after* noise, matching the
  physical order: the sensor integrates a blurred scene, then read noise is
  added — but for the minimal realism path (Gaussian noise + motion blur) the
  ordering is configurable via ``effects`` ordering and noise-first default,
  which is adequate for matching validation.

Construction helpers are provided to build a synthesis config straight from a
``UAVState`` (using its velocity for motion blur).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from .sensor_models import GaussianNoiseModel
from .image_effects import MotionBlurEffect

__all__ = [
    "NoiseModel",
    "ImageEffect",
    "CameraSynthesis",
    "synthesize_from_pil",
    "make_synthesis_for_state",
]


class NoiseModel(Protocol):
    """Structural type for sensor noise models (see ``sensor_models``)."""

    def apply(self, img: np.ndarray, seed: int | None = ...) -> np.ndarray: ...


class ImageEffect(Protocol):
    """Structural type for image effects (see ``image_effects``)."""

    def apply(self, img: np.ndarray) -> np.ndarray: ...


def _pil_to_ndarray(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"))
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _ndarray_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")


def synthesize_from_pil(
    img: Image.Image,
    noise_models: Sequence[NoiseModel] = (),
    effects: Sequence[ImageEffect] = (),
    seed: int | None = None,
) -> Image.Image:
    """Apply noise models then effects to a PIL render, returning a PIL image.

    The geometry/footprint is unchanged: the output image has the same size and
    RGB mode as the input.  Deterministic for a fixed ``seed``.
    """
    arr = _pil_to_ndarray(img)

    for i, model in enumerate(noise_models):
        # Derive a stable, decorrelated per-model seed when a base seed is set.
        model_seed = None if seed is None else int(seed) + 1009 * i
        arr = model.apply(arr, seed=model_seed)

    for effect in effects:
        arr = effect.apply(arr)

    return _ndarray_to_pil(arr)


@dataclass
class CameraSynthesis:
    """
    Reusable container of opt-in noise models and effects.

    Wraps a ``CameraModel``-style ``render()`` call: you pass the *rendered*
    PIL Image to :meth:`apply`, or use :meth:`render` to call the model and
    post-process in one step.  ``CameraModel`` itself is never modified.
    """

    noise_models: list[NoiseModel] = field(default_factory=list)
    effects: list[ImageEffect] = field(default_factory=list)
    seed: int | None = None

    def apply(self, img: Image.Image | None) -> Image.Image | None:
        """Post-process a rendered PIL image (or pass through ``None``)."""
        if img is None:
            return None
        return synthesize_from_pil(
            img,
            noise_models=self.noise_models,
            effects=self.effects,
            seed=self.seed,
        )

    def render(self, camera_model, *args, **kwargs) -> Image.Image | None:
        """Call ``camera_model.render(*args, **kwargs)`` and post-process it.

        ``camera_model`` is duck-typed: any object with a ``render`` method
        returning a PIL Image (or ``None``) works.  The geometric render is
        delegated entirely to the model; this method only adds realism.
        """
        rendered = camera_model.render(*args, **kwargs)
        return self.apply(rendered)


def make_synthesis_for_state(
    state,
    *,
    gsd_m: float = 1.0,
    dt: float | None = None,
    gaussian_sigma: float | None = 5.0,
    motion_blur: bool = True,
    seed: int | None = None,
) -> CameraSynthesis:
    """Build a :class:`CameraSynthesis` from a ``UAVState`` (minimal realism).

    Uses the state's horizontal velocity (``vel_east_ms`` / ``vel_north_ms``)
    and an exposure time ``dt`` to configure motion blur, plus optional
    Gaussian noise.  These are the primary-path effects per the M6 plan;
    Poisson noise and vignetting remain opt-in and are not added here.

    Parameters
    ----------
    state          : object with ``vel_east_ms`` and ``vel_north_ms`` fields
                     (e.g. ``UAVState``).
    gsd_m          : ground sampling distance of the *rendered* frame, used to
                     convert metric blur length to pixels.
    dt             : exposure / integration time (s).  If ``None``, falls back
                     to ``getattr(state, 't_sec', 0.0)`` is **not** used; a
                     ``None`` dt simply disables motion blur.
    gaussian_sigma : Gaussian noise sigma, or ``None`` to skip noise.
    motion_blur    : whether to add a motion-blur effect from the velocity.
    seed           : base seed for deterministic noise.
    """
    noise_models: list[NoiseModel] = []
    if gaussian_sigma is not None and gaussian_sigma > 0:
        noise_models.append(GaussianNoiseModel(sigma=gaussian_sigma))

    effects: list[ImageEffect] = []
    if motion_blur and dt is not None and dt > 0:
        effects.append(
            MotionBlurEffect(
                vel_east_ms=float(getattr(state, "vel_east_ms", 0.0)),
                vel_north_ms=float(getattr(state, "vel_north_ms", 0.0)),
                dt=float(dt),
                gsd_m=float(gsd_m),
            )
        )

    return CameraSynthesis(noise_models=noise_models, effects=effects, seed=seed)
