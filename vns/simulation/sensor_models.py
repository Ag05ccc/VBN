"""
Sensor noise models for synthetic camera realism (M6).

Each model takes an (H, W, 3) uint8 RGB image plus an optional integer
``seed`` and returns a new (H, W, 3) uint8 RGB image with values clipped to
[0, 255].  Models are *deterministic* for a fixed seed: calling ``apply`` with
the same input and seed always yields the same output.

These models operate purely in pixel space and are designed to be chained
after all geometric transforms (i.e. on ``CameraModel.render()`` output).  See
``camera_synthesis.py`` for the composition helper.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GaussianNoiseModel", "PoissonNoiseModel"]


def _validate_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Validate and return a contiguous (H, W, 3) uint8 array."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"expected an (H, W, 3) image, got shape {arr.shape!r}"
        )
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got dtype {arr.dtype!r}")
    return arr


class GaussianNoiseModel:
    """
    Additive zero-mean Gaussian sensor noise.

    Parameters
    ----------
    sigma : standard deviation of the added noise, in pixel intensity units
            (same scale as the [0, 255] uint8 image).

    The noise is unbiased (mean 0), so over many samples the expected pixel
    value is unchanged except for the bias introduced by clipping at the
    [0, 255] boundaries.
    """

    def __init__(self, sigma: float = 5.0) -> None:
        if sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        self.sigma = float(sigma)

    def apply(self, img: np.ndarray, seed: int | None = None) -> np.ndarray:
        arr = _validate_uint8_rgb(img)
        if self.sigma == 0.0:
            return arr.copy()
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, self.sigma, size=arr.shape)
        noisy = arr.astype(np.float64) + noise
        # Round (not truncate) before casting: plain astype(uint8) floors and
        # would inject a systematic ~0.5 DN downward bias, breaking the
        # unbiasedness contract.
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


class PoissonNoiseModel:
    """
    Shot (Poisson) noise — the dominant noise source in photon-limited
    imaging.

    Parameters
    ----------
    scale : photon-count scaling factor.  Each pixel intensity ``v`` (in
            [0, 255]) is treated as an expected photon count ``v * scale``;
            the realised count is drawn from a Poisson distribution and
            divided back by ``scale``.  Larger ``scale`` -> more photons ->
            relatively less noise (variance scales as 1/scale for fixed mean
            intensity).  ``scale = 1.0`` gives variance equal to the mean
            intensity (the textbook Poisson relationship).

    For a pixel with intensity ``v`` the output has mean ``v`` and variance
    ``v / scale`` (before clipping), so noise grows with brightness — the
    signature of true shot noise.
    """

    def __init__(self, scale: float = 1.0) -> None:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.scale = float(scale)

    def apply(self, img: np.ndarray, seed: int | None = None) -> np.ndarray:
        arr = _validate_uint8_rgb(img)
        rng = np.random.default_rng(seed)
        lam = arr.astype(np.float64) * self.scale
        sampled = rng.poisson(lam).astype(np.float64) / self.scale
        return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
