"""
Pixel-space image effects for synthetic camera realism (M6).

Two opt-in effects:

* ``MotionBlurEffect`` — directional blur derived from the UAV's horizontal
  velocity and the frame exposure/integration time, applied as a 1-D box
  kernel oriented along the motion direction (``cv2.filter2D``).  The kernel
  length is clamped to ``min(H, W)`` so it never exceeds the image, and the
  convolution uses a reflecting border so edges stay well-defined.

* ``VignettingEffect`` — radial brightness falloff following the classic
  ``cos^4`` optical law, darkening the corners relative to the centre.

Each effect exposes ``__init__(params...)`` and ``apply(img) -> img`` where
``img`` is an (H, W, 3) uint8 RGB array and the return is a new array of the
same shape/dtype with values in [0, 255].  Effects are geometry-preserving:
the image footprint (size) is unchanged.
"""

from __future__ import annotations

import numpy as np
import cv2

__all__ = ["MotionBlurEffect", "VignettingEffect"]


def _validate_uint8_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"expected an (H, W, 3) image, got shape {arr.shape!r}"
        )
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got dtype {arr.dtype!r}")
    return arr


class MotionBlurEffect:
    """
    Directional (linear) motion blur from horizontal UAV velocity.

    The blur length in metres is ``speed * dt``; converted to pixels via the
    ground sampling distance ``gsd_m`` (metres/pixel).  The resulting 1-D
    kernel sums to 1.0 (energy-preserving), is oriented along the velocity
    vector, and is clamped to ``min(H, W)`` pixels.

    Parameters
    ----------
    vel_east_ms  : eastward velocity component (m/s).
    vel_north_ms : northward velocity component (m/s).
    dt           : exposure / integration time (s).
    gsd_m        : ground sampling distance (metres per pixel) used to convert
                   the metric blur length into pixels.  Defaults to 1.0, in
                   which case ``speed * dt`` is interpreted directly in pixels.
    """

    def __init__(
        self,
        vel_east_ms: float = 0.0,
        vel_north_ms: float = 0.0,
        dt: float = 0.0,
        gsd_m: float = 1.0,
    ) -> None:
        if gsd_m <= 0:
            raise ValueError(f"gsd_m must be positive, got {gsd_m}")
        if dt < 0:
            raise ValueError(f"dt must be non-negative, got {dt}")
        self.vel_east_ms = float(vel_east_ms)
        self.vel_north_ms = float(vel_north_ms)
        self.dt = float(dt)
        self.gsd_m = float(gsd_m)

    def _blur_length_px(self) -> float:
        speed = float(np.hypot(self.vel_east_ms, self.vel_north_ms))
        return speed * self.dt / self.gsd_m

    @staticmethod
    def _line_kernel(length_px: int, angle_rad: float) -> np.ndarray:
        """Build an (n, n) kernel with a 1-px-wide line through the centre.

        The line is oriented at ``angle_rad`` (image-plane angle, 0 = +x /
        rightward).  The kernel is normalised to sum to 1.0.
        """
        n = int(length_px)
        if n < 1:
            n = 1
        if n % 2 == 0:  # force odd so the kernel has a well-defined centre
            n += 1
        kernel = np.zeros((n, n), dtype=np.float64)
        c = n // 2
        half = (n - 1) / 2.0
        dx = np.cos(angle_rad)
        dy = np.sin(angle_rad)
        # Sample points along the line and rasterise to the nearest cell.
        steps = np.linspace(-half, half, n)
        for s in steps:
            x = int(round(c + s * dx))
            y = int(round(c + s * dy))
            x = min(max(x, 0), n - 1)
            y = min(max(y, 0), n - 1)
            kernel[y, x] = 1.0
        total = kernel.sum()
        if total == 0:  # degenerate guard (should not happen)
            kernel[c, c] = 1.0
            total = 1.0
        return kernel / total

    def apply(self, img: np.ndarray) -> np.ndarray:
        arr = _validate_uint8_rgb(img)
        h, w = arr.shape[:2]

        length = self._blur_length_px()
        # Round to an integer kernel extent; below ~1.5 px there is no blur.
        n = int(round(length))
        if n < 2:
            return arr.copy()

        # Clamp kernel extent to the image so it never exceeds the frame.
        n = min(n, h, w)
        if n < 2:
            return arr.copy()

        # Image-plane angle of the motion vector.  Image y axis points down,
        # so a northward (positive vel_north) motion is upward (negative y).
        angle_rad = float(np.arctan2(-self.vel_north_ms, self.vel_east_ms))
        kernel = self._line_kernel(n, angle_rad)

        blurred = cv2.filter2D(
            arr, ddepth=-1, kernel=kernel.astype(np.float32),
            borderType=cv2.BORDER_REFLECT_101,
        )
        # cv2.filter2D on a uint8 input already rounds internally; clip guards
        # against any out-of-range overshoot from float accumulation.
        return np.clip(blurred, 0, 255).astype(np.uint8)


class VignettingEffect:
    """
    Radial brightness falloff following the optical ``cos^4(theta)`` law.

    At a normalised radius ``r in [0, 1]`` from the image centre (1 = farthest
    corner), the brightness gain is ``cos(strength * r * pi/2) ** 4``, so the
    centre stays at full brightness and the corners darken smoothly.  With
    ``strength = 1.0`` the extreme corner reaches gain 0; smaller values give a
    milder effect.

    Parameters
    ----------
    strength : vignetting strength in [0, 1].  0 disables the effect; 1 gives
               the strongest (corner-to-black) falloff.
    """

    def __init__(self, strength: float = 0.5) -> None:
        if not (0.0 <= strength <= 1.0):
            raise ValueError(f"strength must be in [0, 1], got {strength}")
        self.strength = float(strength)

    def _gain_map(self, h: int, w: int) -> np.ndarray:
        ys = np.linspace(-1.0, 1.0, h)
        xs = np.linspace(-1.0, 1.0, w)
        gx, gy = np.meshgrid(xs, ys)
        # Normalised radius: 1.0 at the farthest corner.
        r = np.sqrt(gx ** 2 + gy ** 2) / np.sqrt(2.0)
        theta = self.strength * r * (np.pi / 2.0)
        gain = np.cos(theta) ** 4
        return np.clip(gain, 0.0, 1.0)

    def apply(self, img: np.ndarray) -> np.ndarray:
        arr = _validate_uint8_rgb(img)
        if self.strength == 0.0:
            return arr.copy()
        h, w = arr.shape[:2]
        gain = self._gain_map(h, w)[:, :, None]  # (H, W, 1)
        out = arr.astype(np.float64) * gain
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
