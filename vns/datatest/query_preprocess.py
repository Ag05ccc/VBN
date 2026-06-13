"""Query-only image preprocessing for real DataTest frames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageStat


@dataclass(frozen=True)
class QueryPreprocessOptions:
    """Controls for adapting real UAV frames to the satellite tile descriptor."""

    enabled: bool = False
    square: bool = True
    match_gsd: bool = True
    north_up: bool = True
    canvas_px: int = 256


class QueryImagePreprocessor:
    """Prepare only the matcher query, leaving UI/debug camera frames raw.

    The reference FAISS index stores 256x256 north-up satellite tiles. Real UAV
    photos are usually rectangular, yawed, and much higher GSD. This transform
    preserves the raw frame for display but gives the descriptor extractor a
    query image with comparable geometry:

    * pad to square instead of center-cropping away side FOV;
    * rotate by ``-heading`` so the query is north-up like map tiles;
    * paste the camera footprint onto a 256px tile-scale canvas using tile GSD.
    """

    def __init__(
        self,
        *,
        options: QueryPreprocessOptions,
        tile_gsd_m: float,
        fov_deg: float,
        fill: tuple[int, int, int] | None = None,
    ) -> None:
        self.options = options
        self.tile_gsd_m = float(tile_gsd_m)
        self.fov_deg = float(fov_deg)
        self.fill = fill
        self.last_debug: dict[str, Any] = {}

    def __call__(self, image: Any, state: Any) -> Any:
        if not self.options.enabled:
            return image

        img = _to_rgb(image)
        fill = self.fill or _mean_fill(img)
        original_size = img.size

        if self.options.square:
            img = _pad_to_square(img, fill)

        heading = float(getattr(state, "heading_deg", 0.0) or 0.0)
        if self.options.north_up and abs(heading) > 1e-6:
            img = img.rotate(
                -heading,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                fillcolor=fill,
            )

        target_size = img.size
        if self.options.match_gsd:
            target_size = self._target_scaled_size(img, state, original_size)
            img = img.resize(target_size, Image.Resampling.BICUBIC)
            img = _center_on_canvas(img, self.options.canvas_px, fill)

        self.last_debug = {
            "enabled": True,
            "original_size": original_size,
            "output_size": img.size,
            "scaled_size": target_size,
            "heading_deg": heading,
            "tile_gsd_m": self.tile_gsd_m,
        }
        return img

    def _target_scaled_size(
        self,
        img: Image.Image,
        state: Any,
        original_size: tuple[int, int],
    ) -> tuple[int, int]:
        if self.tile_gsd_m <= 0:
            return img.size
        alt_m = max(1.0, float(getattr(state, "alt_m", 0.0) or 0.0))
        footprint_w_m = 2.0 * alt_m * math.tan(math.radians(self.fov_deg) / 2.0)
        if original_size[0] <= 0:
            return img.size
        native_gsd_m = footprint_w_m / float(original_size[0])
        scaled_w = max(1, int(round(img.size[0] * native_gsd_m / self.tile_gsd_m)))
        scaled_h = max(1, int(round(img.size[1] * native_gsd_m / self.tile_gsd_m)))
        max_canvas = max(1, int(self.options.canvas_px))
        if scaled_w <= max_canvas and scaled_h <= max_canvas:
            return scaled_w, scaled_h
        scale = min(max_canvas / scaled_w, max_canvas / scaled_h)
        return max(1, int(round(scaled_w * scale))), max(1, int(round(scaled_h * scale)))


def _to_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


def _mean_fill(img: Image.Image) -> tuple[int, int, int]:
    stat = ImageStat.Stat(img)
    return tuple(int(max(0, min(255, round(v)))) for v in stat.mean[:3])


def _pad_to_square(img: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    out = Image.new("RGB", (side, side), fill)
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


def _center_on_canvas(
    img: Image.Image,
    canvas_px: int,
    fill: tuple[int, int, int],
) -> Image.Image:
    canvas_px = max(1, int(canvas_px))
    if img.size == (canvas_px, canvas_px):
        return img
    out = Image.new("RGB", (canvas_px, canvas_px), fill)
    w, h = img.size
    if w > canvas_px or h > canvas_px:
        left = max(0, (w - canvas_px) // 2)
        top = max(0, (h - canvas_px) // 2)
        img = img.crop((left, top, left + min(w, canvas_px), top + min(h, canvas_px)))
        w, h = img.size
    out.paste(img, ((canvas_px - w) // 2, (canvas_px - h) // 2))
    return out
