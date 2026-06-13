"""Cross-view geo-localization (CVGL) descriptor extractors.

Adapters that wrap externally-trained drone<->satellite retrieval models in the
same extractor contract the rest of the pipeline already consumes
(``extract_one`` / ``extract_files`` / ``metadata`` / ``embed_dim``), so they
drop into ``build_descriptor_extractor`` next to the DINOv3-VLAD default:

- :class:`TimmGlobalExtractor` -- Sample4Geo / Game4Loc style models: a plain
  timm backbone trained with (weighted) InfoNCE so one pooled, L2-normalized
  embedding per image places a drone query next to its satellite tile. Both
  view arms share weights, so ONE extractor serves tiles and queries.
- :class:`AnyLocVladExtractor` -- AnyLoc's zero-shot DINOv2 ViT-G patch
  features + VLAD against a pre-built domain vocabulary (aerial). Needs the
  AnyLoc repo under ``third_party/AnyLoc`` and a downloaded vocabulary.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from vns.features.dinov3_extractor import _resolve_device

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _NoopHookHandle:
    def remove(self) -> None:
        return None


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


def _load_checkpoint_state(checkpoint_path: Path) -> dict[str, Any]:
    """Load a training checkpoint and unwrap the usual nesting/prefixes."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    state = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state.items()
    }
    # Sample4Geo/Game4Loc checkpoints store the shared timm backbone as
    # ``self.model`` -> flat "model.*" keys (plus extras like logit_scale).
    # Strip the prefix when it's the dominant layout so the keys line up with
    # a bare timm model.
    n_prefixed = sum(1 for k in state if k.startswith("model."))
    if n_prefixed >= max(1, len(state) // 2):
        state = {
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in state.items()
        }
    return state


class TimmGlobalExtractor:
    """Global-descriptor extractor over a timm backbone (Game4Loc/Sample4Geo)."""

    def __init__(
        self,
        model_name: str,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 16,
        input_size: int = 384,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        backbone_tag: str = "game4loc",
    ) -> None:
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - env guard
            raise ImportError("TimmGlobalExtractor requires `timm`.") from exc

        from torchvision import transforms

        self.model_name = model_name
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.batch_size = batch_size
        self.input_size = input_size
        self.backbone_tag = backbone_tag
        self.device = _resolve_device(device)

        logger.info("Loading %s (%s) on %s ...", model_name, backbone_tag, self.device)
        create_kwargs: dict[str, Any] = {"pretrained": self.checkpoint_path is None, "num_classes": 0}
        try:
            # ViT-family models accept an img_size override; CNNs do not.
            self.model = timm.create_model(model_name, img_size=input_size, **create_kwargs)
        except TypeError:
            self.model = timm.create_model(model_name, **create_kwargs)

        if self.checkpoint_path is not None:
            state = _load_checkpoint_state(self.checkpoint_path)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if missing or unexpected:
                logger.warning(
                    "Checkpoint %s loaded non-strict: %d missing / %d unexpected keys "
                    "(e.g. missing=%s unexpected=%s)",
                    self.checkpoint_path, len(missing), len(unexpected),
                    list(missing)[:3], list(unexpected)[:3],
                )
            else:
                logger.info("Checkpoint loaded strict-clean: %s", self.checkpoint_path)
        self.model.eval().to(self.device)

        data_cfg = timm.data.resolve_model_data_config(self.model)
        self.mean = tuple(mean if mean is not None else data_cfg["mean"])
        self.std = tuple(std if std is not None else data_cfg["std"])
        self.transform = transforms.Compose([
            transforms.Resize(
                (input_size, input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])
        self.embed_dim: int | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone_tag,
            "model": self.model_name,
            "descriptor": "global",
            "checkpoint": None if self.checkpoint_path is None else str(self.checkpoint_path),
            "input_size": self.input_size,
            "embedding_dim": self.embed_dim,
        }

    def extract_one(self, image: Image.Image) -> np.ndarray:
        return self._extract_images([image])[0]

    def extract_files(
        self,
        image_paths: list[str | Path],
        progress: bool = True,
    ) -> np.ndarray:
        descriptors: list[np.ndarray] = []
        dim: int | None = None
        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start:start + self.batch_size]
            images: list[Image.Image] = []
            ok_local: list[int] = []
            for offset, path in enumerate(batch_paths):
                try:
                    images.append(Image.open(path).convert("RGB"))
                    ok_local.append(offset)
                except Exception as exc:
                    logger.warning("Could not load %s: %s", path, exc)

            batch_descriptors: list[np.ndarray | None] = [None] * len(batch_paths)
            if images:
                encoded = self._extract_images(images)
                dim = int(encoded.shape[1])
                for local_idx, desc in zip(ok_local, encoded):
                    batch_descriptors[local_idx] = desc
            zero = np.zeros(dim or 1, dtype=np.float32)
            descriptors.extend(d if d is not None else zero for d in batch_descriptors)
            if progress:
                logger.info(
                    "Extracted %d / %d images",
                    min(start + self.batch_size, len(image_paths)), len(image_paths),
                )

        embeddings = np.stack(descriptors).astype(np.float32)
        self.embed_dim = int(embeddings.shape[1])
        return embeddings

    def _extract_images(self, images: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)
        with torch.inference_mode():
            feats = self.model(batch)
        if feats.ndim != 2:
            raise ValueError(
                f"{self.model_name} returned shape {tuple(feats.shape)}; expected pooled "
                "(B, D) global features (construct with num_classes=0)."
            )
        out = _l2_normalize(feats.cpu().float().numpy())
        self.embed_dim = int(out.shape[1])
        return out

    def close(self) -> None:
        model = getattr(self, "model", None)
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                logger.debug("Could not move %s model to CPU during close", self.backbone_tag, exc_info=True)
        self.model = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class AnyLocVladExtractor:
    """AnyLoc zero-shot: DINOv2 ViT-G patch features + VLAD over a pre-built
    domain vocabulary (we use their AERIAL cluster centers).

    Wraps the utilities shipped in the AnyLoc repo (``third_party/AnyLoc``).
    """

    def __init__(
        self,
        vocabulary_path: str | Path,
        model_name: str = "dinov2_vitg14",
        device: str = "auto",
        desc_layer: int = 31,
        desc_facet: str = "value",
        num_clusters: int = 32,
        input_size: int = 320,
        repo_path: str | Path | None = None,
    ) -> None:
        from torchvision import transforms

        self.vocabulary_path = Path(vocabulary_path)
        if not self.vocabulary_path.exists():
            raise FileNotFoundError(
                f"AnyLoc vocabulary not found: {self.vocabulary_path}. "
                "Download the aerial c_centers first (see third_party/AnyLoc)."
            )
        self.model_name = model_name
        self.desc_layer = desc_layer
        self.desc_facet = desc_facet
        self.num_clusters = num_clusters
        # Crop to a multiple of the ViT-G patch size (14) so the token grid is exact.
        self.input_size = (input_size // 14) * 14
        self.device = _resolve_device(device)
        self.batch_size = 1  # ViT-G patch extraction is memory-heavy; keep it serial.

        repo = Path(repo_path) if repo_path is not None else _REPO_ROOT / "third_party" / "AnyLoc"
        demo_dir = repo / "demo"
        if not demo_dir.exists():
            raise FileNotFoundError(
                f"AnyLoc repo not found at {repo}. Clone https://github.com/AnyLoc/AnyLoc there."
            )
        for p in (str(repo), str(demo_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from utilities import DinoV2ExtractFeatures, VLAD  # type: ignore[import-not-found]

        logger.info("Loading AnyLoc %s layer=%d facet=%s on %s ...",
                    model_name, desc_layer, desc_facet, self.device)
        self._dino = DinoV2ExtractFeatures(
            model_name, desc_layer, desc_facet, device=self.device,
        )
        # The vocabulary is a c_centers.pt saved by AnyLoc; VLAD.fit(None) loads
        # the cluster centers from cache_dir.
        c_dir = self.vocabulary_path.parent if self.vocabulary_path.is_file() else self.vocabulary_path
        self._vlad = VLAD(num_clusters, desc_dim=None, cache_dir=str(c_dir))
        self._vlad.fit(None)
        self.embed_dim: int | None = None

        self.transform = transforms.Compose([
            transforms.Resize(
                (self.input_size, self.input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "backbone": "anyloc",
            "model": self.model_name,
            "descriptor": "vlad",
            "desc_layer": self.desc_layer,
            "desc_facet": self.desc_facet,
            "num_clusters": self.num_clusters,
            "vocabulary": str(self.vocabulary_path),
            "input_size": self.input_size,
            "embedding_dim": self.embed_dim,
        }

    def extract_one(self, image: Image.Image) -> np.ndarray:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            patch_feats = self._dino(tensor)  # (1, n_patches, dim)
        desc = self._vlad.generate(patch_feats[0].cpu())
        out = desc.numpy().astype(np.float32).reshape(-1)
        self.embed_dim = int(out.shape[0])
        return out

    def extract_files(
        self,
        image_paths: list[str | Path],
        progress: bool = True,
    ) -> np.ndarray:
        descriptors: list[np.ndarray] = []
        dim: int | None = None
        for i, path in enumerate(image_paths):
            try:
                desc = self.extract_one(Image.open(path))
                dim = int(desc.shape[0])
            except Exception as exc:
                logger.warning("Could not extract %s: %s", path, exc)
                desc = None
            descriptors.append(desc)
            if progress and (i + 1) % 25 == 0:
                logger.info("Extracted %d / %d images", i + 1, len(image_paths))
        zero = np.zeros(dim or 1, dtype=np.float32)
        embeddings = np.stack([d if d is not None else zero for d in descriptors]).astype(np.float32)
        self.embed_dim = int(embeddings.shape[1])
        return embeddings

    def close(self) -> None:
        dino = getattr(self, "_dino", None)
        if dino is not None:
            handle = getattr(dino, "fh_handle", None)
            if handle is not None:
                try:
                    handle.remove()
                except Exception:
                    logger.debug("Could not remove AnyLoc DINO hook during close", exc_info=True)
            try:
                dino.fh_handle = _NoopHookHandle()
            except Exception:
                pass
            model = getattr(dino, "dino_model", None)
            if model is not None:
                try:
                    model.to("cpu")
                except Exception:
                    logger.debug("Could not move AnyLoc DINO model to CPU during close", exc_info=True)
        self._dino = None
        self._vlad = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
