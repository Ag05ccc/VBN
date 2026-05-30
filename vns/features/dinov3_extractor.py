"""DINOv3 patch-token extraction and DINOv3+VLAD descriptors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from vns.features.vlad import VladAggregator, VladCodebook, train_vlad_codebook

logger = logging.getLogger(__name__)


DINOV3_MODEL_ALIASES = {
    "dinov3_vitl16_sat493m": "hf_hub:timm/vit_large_patch16_dinov3.sat493m",
    "dinov3_vitl16_sat": "hf_hub:timm/vit_large_patch16_dinov3.sat493m",
    "timm/vit_large_patch16_dinov3.sat493m": "hf_hub:timm/vit_large_patch16_dinov3.sat493m",
}

_SAT_NORMALIZE = transforms.Normalize(
    mean=[0.430, 0.411, 0.296],
    std=[0.213, 0.156, 0.143],
)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DINOv3PatchExtractor:
    """Extract DINOv3 patch tokens from images."""

    def __init__(
        self,
        model_name: str = "dinov3_vitl16_sat493m",
        device: str = "auto",
        input_size: int = 256,
        patch_size: int = 16,
    ) -> None:
        try:
            import timm
        except ImportError as exc:
            raise ImportError("DINOv3 extraction requires `timm`.") from exc

        self.model_name = model_name
        self.resolved_model_name = DINOV3_MODEL_ALIASES.get(model_name, model_name)
        self.input_size = input_size
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.device = _resolve_device(device)

        logger.info("Loading %s on %s ...", self.resolved_model_name, self.device)
        self.model: nn.Module = timm.create_model(
            self.resolved_model_name,
            pretrained=True,
            num_classes=0,
        )
        self.model.eval().to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            _SAT_NORMALIZE,
        ])

    def extract_patches(self, image: Image.Image) -> np.ndarray:
        """Return patch tokens shaped (grid, grid, dim)."""
        return self.extract_patches_batch([image])[0]

    def extract_patches_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Return patch tokens shaped (N, grid, grid, dim)."""
        if not images:
            return np.zeros((0, self.grid_size, self.grid_size, 0), dtype=np.float32)

        batch = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)
        with torch.inference_mode():
            features = _forward_features(self.model, batch)
        patches = _extract_patch_tokens(features, self.num_patches)
        dim = int(patches.shape[-1])
        patches = patches.reshape(len(images), self.grid_size, self.grid_size, dim)
        return patches.cpu().float().numpy()


class DINOv3VladExtractor:
    """Image-level descriptor extractor using DINOv3 patch tokens plus VLAD."""

    def __init__(
        self,
        model_name: str = "dinov3_vitl16_sat493m",
        device: str = "auto",
        batch_size: int = 4,
        input_size: int = 256,
        vlad_clusters: int = 64,
        codebook_path: str | Path = "data/vlad/dinov3_sat493m_k64.npy",
        random_state: int = 0,
        max_codebook_descriptors: int = 100_000,
    ) -> None:
        self.patch_extractor = DINOv3PatchExtractor(
            model_name=model_name,
            device=device,
            input_size=input_size,
        )
        self.model_name = model_name
        self.batch_size = batch_size
        self.input_size = input_size
        self.vlad_clusters = vlad_clusters
        self.codebook_path = Path(codebook_path)
        self.random_state = random_state
        self.max_codebook_descriptors = max_codebook_descriptors
        self._aggregator: VladAggregator | None = None
        self.embed_dim: int | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "backbone": "dinov3",
            "model": self.model_name,
            "descriptor": "vlad",
            "input_size": self.input_size,
            "vlad_clusters": self.vlad_clusters,
            "codebook_path": str(self.codebook_path),
            "embedding_dim": self.embed_dim,
        }

    def extract_one(self, image: Image.Image) -> np.ndarray:
        aggregator = self._load_aggregator()
        patches = self.patch_extractor.extract_patches(image)
        return aggregator.encode(patches)

    def extract_files(
        self,
        image_paths: list[str | Path],
        progress: bool = True,
    ) -> np.ndarray:
        aggregator = self._ensure_aggregator(image_paths, progress=progress)
        descriptors: list[np.ndarray] = []
        failed: list[int] = []

        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start:start + self.batch_size]
            images: list[Image.Image] = []
            batch_indices: list[int] = []
            for offset, path in enumerate(batch_paths):
                try:
                    images.append(Image.open(path).convert("RGB"))
                    batch_indices.append(start + offset)
                except Exception as exc:
                    logger.warning("Could not load %s: %s", path, exc)
                    failed.append(start + offset)

            batch_descriptors = [None] * len(batch_paths)
            if images:
                patches = self.patch_extractor.extract_patches_batch(images)
                encoded = aggregator.encode_batch([patch for patch in patches])
                for local_idx, desc in zip(
                    [idx - start for idx in batch_indices],
                    encoded,
                ):
                    batch_descriptors[local_idx] = desc

            zero = np.zeros(aggregator.codebook.output_dim, dtype=np.float32)
            descriptors.extend(
                desc if desc is not None else zero
                for desc in batch_descriptors
            )

            if progress:
                logger.info("Extracted %d / %d tiles", min(start + self.batch_size, len(image_paths)), len(image_paths))

        if failed:
            logger.warning("%d images failed to load (descriptors are zero)", len(failed))

        embeddings = np.stack(descriptors).astype(np.float32)
        self.embed_dim = int(embeddings.shape[1])
        return embeddings

    def _load_aggregator(self) -> VladAggregator:
        if self._aggregator is None:
            if not self.codebook_path.exists():
                raise FileNotFoundError(
                    f"VLAD codebook not found: {self.codebook_path}. "
                    "Run dataset preparation first or provide a codebook."
                )
            self._aggregator = VladAggregator(VladCodebook.load(self.codebook_path))
            self.embed_dim = self._aggregator.codebook.output_dim
        return self._aggregator

    def _ensure_aggregator(
        self,
        image_paths: list[str | Path],
        *,
        progress: bool = True,
    ) -> VladAggregator:
        if self._aggregator is not None:
            return self._aggregator
        if self.codebook_path.exists():
            return self._load_aggregator()

        logger.info("Training VLAD codebook (%d clusters) ...", self.vlad_clusters)
        samples = self._collect_codebook_samples(image_paths, progress=progress)
        codebook = train_vlad_codebook(
            samples,
            num_clusters=self.vlad_clusters,
            random_state=self.random_state,
        )
        codebook.save(self.codebook_path)
        logger.info("Saved VLAD codebook -> %s", self.codebook_path)
        self._aggregator = VladAggregator(codebook)
        self.embed_dim = codebook.output_dim
        return self._aggregator

    def _collect_codebook_samples(
        self,
        image_paths: list[str | Path],
        *,
        progress: bool,
    ) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        sampled_paths = list(image_paths)
        rng.shuffle(sampled_paths)
        samples: list[np.ndarray] = []
        total = 0

        for start in range(0, len(sampled_paths), self.batch_size):
            batch_paths = sampled_paths[start:start + self.batch_size]
            images: list[Image.Image] = []
            for path in batch_paths:
                try:
                    images.append(Image.open(path).convert("RGB"))
                except Exception as exc:
                    logger.warning("Could not load %s for VLAD training: %s", path, exc)
            if not images:
                continue

            patches = self.patch_extractor.extract_patches_batch(images)
            flat = patches.reshape(-1, patches.shape[-1])
            remaining = self.max_codebook_descriptors - total
            if remaining <= 0:
                break
            if flat.shape[0] > remaining:
                chosen = rng.choice(flat.shape[0], size=remaining, replace=False)
                flat = flat[chosen]
            samples.append(flat.astype(np.float32))
            total += flat.shape[0]

            if progress:
                logger.info("Collected %d VLAD training descriptors", total)

        if not samples:
            raise RuntimeError("Could not collect descriptors for VLAD codebook training.")
        return np.concatenate(samples, axis=0)


def _forward_features(model: nn.Module, batch: torch.Tensor) -> Any:
    if hasattr(model, "forward_features"):
        return model.forward_features(batch)
    return model(batch)


def _extract_patch_tokens(features: Any, num_patches: int) -> torch.Tensor:
    if isinstance(features, dict):
        for key in ("x_norm_patchtokens", "patch_tokens", "x_patchtokens"):
            value = features.get(key)
            if value is not None:
                return value
        for key in ("x_norm", "last_hidden_state", "x_prenorm"):
            value = features.get(key)
            if value is not None and value.ndim == 3:
                return value[:, -num_patches:, :]
        raise ValueError(f"Could not find patch tokens in DINOv3 output keys: {list(features)}")

    if hasattr(features, "last_hidden_state"):
        return features.last_hidden_state[:, -num_patches:, :]

    if torch.is_tensor(features):
        if features.ndim == 3:
            return features[:, -num_patches:, :]
        if features.ndim == 2:
            raise ValueError("DINOv3 output contains only global features, not patch tokens.")

    raise ValueError(f"Unsupported DINOv3 output type: {type(features)!r}")
