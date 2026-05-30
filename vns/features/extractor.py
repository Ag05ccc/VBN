"""DINOv2 feature extraction — CLS token as global image descriptor."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

# ImageNet normalisation (used by DINOv2)
_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

# DINOv2 models and their output embedding dimensions
DINOV2_MODELS: dict[str, int] = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DINOv2Extractor:
    """
    Wraps a DINOv2 ViT model for batched CLS-token feature extraction.

    The CLS token (shape: [D]) is used as a global image-level descriptor
    suitable for place recognition / nearest-neighbour retrieval.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        device: str = "auto",
        batch_size: int = 32,
    ) -> None:
        if model_name not in DINOV2_MODELS:
            raise ValueError(
                f"Unknown model '{model_name}'. Available: {list(DINOV2_MODELS)}"
            )
        self.model_name = model_name
        self.embed_dim = DINOV2_MODELS[model_name]
        self.batch_size = batch_size
        self.device = _resolve_device(device)

        logger.info("Loading %s on %s ...", model_name, self.device)
        self.model: nn.Module = torch.hub.load(
            "facebookresearch/dinov2", model_name
        )
        self.model.eval().to(self.device)
        logger.info("Model loaded. Embedding dim = %d", self.embed_dim)

        # DINOv2 patch size is 14px; input must be a multiple of 14.
        # 224 = 16 patches × 14px is the standard; 518 is also common.
        self.transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            _NORMALIZE,
        ])

    @property
    def metadata(self) -> dict:
        return {
            "backbone": "dinov2",
            "model": self.model_name,
            "descriptor": "cls",
            "input_size": 224,
            "embedding_dim": self.embed_dim,
        }

    # ------------------------------------------------------------------
    # Single image

    def extract_one(self, image: Image.Image) -> np.ndarray:
        """Extract L2-normalised CLS embedding for a single PIL image. Returns (D,) float32."""
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model(tensor)
        emb = features.squeeze(0).cpu().float().numpy()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb

    # ------------------------------------------------------------------
    # Batched extraction from file paths

    def extract_files(
        self,
        image_paths: list[str | Path],
        progress: bool = True,
    ) -> np.ndarray:
        """
        Extract L2-normalised CLS embeddings for a list of image paths.

        Returns array of shape (N, D) float32.
        Skips unreadable images and fills with zeros (logged as warnings).
        """
        n = len(image_paths)
        embeddings = np.zeros((n, self.embed_dim), dtype=np.float32)
        failed: list[int] = []

        for start in range(0, n, self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            batch_tensors: list[torch.Tensor] = []
            batch_indices: list[int] = []

            for i, path in enumerate(batch_paths):
                try:
                    img = Image.open(path).convert("RGB")
                    batch_tensors.append(self.transform(img))
                    batch_indices.append(start + i)
                except Exception as e:
                    logger.warning("Could not load %s: %s", path, e)
                    failed.append(start + i)

            if not batch_tensors:
                continue

            batch = torch.stack(batch_tensors).to(self.device)
            with torch.no_grad():
                feats = self.model(batch)
            feats_np = feats.cpu().float().numpy()
            # L2-normalise each embedding for cosine similarity via L2 search
            norms = np.linalg.norm(feats_np, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            feats_np /= norms

            for j, idx in enumerate(batch_indices):
                embeddings[idx] = feats_np[j]

            if progress:
                done = min(start + self.batch_size, n)
                logger.info("Extracted %d / %d tiles", done, n)

        if failed:
            logger.warning("%d images failed to load (embeddings are zero)", len(failed))

        return embeddings

    # ------------------------------------------------------------------
    # Batched extraction from PIL images (for synthetic views in Day 5-6)

    def extract_images(self, images: list[Image.Image]) -> np.ndarray:
        """Extract L2-normalised CLS embeddings from a list of PIL images. Returns (N, D)."""
        n = len(images)
        embeddings = np.zeros((n, self.embed_dim), dtype=np.float32)

        for start in range(0, n, self.batch_size):
            batch = images[start : start + self.batch_size]
            tensors = torch.stack([self.transform(img) for img in batch]).to(self.device)
            with torch.no_grad():
                feats = self.model(tensors)
            feats_np = feats.cpu().float().numpy()
            norms = np.linalg.norm(feats_np, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            feats_np /= norms
            embeddings[start : start + len(batch)] = feats_np

        return embeddings
