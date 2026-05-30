"""DINOv2 patch-token feature extraction for spatial matching.

Instead of a single CLS vector per image, this extracts a 16×16 grid of
768-dim patch tokens that preserve spatial information.  This enables
geometric matching: find WHERE in the mosaic feature map the query patch
map best correlates.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


class DINOv2PatchExtractor:
    """
    Extract DINOv2 patch-level features (16×16 grid of 768-dim vectors).

    Parameters
    ----------
    model_name  : DINOv2 variant (default: dinov2_vitb14)
    device      : "auto" | "cuda" | "cpu"
    input_size  : image size fed to ViT (must be multiple of 14)
    """

    MODELS = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
        "dinov2_vitg14": 1536,
    }

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        device: str = "auto",
        input_size: int = 224,
    ) -> None:
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model '{model_name}'. Available: {list(self.MODELS)}")

        self.model_name = model_name
        self.embed_dim = self.MODELS[model_name]
        self.input_size = input_size
        self.patch_size = 14
        self.grid_size = input_size // self.patch_size  # 224/14 = 16

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info("Loading %s for patch extraction on %s ...", model_name, self.device)
        self.model: nn.Module = torch.hub.load(
            "facebookresearch/dinov2", model_name
        )
        self.model.eval().to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            _NORMALIZE,
        ])

        logger.info("Patch extractor ready: %d×%d grid, %d-dim patches",
                     self.grid_size, self.grid_size, self.embed_dim)

    def extract_patches(self, image: Image.Image) -> np.ndarray:
        """
        Extract patch features from a single image.

        Returns: (grid_size, grid_size, embed_dim) float32 array
                 e.g. (16, 16, 768)
        """
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model.get_intermediate_layers(
                tensor, n=1, return_class_token=False
            )
            patches = out[0]  # (1, num_patches, embed_dim)

        # Reshape to spatial grid
        patches = patches.squeeze(0)  # (256, 768)
        patches = patches.reshape(self.grid_size, self.grid_size, self.embed_dim)
        patches = patches.cpu().float().numpy()

        # L2-normalize each patch vector
        norms = np.linalg.norm(patches, axis=2, keepdims=True)
        norms[norms == 0] = 1.0
        patches /= norms

        return patches

    def extract_patches_batch(
        self, images: list[Image.Image],
    ) -> np.ndarray:
        """
        Extract patch features for a batch of images.

        Returns: (N, grid_size, grid_size, embed_dim) float32 array
        """
        tensors = torch.stack([self.transform(img) for img in images]).to(self.device)
        with torch.no_grad():
            out = self.model.get_intermediate_layers(
                tensors, n=1, return_class_token=False
            )
            patches = out[0]  # (N, num_patches, embed_dim)

        n = patches.shape[0]
        patches = patches.reshape(n, self.grid_size, self.grid_size, self.embed_dim)
        patches = patches.cpu().float().numpy()

        norms = np.linalg.norm(patches, axis=3, keepdims=True)
        norms[norms == 0] = 1.0
        patches /= norms

        return patches
