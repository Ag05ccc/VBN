"""Low-rate relocalizer adapter for DINOv2 CLS + FAISS retrieval."""

from __future__ import annotations

from typing import Any

from vns.localization.low_rate.base import CandidateVerifierProtocol
from vns.localization.low_rate.descriptor_faiss_relocalizer import DescriptorFaissRelocalizer


class DINOv2FaissRelocalizer(DescriptorFaissRelocalizer):
    """Named low-rate adapter for the existing DINOv2 CLS retrieval baseline."""

    def __init__(
        self,
        descriptor_extractor: Any,
        index: Any,
        *,
        verifier: CandidateVerifierProtocol | None = None,
        top_k: int = 5,
    ) -> None:
        super().__init__(
            descriptor_extractor,
            index,
            verifier=verifier,
            top_k=top_k,
            name="dinov2_faiss",
        )
