"""Low-frequency absolute relocalization interfaces."""

from vns.localization.low_rate.base import (
    CandidateVerificationResult,
    CandidateVerifierProtocol,
    LowRateRelocalizerProtocol,
    PassThroughVerifier,
)
from vns.localization.low_rate.descriptor_faiss_relocalizer import DescriptorFaissRelocalizer
from vns.localization.low_rate.dinov2_faiss_relocalizer import DINOv2FaissRelocalizer
from vns.localization.low_rate.dinov3_vlad_relocalizer import DINOv3VladRelocalizer
from vns.localization.low_rate.lightglue_verifier import LightGlueVerifier
from vns.localization.low_rate.registry import (
    DEFAULT_LOW_RATE_NAME,
    available_low_rate_relocalizers,
    build_low_rate_relocalizer,
    register_low_rate_relocalizer,
)

__all__ = [
    "CandidateVerificationResult",
    "CandidateVerifierProtocol",
    "DEFAULT_LOW_RATE_NAME",
    "DescriptorFaissRelocalizer",
    "DINOv2FaissRelocalizer",
    "DINOv3VladRelocalizer",
    "LightGlueVerifier",
    "LowRateRelocalizerProtocol",
    "PassThroughVerifier",
    "available_low_rate_relocalizers",
    "build_low_rate_relocalizer",
    "register_low_rate_relocalizer",
]
