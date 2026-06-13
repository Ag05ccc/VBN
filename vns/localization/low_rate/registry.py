"""Registry/factory for low-rate relocalizers.

This is the swap seam the architecture asks for: instead of the runtime importing
a concrete relocalizer class, it asks the registry for a backend *by name* and
gets back something satisfying :class:`LowRateRelocalizerProtocol`. Swapping the
low-rate algorithm becomes "pass a different ``name``", and the runtime depends
on the protocol rather than on any one implementation.

All three current backends share the same constructor surface
(``extractor, index, *, verifier=None, top_k=...``) and differ only in their
``name`` and default ``top_k``; they are all subclasses of
:class:`DescriptorFaissRelocalizer`. The registry is therefore a thin name->class
map. Adding a new descriptor/FAISS-style backend is one line here; a backend with
a genuinely different constructor can register a small builder callable instead.

Behavior note: ``build_low_rate_relocalizer("descriptor_faiss", ...)`` returns
exactly the object the matcher factory used to construct inline, so routing the
factory through this registry is a pure path-unification, not a behavior change.
"""

from __future__ import annotations

from typing import Any, Callable

from vns.localization.low_rate.base import (
    CandidateVerifierProtocol,
    LowRateRelocalizerProtocol,
)
from vns.localization.low_rate.descriptor_faiss_relocalizer import DescriptorFaissRelocalizer
from vns.localization.low_rate.dinov2_faiss_relocalizer import DINOv2FaissRelocalizer
from vns.localization.low_rate.dinov3_vlad_relocalizer import DINOv3VladRelocalizer

# A builder takes (extractor, index, verifier, top_k) and returns a backend that
# satisfies LowRateRelocalizerProtocol. ``top_k=None`` means "use the backend's
# own default" (the subclasses differ: 10 for descriptor/vlad, 5 for dinov2).
LowRateBuilder = Callable[
    [Any, Any, CandidateVerifierProtocol | None, int | None],
    LowRateRelocalizerProtocol,
]


def _build_descriptor_class(
    cls: type[DescriptorFaissRelocalizer],
) -> LowRateBuilder:
    def builder(
        extractor: Any,
        index: Any,
        verifier: CandidateVerifierProtocol | None,
        top_k: int | None,
    ) -> LowRateRelocalizerProtocol:
        kwargs: dict[str, Any] = {"verifier": verifier}
        if top_k is not None:
            kwargs["top_k"] = top_k
        return cls(extractor, index, **kwargs)

    return builder


# name -> builder. Keep the keys stable; they are the public selection surface.
_REGISTRY: dict[str, LowRateBuilder] = {
    "descriptor_faiss": _build_descriptor_class(DescriptorFaissRelocalizer),
    "dinov2_faiss": _build_descriptor_class(DINOv2FaissRelocalizer),
    "dinov3_vlad": _build_descriptor_class(DINOv3VladRelocalizer),
}

# The default the runtime FAISS path uses. Matches the previously inlined choice.
DEFAULT_LOW_RATE_NAME = "descriptor_faiss"


def available_low_rate_relocalizers() -> tuple[str, ...]:
    """Names registered for :func:`build_low_rate_relocalizer`."""
    return tuple(_REGISTRY)


def register_low_rate_relocalizer(name: str, builder: LowRateBuilder) -> None:
    """Register a new low-rate backend builder under ``name``.

    Lets out-of-tree / experimental backends plug into the same seam without
    editing this module. Overwrites an existing name.
    """
    _REGISTRY[str(name)] = builder


def build_low_rate_relocalizer(
    name: str | None = None,
    *,
    extractor: Any,
    index: Any,
    verifier: CandidateVerifierProtocol | None = None,
    top_k: int | None = None,
) -> LowRateRelocalizerProtocol:
    """Build a low-rate relocalizer backend by name.

    Parameters
    ----------
    name
        Registered backend name (see :func:`available_low_rate_relocalizers`).
        ``None`` selects :data:`DEFAULT_LOW_RATE_NAME`.
    extractor, index
        The descriptor extractor and FAISS index the backend retrieves over.
    verifier
        Optional second-stage candidate verifier (e.g. ``LightGlueVerifier``).
    top_k
        Retrieval depth; ``None`` keeps the backend's own default.
    """
    key = name or DEFAULT_LOW_RATE_NAME
    builder = _REGISTRY.get(key)
    if builder is None:
        raise ValueError(
            f"Unknown low-rate relocalizer: {key!r}. "
            f"Available: {', '.join(available_low_rate_relocalizers())}"
        )
    return builder(extractor, index, verifier, top_k)


__all__ = [
    "DEFAULT_LOW_RATE_NAME",
    "LowRateBuilder",
    "available_low_rate_relocalizers",
    "build_low_rate_relocalizer",
    "register_low_rate_relocalizer",
]
