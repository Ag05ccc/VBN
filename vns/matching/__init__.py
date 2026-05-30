# Lazy imports to avoid loading faiss when not needed
# (faiss GPU corrupts CUBLAS state, breaking LightGlue on CUDA)
__all__ = ["FaissIndex", "MatchResult", "FrameMatcherProtocol"]


def __getattr__(name):
    if name == "FaissIndex":
        from .faiss_index import FaissIndex
        return FaissIndex
    if name == "MatchResult":
        from .results import MatchResult
        return MatchResult
    if name == "FrameMatcherProtocol":
        from .results import FrameMatcherProtocol
        return FrameMatcherProtocol
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
