from __future__ import annotations

import numpy as np
import pytest

from vns.features.vlad import VladAggregator, VladCodebook, train_vlad_codebook


def test_vlad_encoder_returns_l2_normalized_descriptor() -> None:
    codebook = VladCodebook(
        centers=np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    aggregator = VladAggregator(codebook)

    descriptor = aggregator.encode(
        np.array(
            [
                [1.0, 0.1],
                [0.9, 0.0],
                [0.0, 1.0],
                [0.2, 0.8],
            ],
            dtype=np.float32,
        )
    )

    assert descriptor.shape == (4,)
    assert descriptor.dtype == np.float32
    assert np.linalg.norm(descriptor) == pytest.approx(1.0)


def test_train_vlad_codebook_and_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(0)
    descriptors = rng.normal(size=(40, 3)).astype(np.float32)

    codebook = train_vlad_codebook(descriptors, num_clusters=4, random_state=0)
    path = tmp_path / "codebook.npy"
    codebook.save(path)
    loaded = VladCodebook.load(path)

    assert loaded.centers.shape == (4, 3)
    encoded = VladAggregator(loaded).encode(descriptors[:8])
    assert encoded.shape == (12,)
    assert np.linalg.norm(encoded) == pytest.approx(1.0)
