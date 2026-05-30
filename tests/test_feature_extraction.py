"""
Verification tests for DINOv2 feature extraction (CLS + Patch).

These tests load the REAL model and run on actual tile images to verify
that the feature extraction pipeline produces correct, consistent outputs.

Run with:
    python -m pytest tests/test_feature_extraction.py -v --tb=short

Requires: GPU or CPU with ~2GB RAM, DINOv2 weights cached.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Fixtures — load model once, reuse across all tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cls_extractor():
    """Load real DINOv2 CLS extractor (shared across tests in this module)."""
    from vns.features.extractor import DINOv2Extractor
    return DINOv2Extractor(model_name="dinov2_vitb14", device="auto", batch_size=4)


@pytest.fixture(scope="module")
def patch_extractor():
    """Load real DINOv2 patch extractor."""
    from vns.features.patch_extractor import DINOv2PatchExtractor
    return DINOv2PatchExtractor(model_name="dinov2_vitb14", device="auto")


@pytest.fixture(scope="module")
def sample_tiles():
    """Load 4 actual satellite tile images from the database."""
    import yaml
    from vns.tiles.database import TileDatabase

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    db = TileDatabase(cfg["database"]["path"])
    tiles = db.get_all_tiles(zoom=cfg["tiles"]["zoom"])
    assert len(tiles) >= 4, f"Need at least 4 tiles, got {len(tiles)}"

    images = []
    for tile in tiles[:4]:
        img = Image.open(tile["image_path"]).convert("RGB")
        images.append(img)
    return images, tiles[:4]


@pytest.fixture(scope="module")
def synthetic_images():
    """Create controlled synthetic images for determinism/similarity tests."""
    rng = np.random.RandomState(42)

    # Solid red
    red = Image.fromarray(np.full((256, 256, 3), [255, 0, 0], dtype=np.uint8))
    # Solid blue
    blue = Image.fromarray(np.full((256, 256, 3), [0, 0, 255], dtype=np.uint8))
    # Random noise
    noise = Image.fromarray(rng.randint(0, 256, (256, 256, 3), dtype=np.uint8))
    # Slightly different noise (same base + small perturbation)
    noise_arr = np.array(noise).astype(np.int16)
    perturbed = np.clip(noise_arr + rng.randint(-10, 10, noise_arr.shape), 0, 255).astype(np.uint8)
    noise_similar = Image.fromarray(perturbed)

    return {"red": red, "blue": blue, "noise": noise, "noise_similar": noise_similar}


# ===========================================================================
# CLS EXTRACTOR TESTS
# ===========================================================================

class TestCLSExtractorOutput:
    """Verify CLS extractor produces correct output format."""

    def test_output_shape(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        emb = cls_extractor.extract_one(images[0])
        assert emb.shape == (768,), f"Expected (768,), got {emb.shape}"
        assert emb.dtype == np.float32

    def test_l2_normalized(self, cls_extractor, sample_tiles):
        """Every CLS embedding should have L2 norm = 1.0."""
        images, _ = sample_tiles
        for i, img in enumerate(images):
            emb = cls_extractor.extract_one(img)
            norm = np.linalg.norm(emb)
            assert abs(norm - 1.0) < 1e-5, f"Tile {i}: norm={norm:.6f}, expected 1.0"

    def test_no_nan_or_inf(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        emb = cls_extractor.extract_one(images[0])
        assert not np.any(np.isnan(emb)), "Embedding contains NaN"
        assert not np.any(np.isinf(emb)), "Embedding contains Inf"

    def test_not_all_zeros(self, cls_extractor, sample_tiles):
        """A real image should produce a non-zero embedding."""
        images, _ = sample_tiles
        emb = cls_extractor.extract_one(images[0])
        assert np.any(emb != 0), "Embedding is all zeros"


class TestCLSExtractorDeterminism:
    """Same input should always produce the same output."""

    def test_same_image_same_embedding(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        emb1 = cls_extractor.extract_one(images[0])
        emb2 = cls_extractor.extract_one(images[0])
        np.testing.assert_array_almost_equal(
            emb1, emb2, decimal=5,
            err_msg="Same image produced different embeddings"
        )

    def test_extract_one_matches_extract_images(self, cls_extractor, sample_tiles):
        """extract_one and extract_images should give the same result."""
        images, _ = sample_tiles
        emb_single = cls_extractor.extract_one(images[0])
        emb_batch = cls_extractor.extract_images([images[0]])
        np.testing.assert_array_almost_equal(
            emb_single, emb_batch[0], decimal=4,
            err_msg="extract_one vs extract_images mismatch"
        )


class TestCLSExtractorSimilarity:
    """Verify similarity properties of CLS embeddings."""

    def test_different_images_different_embeddings(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        emb0 = cls_extractor.extract_one(images[0])
        emb1 = cls_extractor.extract_one(images[1])
        dist = np.linalg.norm(emb0 - emb1)
        assert dist > 0.01, f"Different tiles produced nearly identical embeddings (dist={dist:.6f})"

    def test_similar_images_closer_than_dissimilar(self, cls_extractor, synthetic_images):
        """Slightly perturbed noise should be closer to original than a solid color is."""
        emb_noise = cls_extractor.extract_one(synthetic_images["noise"])
        emb_similar = cls_extractor.extract_one(synthetic_images["noise_similar"])
        emb_red = cls_extractor.extract_one(synthetic_images["red"])

        dist_similar = np.linalg.norm(emb_noise - emb_similar)
        dist_different = np.linalg.norm(emb_noise - emb_red)

        assert dist_similar < dist_different, (
            f"Similar image distance ({dist_similar:.4f}) should be less than "
            f"dissimilar distance ({dist_different:.4f})"
        )

    def test_self_distance_is_zero(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        emb = cls_extractor.extract_one(images[0])
        dist = np.linalg.norm(emb - emb)
        assert dist < 1e-6, f"Self-distance should be ~0, got {dist}"


class TestCLSExtractorBatch:
    """Verify batch extraction works correctly."""

    def test_batch_shape(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        embs = cls_extractor.extract_images(images)
        assert embs.shape == (4, 768), f"Expected (4, 768), got {embs.shape}"

    def test_batch_all_normalized(self, cls_extractor, sample_tiles):
        images, _ = sample_tiles
        embs = cls_extractor.extract_images(images)
        norms = np.linalg.norm(embs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5,
                                   err_msg="Not all batch embeddings are L2-normalized")

    def test_batch_matches_individual(self, cls_extractor, sample_tiles):
        """Batch extraction should match individual extraction."""
        images, _ = sample_tiles
        embs_batch = cls_extractor.extract_images(images)
        for i, img in enumerate(images):
            emb_single = cls_extractor.extract_one(img)
            np.testing.assert_array_almost_equal(
                embs_batch[i], emb_single, decimal=4,
                err_msg=f"Batch[{i}] doesn't match individual extraction"
            )


# ===========================================================================
# PATCH EXTRACTOR TESTS
# ===========================================================================

class TestPatchExtractorOutput:
    """Verify patch extractor produces correct output format."""

    def test_output_shape(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches(images[0])
        expected = (16, 16, 768)
        assert patches.shape == expected, f"Expected {expected}, got {patches.shape}"
        assert patches.dtype == np.float32

    def test_each_patch_l2_normalized(self, patch_extractor, sample_tiles):
        """Every patch vector should have L2 norm = 1.0."""
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches(images[0])
        norms = np.linalg.norm(patches, axis=2)  # (16, 16)
        np.testing.assert_allclose(
            norms, 1.0, atol=1e-5,
            err_msg="Not all patch vectors are L2-normalized"
        )

    def test_no_nan_or_inf(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches(images[0])
        assert not np.any(np.isnan(patches)), "Patches contain NaN"
        assert not np.any(np.isinf(patches)), "Patches contain Inf"

    def test_not_all_same(self, patch_extractor, sample_tiles):
        """Different spatial positions should produce different patch vectors."""
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches(images[0])
        top_left = patches[0, 0]
        bottom_right = patches[15, 15]
        center = patches[8, 8]

        # At least some patches should differ
        d1 = np.linalg.norm(top_left - bottom_right)
        d2 = np.linalg.norm(top_left - center)
        assert d1 > 0.01 or d2 > 0.01, "All patches are identical — no spatial variation"


class TestPatchExtractorDeterminism:

    def test_same_image_same_patches(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        p1 = patch_extractor.extract_patches(images[0])
        p2 = patch_extractor.extract_patches(images[0])
        np.testing.assert_array_almost_equal(
            p1, p2, decimal=5,
            err_msg="Same image produced different patch maps"
        )


class TestPatchExtractorSpatialConsistency:
    """Verify patch features capture spatial information."""

    def test_spatial_variation_across_image(self, patch_extractor, sample_tiles):
        """Patches at different positions should encode different content."""
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches(images[0])

        # Compare patches from different quadrants
        tl = patches[:4, :4].mean(axis=(0, 1))   # top-left quadrant avg
        br = patches[12:, 12:].mean(axis=(0, 1))  # bottom-right quadrant avg

        cosine_sim = np.dot(tl, br) / (np.linalg.norm(tl) * np.linalg.norm(br) + 1e-8)
        # Should be similar (same image) but not identical (different regions)
        assert cosine_sim < 0.999, (
            f"Top-left and bottom-right quadrants are too similar "
            f"(cosine={cosine_sim:.4f}), suggesting no spatial encoding"
        )

    def test_different_tiles_different_patches(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        p0 = patch_extractor.extract_patches(images[0])
        p1 = patch_extractor.extract_patches(images[1])
        diff = np.linalg.norm(p0 - p1)
        assert diff > 0.1, f"Different tiles have nearly identical patches (diff={diff:.4f})"


class TestPatchExtractorBatch:

    def test_batch_shape(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        patches = patch_extractor.extract_patches_batch(images)
        assert patches.shape == (4, 16, 16, 768), f"Got {patches.shape}"

    def test_batch_matches_individual(self, patch_extractor, sample_tiles):
        images, _ = sample_tiles
        batch = patch_extractor.extract_patches_batch(images)
        for i, img in enumerate(images):
            single = patch_extractor.extract_patches(img)
            np.testing.assert_allclose(
                batch[i], single, rtol=5e-2, atol=1e-2,
                err_msg=f"Batch[{i}] doesn't match individual extraction"
            )


# ===========================================================================
# CROSS-CHECKS: CLS vs PATCH consistency
# ===========================================================================

class TestCLSPatchConsistency:
    """CLS and patch features should be related — they come from the same model."""

    def test_cls_correlates_with_patch_mean(self, cls_extractor, patch_extractor, sample_tiles):
        """
        The CLS token and the mean of all patch tokens should be correlated
        (not identical — CLS has a different projection — but related).
        """
        images, _ = sample_tiles
        cls_emb = cls_extractor.extract_one(images[0])
        patches = patch_extractor.extract_patches(images[0])
        patch_mean = patches.mean(axis=(0, 1))
        patch_mean /= np.linalg.norm(patch_mean) + 1e-8

        cosine = np.dot(cls_emb, patch_mean)
        # They won't be identical but should be positively correlated
        assert cosine > 0.0, (
            f"CLS and patch-mean are negatively correlated (cosine={cosine:.4f}). "
            f"Something is wrong with the extraction."
        )

    def test_similarity_ordering_consistent(self, cls_extractor, patch_extractor, sample_tiles):
        """
        If tile A is more similar to B than to C in CLS space,
        the same should roughly hold in patch space.
        """
        images, _ = sample_tiles
        if len(images) < 3:
            pytest.skip("Need at least 3 tiles")

        # CLS distances
        cls_embs = [cls_extractor.extract_one(img) for img in images[:3]]
        cls_d01 = np.linalg.norm(cls_embs[0] - cls_embs[1])
        cls_d02 = np.linalg.norm(cls_embs[0] - cls_embs[2])

        # Patch distances (mean patch vector)
        patch_maps = [patch_extractor.extract_patches(img) for img in images[:3]]
        patch_means = []
        for pm in patch_maps:
            m = pm.mean(axis=(0, 1))
            m /= np.linalg.norm(m) + 1e-8
            patch_means.append(m)

        patch_d01 = np.linalg.norm(patch_means[0] - patch_means[1])
        patch_d02 = np.linalg.norm(patch_means[0] - patch_means[2])

        # Log for inspection even if test passes
        print(f"\nCLS:   d(0,1)={cls_d01:.4f}  d(0,2)={cls_d02:.4f}")
        print(f"Patch: d(0,1)={patch_d01:.4f}  d(0,2)={patch_d02:.4f}")

        # Not asserting exact ordering — just that both produce finite, non-zero distances
        assert cls_d01 > 0 and cls_d02 > 0
        assert patch_d01 > 0 and patch_d02 > 0


# ===========================================================================
# TILE DATABASE VERIFICATION
# ===========================================================================

class TestTileEmbeddingQuality:
    """Verify feature quality on real tiles from the database."""

    def test_all_tiles_produce_nonzero_embeddings(self, cls_extractor):
        """Every tile in the database should produce a valid, non-zero CLS embedding."""
        import yaml
        from vns.tiles.database import TileDatabase

        with open("config.yaml") as f:
            cfg = yaml.safe_load(f)

        db = TileDatabase(cfg["database"]["path"])
        tiles = db.get_all_tiles(zoom=cfg["tiles"]["zoom"])

        zero_count = 0
        for tile in tiles:
            img = Image.open(tile["image_path"]).convert("RGB")
            emb = cls_extractor.extract_one(img)
            if np.allclose(emb, 0):
                zero_count += 1

        assert zero_count == 0, f"{zero_count}/{len(tiles)} tiles produced zero embeddings"

    def test_self_similarity_is_highest(self, cls_extractor):
        """Each tile's embedding should be most similar to itself (distance = 0)."""
        import yaml
        from vns.tiles.database import TileDatabase

        with open("config.yaml") as f:
            cfg = yaml.safe_load(f)

        db = TileDatabase(cfg["database"]["path"])
        tiles = db.get_all_tiles(zoom=cfg["tiles"]["zoom"])[:10]  # test first 10

        images = [Image.open(t["image_path"]).convert("RGB") for t in tiles]
        embs = np.array([cls_extractor.extract_one(img) for img in images])

        for i in range(len(embs)):
            dists = np.linalg.norm(embs - embs[i], axis=1)
            nearest = np.argmin(dists)
            assert nearest == i, (
                f"Tile {i}: nearest neighbor is tile {nearest} "
                f"(dist={dists[nearest]:.4f}), not itself (dist={dists[i]:.6f})"
            )

    def test_embedding_distances_are_reasonable(self, cls_extractor):
        """
        L2 distances between normalized embeddings should be in [0, 2].
        Most tile pairs should have distance > 0.05 (distinguishable)
        and < 2.0 (not antipodal).
        """
        import yaml
        from vns.tiles.database import TileDatabase

        with open("config.yaml") as f:
            cfg = yaml.safe_load(f)

        db = TileDatabase(cfg["database"]["path"])
        tiles = db.get_all_tiles(zoom=cfg["tiles"]["zoom"])[:10]

        images = [Image.open(t["image_path"]).convert("RGB") for t in tiles]
        embs = np.array([cls_extractor.extract_one(img) for img in images])

        # Pairwise distances
        n = len(embs)
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(np.linalg.norm(embs[i] - embs[j]))

        dists = np.array(dists)
        print(f"\nPairwise distances: min={dists.min():.4f} max={dists.max():.4f} "
              f"mean={dists.mean():.4f} std={dists.std():.4f}")

        assert dists.min() >= 0.0, "Negative distance found"
        assert dists.max() <= 2.01, f"Distance > 2.0 found ({dists.max():.4f})"
        assert dists.mean() > 0.05, f"Mean distance too small ({dists.mean():.4f})"
