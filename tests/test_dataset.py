"""Tests for procedural scene sampling and geometric tokenization."""

from __future__ import annotations

import numpy as np

from hotcores.physics.dataset import (
    MAX_TOKENS,
    T_AMBIENT,
    TOKEN_DIM,
    generate_split,
    sample_random_scene,
    scene_to_tokens,
)


def test_scene_to_tokens_shapes_and_mask() -> None:
    """Tokens are padded to MAX_TOKENS with zero rows and exact boolean mask."""
    rng = np.random.default_rng(7)
    scene = sample_random_scene(rng, min_cores=3, max_cores=3, cap_prob=1.0)
    tokens, mask = scene_to_tokens(scene)

    assert tokens.shape == (MAX_TOKENS, TOKEN_DIM)
    assert mask.shape == (MAX_TOKENS,)
    assert int(np.sum(mask)) == 4  # 3 cores + 1 cap
    # First 3 tokens are cores, 4th is cap, remaining 4 are zero-padded
    np.testing.assert_allclose(tokens[:3, 7], 1.0)  # is_core
    np.testing.assert_allclose(tokens[:3, 8], 0.0)  # is_cap
    assert tokens[3, 7] == 0.0 and tokens[3, 8] == 1.0
    np.testing.assert_allclose(tokens[4:], 0.0)
    assert not np.any(mask[4:])


def test_scene_without_cap_mask_count() -> None:
    """When cap is absent, only core tokens are active."""
    rng = np.random.default_rng(11)
    scene = sample_random_scene(rng, min_cores=4, max_cores=4, cap_prob=0.0)
    tokens, mask = scene_to_tokens(scene)

    assert scene.cap is None
    assert int(np.sum(mask)) == 4
    np.testing.assert_allclose(tokens[:, 8], 0.0)  # no cap token


def test_generate_small_split_physics() -> None:
    """Generated temperatures are finite and strictly above ambient inside heated plates."""
    split = generate_split(num_scenes=6, seed=123, min_cores=2, max_cores=5, grid_size=32)
    assert split["tokens"].shape == (6, MAX_TOKENS, TOKEN_DIM)
    assert split["mask"].shape == (6, MAX_TOKENS)
    assert split["temp"].shape == (6, 32, 32)
    assert np.all(np.isfinite(split["temp"]))
    assert float(np.min(split["temp"])) >= T_AMBIENT - 1e-4
    assert float(np.max(split["temp"])) > T_AMBIENT + 5.0
