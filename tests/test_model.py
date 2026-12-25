"""Verification suite for pure-JAX Fourier encoding, attention, and Perceiver model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hotcores.model.attention import scaled_dot_product_attention
from hotcores.model.encoding import fourier_encode, init_fourier_basis
from hotcores.model.perceiver import (
    ModelConfig,
    count_parameters,
    forward_batch,
    forward_single,
    init_model_params,
)


def _dummy_scene(key: jax.Array, n_real: int = 4, m_max: int = 8) -> tuple[jax.Array, jax.Array]:
    """Create a synthetic (tokens, mask) pair with `n_real` valid tokens."""
    tokens = jax.random.uniform(key, (m_max, 9), dtype=jnp.float32)
    mask = jnp.arange(m_max) < n_real
    tokens = jnp.where(mask[:, None], tokens, 0.0)
    return tokens, mask


def test_fourier_encoding_shape_and_bounds() -> None:
    """Fourier encoding preserves raw coords and appends bounded sin/cos harmonics."""
    key = jax.random.PRNGKey(0)
    B = init_fourier_basis(key, num_frequencies=16, sigma=3.0)
    coords = jax.random.uniform(jax.random.PRNGKey(1), (32, 2), dtype=jnp.float32)

    enc = fourier_encode(coords, B)
    assert enc.shape == (32, 2 + 2 * 16)
    np.testing.assert_allclose(enc[:, :2], coords, atol=1e-6)
    assert float(jnp.max(jnp.abs(enc[:, 2:]))) <= 1.0 + 1e-6


def test_scaled_dot_product_attention_masking() -> None:
    """Attention weights sum to 1, masked keys get exact 0 weight, and never leak."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 3)
    q = jax.random.normal(k1, (4, 10, 16))
    k = jax.random.normal(k2, (4, 8, 16))
    v = jax.random.normal(k3, (4, 8, 16))
    mask = jnp.array([True, True, True, True, False, False, False, False])

    out_a, weights_a = scaled_dot_product_attention(q, k, v, kv_mask=mask)
    assert out_a.shape == (4, 10, 16)
    assert weights_a.shape == (4, 10, 8)

    # Every query's weights sum to 1.0, and all masked columns are exact 0.0
    np.testing.assert_allclose(jnp.sum(weights_a, axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(weights_a[:, :, 4:], 0.0, atol=1e-7)

    # Corrupting masked K and V with huge garbage must not change output at all
    k_corrupt = k.at[:, 4:, :].set(1e4)
    v_corrupt = v.at[:, 4:, :].set(-1e4)
    out_b, _ = scaled_dot_product_attention(q, k_corrupt, v_corrupt, kv_mask=mask)
    np.testing.assert_allclose(out_a, out_b, atol=1e-5)


def test_forward_shapes_jit_vmap_and_resolution_independence() -> None:
    """Model compiles under jax.jit and evaluates cleanly at any query count N_q."""
    cfg = ModelConfig()
    params = init_model_params(jax.random.PRNGKey(0), cfg)
    assert count_parameters(params) > 10_000

    # Batch of 3 scenes
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    scenes = [_dummy_scene(k, n_real=4) for k in keys]
    tokens_b = jnp.stack([s[0] for s in scenes])
    masks_b = jnp.stack([s[1] for s in scenes])

    jit_forward = jax.jit(lambda p, t, m, q: forward_batch(p, t, m, q, cfg))

    for n_q in (16, 128, 512):
        q_coords = jax.random.uniform(jax.random.PRNGKey(n_q), (3, n_q, 2))
        preds = jit_forward(params, tokens_b, masks_b, q_coords)
        assert preds.shape == (3, n_q)
        assert bool(jnp.all(jnp.isfinite(preds)))


def test_padding_mask_invariance() -> None:
    """Putting arbitrary garbage inside padded token slots produces zero output change."""
    cfg = ModelConfig()
    params = init_model_params(jax.random.PRNGKey(7), cfg)
    tokens, mask = _dummy_scene(jax.random.PRNGKey(8), n_real=3, m_max=8)
    query_coords = jax.random.uniform(jax.random.PRNGKey(9), (25, 2))

    pred_clean = forward_single(params, tokens, mask, query_coords, cfg)

    tokens_dirty = tokens.at[3:, :].set(9876.5)
    pred_dirty = forward_single(params, tokens_dirty, mask, query_coords, cfg)

    np.testing.assert_allclose(pred_clean, pred_dirty, atol=1e-5)


def test_permutation_invariance() -> None:
    """Shuffling the order of cores/cap gives the EXACT same predicted temperature field."""
    cfg = ModelConfig()
    params = init_model_params(jax.random.PRNGKey(11), cfg)
    tokens, mask = _dummy_scene(jax.random.PRNGKey(12), n_real=5, m_max=8)
    query_coords = jax.random.uniform(jax.random.PRNGKey(13), (30, 2))

    pred_orig = forward_single(params, tokens, mask, query_coords, cfg)

    # Randomly permute all 8 slots (mixing real tokens and padded slots together!)
    perm = jnp.array([6, 2, 0, 7, 4, 1, 5, 3])
    pred_perm = forward_single(params, tokens[perm], mask[perm], query_coords, cfg)

    np.testing.assert_allclose(pred_orig, pred_perm, atol=1e-5)


def test_gradient_flow_all_params() -> None:
    """jax.value_and_grad produces finite, non-zero gradients across the whole model."""
    cfg = ModelConfig()
    params = init_model_params(jax.random.PRNGKey(21), cfg)
    tokens, mask = _dummy_scene(jax.random.PRNGKey(22), n_real=4, m_max=8)
    query_coords = jax.random.uniform(jax.random.PRNGKey(23), (32, 2))
    target = jax.random.uniform(jax.random.PRNGKey(24), (32,))

    def loss_fn(p: dict) -> jax.Array:
        preds = forward_single(p, tokens, mask, query_coords, cfg)
        return jnp.mean((preds - target) ** 2)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    assert bool(jnp.isfinite(loss))

    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)
    total_grad_norm = sum(float(jnp.linalg.norm(g)) for g in grad_leaves)
    assert total_grad_norm > 0.0
