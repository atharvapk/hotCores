"""Multi-Head Self-Attention and Cross-Attention in pure JAX.

A single `multi_head_attention(params, q_in, kv_in, n_heads, kv_mask, ...)` primitive
supports both Self-Attention (q_in = kv_in = H) and Cross-Attention (q_in = H_q,
kv_in = H_enc), with optional relative-geometry score bias and pairwise edge values.

All functions operate on a single unbatched scene; batching is handled via `jax.vmap`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

PyTree = dict[str, Any]


# ---------------------------------------------------------------------------
# Pure-JAX layer primitives
# ---------------------------------------------------------------------------


def init_linear(key: jax.Array, in_dim: int, out_dim: int) -> PyTree:
    """Xavier/Glorot normal initialization for a dense layer y = x @ W + b."""
    scale = jnp.sqrt(2.0 / (in_dim + out_dim))
    W = jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * scale
    b = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {"W": W, "b": b}


def linear(params: PyTree, x: jax.Array) -> jax.Array:
    """Apply affine projection y = x @ W + b along the last axis."""
    return x @ params["W"] + params["b"]


def init_layernorm(dim: int) -> PyTree:
    """Initialize LayerNorm scale (gamma=1) and shift (beta=0)."""
    return {
        "gamma": jnp.ones((dim,), dtype=jnp.float32),
        "beta": jnp.zeros((dim,), dtype=jnp.float32),
    }


def layer_norm(params: PyTree, x: jax.Array, eps: float = 1e-5) -> jax.Array:
    """Normalize each token vector independently along its feature axis (-1)."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    normed = (x - mean) / jnp.sqrt(var + eps)
    return normed * params["gamma"] + params["beta"]


def init_mlp(key: jax.Array, in_dim: int, hidden_dim: int, out_dim: int) -> PyTree:
    """Initialize a 2-layer GELU MLP."""
    k1, k2 = jax.random.split(key)
    return {
        "fc1": init_linear(k1, in_dim, hidden_dim),
        "fc2": init_linear(k2, hidden_dim, out_dim),
    }


def mlp(params: PyTree, x: jax.Array) -> jax.Array:
    """Apply 2-layer GELU MLP."""
    h = jax.nn.gelu(linear(params["fc1"], x))
    return linear(params["fc2"], h)


# ---------------------------------------------------------------------------
# Multi-Head Attention (Self & Cross)
# ---------------------------------------------------------------------------


def init_mha_params(key: jax.Array, d_model: int, n_heads: int) -> PyTree:
    """Initialize Q, K, V, and output projection matrices for Multi-Head Attention."""
    if d_model % n_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
    kq, kk, kv, ko = jax.random.split(key, 4)
    return {
        "q_proj": init_linear(kq, d_model, d_model),
        "k_proj": init_linear(kk, d_model, d_model),
        "v_proj": init_linear(kv, d_model, d_model),
        "o_proj": init_linear(ko, d_model, d_model),
    }


def scaled_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_mask: jax.Array | None = None,
    attn_bias: jax.Array | None = None,
    edge_v: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute scaled dot-product attention across all heads in parallel.

    Args:
        q:         (n_heads, N_q, d_k) Queries
        k:         (n_heads, M,   d_k) Keys
        v:         (n_heads, M,   d_k) Values
        kv_mask:   optional (M,) boolean mask (True = real object, False = padded slot)
        attn_bias: optional (n_heads, N_q, M) learned relative-geometry score bias
        edge_v:    optional (n_heads, N_q, M, d_k) pairwise relative-geometry value offset

    Returns:
        out:     (n_heads, N_q, d_k) weighted combination of Values
        weights: (n_heads, N_q, M)   attention probabilities alpha (rows sum to 1)
    """
    d_k = q.shape[-1]
    scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / jnp.sqrt(d_k)
    if attn_bias is not None:
        scores = scores + attn_bias
    if kv_mask is not None:
        scores = jnp.where(kv_mask[None, None, :], scores, -1e9)
    weights = jax.nn.softmax(scores, axis=-1)
    out = jnp.matmul(weights, v)
    if edge_v is not None:
        out = out + jnp.einsum("hqm,hqmd->hqd", weights, edge_v)

    return (out, weights)


def multi_head_attention(
    params: PyTree,
    q_in: jax.Array,
    kv_in: jax.Array,
    n_heads: int,
    kv_mask: jax.Array | None = None,
    attn_bias: jax.Array | None = None,
    edge_v: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Multi-Head Attention supporting BOTH Self-Attention and Cross-Attention.

    Args:
        params:    dict from `init_mha_params` (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
        q_in:      (N_q, d_model) query sequence (H for self-attn; H_q for cross-attn)
        kv_in:     (M,   d_model) key/value sequence (H for self-attn; H_enc for cross-attn)
        n_heads:   number of parallel attention heads (4)
        kv_mask:   optional (M,) boolean mask for valid key/value objects
        attn_bias: optional (n_heads, N_q, M) relative-geometry attention bias
        edge_v:    optional (n_heads, N_q, M, d_k) relative-geometry edge values

    Returns:
        out:          (N_q, d_model) attended output vectors
        attn_weights: (n_heads, N_q, M) per-head attention weights for visualization
    """
    n_q, d_model = q_in.shape
    m, _ = kv_in.shape
    d_k = d_model // n_heads

    # 1. Project inputs into Q (n_q, d_model), K (m, d_model), V (m, d_model)
    q = linear(params["q_proj"], q_in)
    k = linear(params["k_proj"], kv_in)
    v = linear(params["v_proj"], kv_in)

    q = jnp.transpose(q.reshape(n_q, n_heads, d_k), (1, 0, 2))
    k = jnp.transpose(k.reshape(m, n_heads, d_k), (1, 0, 2))
    v = jnp.transpose(v.reshape(m, n_heads, d_k), (1, 0, 2))
    head_out, attn_weights = scaled_dot_product_attention(
        q, k, v, kv_mask=kv_mask, attn_bias=attn_bias, edge_v=edge_v
    )
    merged = jnp.transpose(head_out, (1, 0, 2)).reshape(n_q, d_model)
    out = linear(params["o_proj"], merged)
    return (out, attn_weights)


# ---------------------------------------------------------------------------
# Pre-LayerNorm Residual Transformer Blocks
# ---------------------------------------------------------------------------


def init_self_attn_block(
    key: jax.Array,
    d_model: int,
    n_heads: int,
    ffn_mult: int = 2,
    rel_geom_dim: int = 0,
) -> PyTree:
    """Initialize one Pre-LN Self-Attention + FFN residual block."""
    k1, k2, k3 = jax.random.split(key, 3)
    block: PyTree = {
        "ln1": init_layernorm(d_model),
        "mha": init_mha_params(k1, d_model, n_heads),
        "ln2": init_layernorm(d_model),
        "ffn": init_mlp(k2, d_model, d_model * ffn_mult, d_model),
    }
    if rel_geom_dim > 0:
        block["rel_bias"] = init_mlp(k3, rel_geom_dim, 32, n_heads)
    return block


def self_attn_block(
    params: PyTree,
    h: jax.Array,
    mask: jax.Array,
    n_heads: int,
    rel_geom: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run one Self-Attention block over object tokens H (M, d_model)."""
    h_norm = layer_norm(params["ln1"], h)
    attn_bias = None
    if rel_geom is not None and "rel_bias" in params:
        # (M, M, rel_dim) -> (M, M, n_heads) -> (n_heads, M, M)
        attn_bias = jnp.transpose(mlp(params["rel_bias"], rel_geom), (2, 0, 1))
    attn_out, weights = multi_head_attention(
        params["mha"],
        q_in=h_norm,
        kv_in=h_norm,
        n_heads=n_heads,
        kv_mask=mask,
        attn_bias=attn_bias,
    )
    h = h + attn_out
    h = h + mlp(params["ffn"], layer_norm(params["ln2"], h))
    # Keep padded object rows cleanly at zero so nothing ever drifts in unused slots
    h = jnp.where(mask[:, None], h, 0.0)
    return h, weights


def init_cross_attn_block(
    key: jax.Array,
    d_model: int,
    n_heads: int,
    ffn_mult: int = 2,
    rel_geom_dim: int = 0,
) -> PyTree:
    """Initialize one Pre-LN Cross-Attention + FFN residual block."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    block: PyTree = {
        "ln_q": init_layernorm(d_model),
        "ln_kv": init_layernorm(d_model),
        "mha": init_mha_params(k1, d_model, n_heads),
        "ln2": init_layernorm(d_model),
        "ffn": init_mlp(k2, d_model, d_model * ffn_mult, d_model),
    }
    if rel_geom_dim > 0:
        block["rel_bias"] = init_mlp(k3, rel_geom_dim, 32, n_heads)
        block["rel_val"] = init_mlp(k4, rel_geom_dim, 32, d_model)
    return block


def cross_attn_block(
    params: PyTree,
    h_q: jax.Array,
    h_enc: jax.Array,
    mask: jax.Array,
    n_heads: int,
    rel_geom: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run one Cross-Attention block: query points H_q attend to encoded objects H_enc."""
    q_norm = layer_norm(params["ln_q"], h_q)
    kv_norm = layer_norm(params["ln_kv"], h_enc)

    attn_bias = None
    edge_v = None
    if rel_geom is not None and "rel_bias" in params:
        n_q, m, _ = rel_geom.shape
        d_k = h_q.shape[-1] // n_heads
        # (N_q, M, n_heads) -> (n_heads, N_q, M)
        attn_bias = jnp.transpose(mlp(params["rel_bias"], rel_geom), (2, 0, 1))
        # (N_q, M, d_model) -> (N_q, M, n_heads, d_k) -> (n_heads, N_q, M, d_k)
        ev = mlp(params["rel_val"], rel_geom).reshape(n_q, m, n_heads, d_k)
        edge_v = jnp.transpose(ev, (2, 0, 1, 3))

    attn_out, weights = multi_head_attention(
        params["mha"],
        q_in=q_norm,
        kv_in=kv_norm,
        n_heads=n_heads,
        kv_mask=mask,
        attn_bias=attn_bias,
        edge_v=edge_v,
    )
    h_q = h_q + attn_out
    h_q = h_q + mlp(params["ffn"], layer_norm(params["ln2"], h_q))
    return h_q, weights
