"""Geometric Random Fourier Feature and pairwise relative-geometry encodings in pure JAX.

Maps (x, y) -> [x, y, sin(2*pi*coords@B), cos(2*pi*coords@B)] to overcome MLP
spectral bias around sharp hotspots and core edges.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def init_fourier_basis(
    key: jax.Array,
    num_frequencies: int = 16,
    sigma: float = 3.0,
) -> jax.Array:
    """Sample a 2D frequency matrix B of shape (2, num_frequencies) ~ N(0, sigma^2)."""
    return jax.random.normal(key, (2, num_frequencies), dtype=jnp.float32) * sigma


def fourier_encode(coords: jax.Array, B: jax.Array) -> jax.Array:
    """Encode 2D coordinates (..., 2) into [coords, sin(2*pi*coords@B), cos(2*pi*coords@B)].

    Args:
        coords: (..., 2) spatial coordinates in [0, 1]^2
        B:      (2, num_frequencies) spatial frequency matrix

    Returns:
        features: (..., 2 + 2 * num_frequencies) encoded spatial features
    """
    proj = 2.0 * jnp.pi * (coords @ B)
    return jnp.concatenate([coords, jnp.sin(proj), jnp.cos(proj)], axis=-1)


PAIRWISE_GEOM_DIM = 9


def compute_pairwise_geom(
    q_xy: jax.Array,
    tokens: jax.Array,
    kv_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute translation-invariant relative geometry between queries and physical objects.

    Encodes pairwise displacement, Euclidean distance, 2D Green's-function log(r),
    and smooth containment indicators inside each core circle / insulating cap box.

    Args:
        q_xy:    (N_q, 2) query coordinates (x, y)
        tokens:  (M, 9)   object tokens (cols 0:2 = center x,y; cols 2:4 = half_w, half_h)
        kv_mask: optional (M,) boolean mask (zeros out padded columns cleanly)

    Returns:
        rel_geom: (N_q, M, 9) pairwise relative geometric features
    """
    dx = q_xy[:, None, 0] - tokens[None, :, 0]  # (N_q, M)
    dy = q_xy[:, None, 1] - tokens[None, :, 1]  # (N_q, M)
    dist = jnp.sqrt(dx**2 + dy**2 + 1e-6)
    log_dist = jnp.log(dist + 0.02)  # 2D Laplace Green's function kernel ~ ln(r)
    inv_dist = 1.0 / (dist + 0.05)

    hw = jnp.maximum(jnp.abs(tokens[None, :, 2]), 0.02)
    hh = jnp.maximum(jnp.abs(tokens[None, :, 3]), 0.02)
    nx = jnp.abs(dx) / hw
    ny = jnp.abs(dy) / hh
    r_norm = jnp.sqrt(nx**2 + ny**2 + 1e-6)

    # Smooth containment: ~1.0 inside core circle / cap rectangle, ~0.0 outside
    inside_circle = jax.nn.sigmoid(8.0 * (1.0 - r_norm))
    inside_box = jax.nn.sigmoid(8.0 * (1.0 - jnp.maximum(nx, ny)))

    rel_geom = jnp.stack(
        [
            dx,
            dy,
            dist,
            log_dist,
            inv_dist,
            jnp.clip(r_norm, 0.0, 5.0),
            jnp.exp(-0.5 * r_norm**2),
            inside_circle,
            inside_box,
        ],
        axis=-1,
    )
    if kv_mask is not None:
        rel_geom = jnp.where(kv_mask[None, :, None], rel_geom, 0.0)
    return rel_geom
