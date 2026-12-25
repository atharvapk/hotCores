"""HotCores Perceiver / Neural-Operator Model in pure JAX.

End-to-end architecture (see `figures/diagrams/architecture.jpg`):
  1. Token Encoder:        Fourier(x, y) + raw features (9 -> d_model=64)
  2. Self-Attention Stack: 2 layers of 4-head Self-Attention over M objects -> H_enc (M, 64)
  3. Query Encoder:        Fourier(x_q, y_q) + MLP (2 -> d_model=64) -> H_q (N_q, 64)
  4. Cross-Attention:      2 layers of 4-head Cross-Attention (Q=H_q, K/V=H_enc) -> Z (N_q, 64)
  5. Temperature Head:     MLP (64 -> 64 -> 1) predicting normalized temperature rise delta_T

Note on batching:
  `forward_single` handles ONE scene `(M, 9)` + `(N_q, 2)` -> `(N_q,)`.
  `forward_batch` wraps `forward_single` with `jax.vmap` in one line!
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from hotcores.model.attention import (
    PyTree,
    cross_attn_block,
    init_cross_attn_block,
    init_layernorm,
    init_mlp,
    init_self_attn_block,
    layer_norm,
    mlp,
    self_attn_block,
)
from hotcores.model.encoding import (
    PAIRWISE_GEOM_DIM,
    compute_pairwise_geom,
    fourier_encode,
    init_fourier_basis,
)


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for HotCoreAttentionNet."""

    token_dim: int = 9
    d_model: int = 64
    n_heads: int = 4
    n_self_layers: int = 2
    n_cross_layers: int = 2
    num_frequencies: int = 16
    fourier_sigma: float = 3.0
    ffn_mult: int = 2
    use_rel_geom: bool = True


def init_model_params(key: jax.Array, cfg: ModelConfig = ModelConfig()) -> PyTree:
    """Initialize all model weights as a pure-JAX nested dictionary (PyTree)."""
    keys = jax.random.split(key, 5 + cfg.n_self_layers + cfg.n_cross_layers)
    k_idx = 0

    fourier_dim = 2 + 2 * cfg.num_frequencies  # [x, y, sin(...), cos(...)]
    # Object token input = Fourier(x, y) + remaining (token_dim - 2) physical features
    token_enc_in = fourier_dim + (cfg.token_dim - 2)

    params: PyTree = {}
    params["fourier_B"] = init_fourier_basis(
        keys[k_idx], num_frequencies=cfg.num_frequencies, sigma=cfg.fourier_sigma
    )
    k_idx += 1

    params["token_encoder"] = init_mlp(
        keys[k_idx], token_enc_in, cfg.d_model * 2, cfg.d_model
    )
    k_idx += 1

    params["query_encoder"] = init_mlp(
        keys[k_idx], fourier_dim, cfg.d_model * 2, cfg.d_model
    )
    k_idx += 1

    rel_dim = PAIRWISE_GEOM_DIM if getattr(cfg, "use_rel_geom", False) else 0

    params["self_blocks"] = [
        init_self_attn_block(
            keys[k_idx + i],
            cfg.d_model,
            cfg.n_heads,
            ffn_mult=cfg.ffn_mult,
            rel_geom_dim=rel_dim,
        )
        for i in range(cfg.n_self_layers)
    ]
    k_idx += cfg.n_self_layers

    params["cross_blocks"] = [
        init_cross_attn_block(
            keys[k_idx + i],
            cfg.d_model,
            cfg.n_heads,
            ffn_mult=cfg.ffn_mult,
            rel_geom_dim=rel_dim,
        )
        for i in range(cfg.n_cross_layers)
    ]
    k_idx += cfg.n_cross_layers

    params["head_ln"] = init_layernorm(cfg.d_model)
    params["temp_head"] = init_mlp(keys[k_idx], cfg.d_model, cfg.d_model, 1)

    return params


def count_parameters(params: PyTree) -> int:
    """Count total scalar parameters across the PyTree."""
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


def forward_single(
    params: PyTree,
    tokens: jax.Array,
    mask: jax.Array,
    query_coords: jax.Array,
    cfg: ModelConfig = ModelConfig(),
    return_attn: bool = False,
) -> jax.Array | tuple[jax.Array, dict[str, list[jax.Array]]]:
    """Predict scalar temperature output at `N_q` query coordinates for ONE scene.

    Args:
        params:       parameter PyTree from `init_model_params`
        tokens:       (M, 9) object tokens
        mask:         (M,) boolean mask (True = valid object, False = padding)
        query_coords: (N_q, 2) arbitrary (x, y) points in [0, 1]^2
        cfg:          ModelConfig
        return_attn:  if True, also return dict of self/cross attention weight maps

    Returns:
        preds: (N_q,) scalar predictions at each query coordinate
        (optional) attn_maps: {"self": [(H, M, M), ...], "cross": [(H, N_q, M), ...]}
    """
    B = params["fourier_B"]

    # 1. Encode physical object tokens: Fourier(x, y) + [hw, hh, q, k, cap, is_c, is_p]
    obj_xy = tokens[:, :2]
    obj_phys = tokens[:, 2:]
    obj_feat = jnp.concatenate([fourier_encode(obj_xy, B), obj_phys], axis=-1)
    h = mlp(params["token_encoder"], obj_feat)
    h = jnp.where(mask[:, None], h, 0.0)

    use_rel = getattr(cfg, "use_rel_geom", False)
    rel_self = compute_pairwise_geom(obj_xy, tokens, kv_mask=mask) if use_rel else None
    rel_cross = (
        compute_pairwise_geom(query_coords, tokens, kv_mask=mask) if use_rel else None
    )

    # 2. Self-Attention stack: cores & insulating cap couple globally
    self_attn_list: list[jax.Array] = []
    for block_params in params["self_blocks"]:
        h, w_self = self_attn_block(
            block_params, h, mask, n_heads=cfg.n_heads, rel_geom=rel_self
        )
        self_attn_list.append(w_self)

    # 3. Encode arbitrary spatial query coordinates (x_q, y_q)
    q_feat = fourier_encode(query_coords, B)
    h_q = mlp(params["query_encoder"], q_feat)

    # 4. Cross-Attention stack: query points attend to enriched objects H_enc
    cross_attn_list: list[jax.Array] = []
    for block_params in params["cross_blocks"]:
        h_q, w_cross = cross_attn_block(
            block_params, h_q, h, mask, n_heads=cfg.n_heads, rel_geom=rel_cross
        )
        cross_attn_list.append(w_cross)

    # 5. Pointwise temperature MLP head -> scalar per query coordinate
    out = mlp(params["temp_head"], layer_norm(params["head_ln"], h_q))
    preds = jnp.squeeze(out, axis=-1)  # (N_q,)

    if return_attn:
        return preds, {"self": self_attn_list, "cross": cross_attn_list}
    return preds


def forward_batch(
    params: PyTree,
    tokens_batch: jax.Array,
    mask_batch: jax.Array,
    query_coords_batch: jax.Array,
    cfg: ModelConfig = ModelConfig(),
) -> jax.Array:
    """Vectorized batched forward pass via `jax.vmap` (zero manual batch axes!).

    Args:
        tokens_batch:       (B, M, 9)
        mask_batch:         (B, M)
        query_coords_batch: (B, N_q, 2)

    Returns:
        preds: (B, N_q)
    """
    return jax.vmap(
        lambda tok, m, q: forward_single(params, tok, m, q, cfg=cfg, return_attn=False)
    )(tokens_batch, mask_batch, query_coords_batch)
