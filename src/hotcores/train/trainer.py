"""Pure-JAX functional training step (Optax AdamW + jit) and evaluation utilities."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from hotcores.model.attention import PyTree
from hotcores.model.perceiver import ModelConfig, forward_batch
from hotcores.physics.dataset import GRID_SIZE, T_AMBIENT
from hotcores.physics.domain import make_cell_centered_grid
from hotcores.train.losses import (
    compute_physical_metrics,
    denormalize_temp,
    weighted_mse_loss,
)


def make_grid_coords(n: int = GRID_SIZE) -> np.ndarray:
    """Return flattened (n*n, 2) cell-centered (x, y) coordinates matching temp.reshape(-1)."""
    x_1d, y_1d, _ = make_cell_centered_grid(n)
    xx, yy = np.meshgrid(x_1d, y_1d, indexing="xy")
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def make_optimizer(
    total_steps: int,
    peak_lr: float = 2e-3,
    weight_decay: float = 1e-4,
) -> optax.GradientTransformation:
    """Warmup + cosine-decay AdamW with global gradient-norm clipping."""
    warmup_steps = max(1, int(0.05 * total_steps))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-4,
        peak_value=peak_lr,
        warmup_steps=warmup_steps,
        decay_steps=max(total_steps, warmup_steps + 1),
        end_value=1e-5,
    )
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
    )


def make_train_step(
    optimizer: optax.GradientTransformation,
    cfg: ModelConfig = ModelConfig(),
    hotspot_weight: float = 1.0,
):
    """Build a `@jax.jit`-compiled pure functional training step."""

    @jax.jit
    def train_step(
        params: PyTree,
        opt_state: optax.OptState,
        tokens: jax.Array,
        mask: jax.Array,
        query_coords: jax.Array,
        targets_norm: jax.Array,
    ) -> tuple[PyTree, optax.OptState, jax.Array]:
        """Run one forward + backward + AdamW update step on a batch of scenes.

        Args:
            params:       current model parameter PyTree
            opt_state:    current Optax optimizer state (Adam momentum/variance)
            tokens:       (B, M, 9) object tokens
            mask:         (B, M) boolean mask
            query_coords: (B, N_q, 2) randomly sampled query coordinates per scene
            targets_norm: (B, N_q) normalized target temperature rises

        Returns:
            (new_params, new_opt_state, loss)
        """
        def loss_fn(p: PyTree) -> jax.Array:
            preds = forward_batch(p, tokens, mask, query_coords, cfg)
            return weighted_mse_loss(preds, targets_norm, hotspot_weight=hotspot_weight)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return (new_params, new_opt_state, loss)
    return train_step


def predict_full_grid(
    params: PyTree,
    tokens: np.ndarray,
    mask: np.ndarray,
    cfg: ModelConfig = ModelConfig(),
    grid_size: int = GRID_SIZE,
    batch_size: int = 32,
    t_ambient: float = T_AMBIENT,
) -> np.ndarray:
    """Evaluate trained model on every cell of an n x n grid for a whole split."""
    grid_xy = jnp.asarray(make_grid_coords(grid_size))  # (n^2, 2)

    @jax.jit
    def _eval_batch(p: PyTree, tok_b: jax.Array, mask_b: jax.Array) -> jax.Array:
        b = tok_b.shape[0]
        q_b = jnp.broadcast_to(grid_xy[None, :, :], (b, grid_xy.shape[0], 2))
        return forward_batch(p, tok_b, mask_b, q_b, cfg=cfg)

    n_scenes = tokens.shape[0]
    preds_list: list[np.ndarray] = []
    for start in range(0, n_scenes, batch_size):
        end = min(start + batch_size, n_scenes)
        y_norm = _eval_batch(
            params,
            jnp.asarray(tokens[start:end]),
            jnp.asarray(mask[start:end]),
        )
        t_pred = np.asarray(denormalize_temp(y_norm, t_ambient=t_ambient))
        preds_list.append(t_pred.reshape(end - start, grid_size, grid_size))

    return np.concatenate(preds_list, axis=0)


def evaluate_split(
    params: PyTree,
    split: dict[str, np.ndarray],
    cfg: ModelConfig = ModelConfig(),
    batch_size: int = 32,
) -> dict[str, float]:
    """Predict full 64x64 fields on a dataset split and compute physical °C metrics."""
    t_amb = float(split["t_ambient"])
    grid_size = int(split["temp"].shape[1])
    pred_temp = predict_full_grid(
        params,
        split["tokens"],
        split["mask"],
        cfg=cfg,
        grid_size=grid_size,
        batch_size=batch_size,
        t_ambient=t_amb,
    )
    return compute_physical_metrics(pred_temp, split["temp"], t_ambient=t_amb)


def save_checkpoint(
    path: str | Path,
    params: PyTree,
    cfg: ModelConfig,
    history: dict[str, list[float]],
    metrics: dict[str, Any],
) -> None:
    """Save trained model parameters (as plain NumPy PyTree), config, and history."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params_np = jax.tree_util.tree_map(np.asarray, params)
    payload = {
        "params": params_np,
        "cfg": cfg,
        "history": history,
        "metrics": metrics,
    }
    with out_path.open("wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load saved checkpoint and convert parameter leaves back to JAX arrays."""
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    payload["params"] = jax.tree_util.tree_map(jnp.asarray, payload["params"])
    return payload


class EarlyStopper:
    """Stop training when validation metric fails to improve by `min_delta` for `patience` evals."""

    def __init__(self, patience: int = 2, min_delta: float = 0.002) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float = float("inf")
        self.stale_evals: int = 0

    def update(self, val_metric: float) -> bool:
        """Record a new validation metric and return True if training should stop."""
        if self.patience <= 0:
            return False
        if val_metric < self.best - self.min_delta:
            self.best = val_metric
            self.stale_evals = 0
            return False
        self.stale_evals += 1
        return self.stale_evals >= self.patience
