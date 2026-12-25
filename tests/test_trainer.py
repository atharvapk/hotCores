"""Verification tests for the pure-JAX functional training step."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from hotcores.model.perceiver import ModelConfig, init_model_params
from hotcores.train.trainer import EarlyStopper, make_optimizer, make_train_step


def test_early_stopper_triggers_after_patience() -> None:
    """EarlyStopper resets on >= min_delta gains and triggers after `patience` stale evals."""
    stopper = EarlyStopper(patience=2, min_delta=0.002)
    assert stopper.update(0.500) is False  # new best
    assert stopper.update(0.200) is False  # new best
    assert stopper.update(0.199) is False  # improvement < 0.002 -> stale 1
    assert stopper.update(0.1985) is True  # still < best - 0.002 -> stale 2 -> stop

    disabled = EarlyStopper(patience=0, min_delta=0.002)
    assert disabled.update(0.5) is False
    assert disabled.update(0.5) is False


def test_train_step_reduces_loss_on_tiny_batch() -> None:
    """Running 25 functional JAX train_steps strictly reduces loss on a tiny batch."""
    cfg = ModelConfig(d_model=32, n_heads=4, n_self_layers=1, n_cross_layers=1)
    params = init_model_params(jax.random.PRNGKey(0), cfg)
    optimizer = make_optimizer(total_steps=40, peak_lr=5e-3)
    opt_state = optimizer.init(params)
    train_step = make_train_step(optimizer, cfg=cfg, hotspot_weight=1.0)

    k1, k2 = jax.random.split(jax.random.PRNGKey(42))
    tokens = jax.random.uniform(k1, (4, 8, 9), dtype=jnp.float32)
    mask = jnp.broadcast_to(
        jnp.array([True, True, True, True, False, False, False, False]), (4, 8)
    )
    tokens = jnp.where(mask[:, :, None], tokens, 0.0)
    query_coords = jax.random.uniform(k2, (4, 32, 2), dtype=jnp.float32)
    # Smooth synthetic target field depending on query coordinates
    targets_norm = jnp.sin(jnp.pi * query_coords[:, :, 0]) * jnp.cos(
        0.5 * jnp.pi * query_coords[:, :, 1]
    )

    losses = []
    for _ in range(25):
        params, opt_state, loss = train_step(
            params, opt_state, tokens, mask, query_coords, targets_norm
        )
        assert bool(jnp.isfinite(loss))
        losses.append(float(loss))

    assert losses[-1] < 0.5 * losses[0], (
        f"Expected loss to drop by >50%, got start={losses[0]:.4f}, end={losses[-1]:.4f}"
    )
