"""Temperature normalization, hotspot-weighted MSE loss, and physical metrics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hotcores.physics.dataset import T_AMBIENT

# Typical temperature rise above ambient is 0..50 C; dividing by 25 C puts
# network targets cleanly in ~[0.0, 2.0] for stable gradient flow.
TEMP_SCALE = 25.0


def normalize_temp(temp: jax.Array | np.ndarray, t_ambient: float = T_AMBIENT):
    """Map physical temperature T (°C) -> O(1) normalized temperature rise."""
    return (temp - t_ambient) / TEMP_SCALE


def denormalize_temp(y_norm: jax.Array | np.ndarray, t_ambient: float = T_AMBIENT):
    """Map network output y_norm back to physical temperature T (°C)."""
    return y_norm * TEMP_SCALE + t_ambient


def weighted_mse_loss(
    preds_norm: jax.Array,
    targets_norm: jax.Array,
    hotspot_weight: float = 1.0,
) -> jax.Array:
    """Pointwise MSE with extra emphasis on high-temperature hotspot regions.

    Args:
        preds_norm:     (B, N_q) predicted normalized temperature rise
        targets_norm:   (B, N_q) ground-truth normalized temperature rise
        hotspot_weight: extra weight proportional to local temperature rise
                        (0.0 = pure unweighted MSE; 1.0 = ~2-3x weight on hotspots)
    """
    weights = 1.0 + hotspot_weight * jnp.clip(targets_norm, 0.0, 3.0)
    return jnp.mean(weights * (preds_norm - targets_norm) ** 2)


def compute_physical_metrics(
    pred_temp: np.ndarray,
    true_temp: np.ndarray,
    t_ambient: float = T_AMBIENT,
) -> dict[str, float]:
    """Compute engineering thermal accuracy metrics in °C and relative L2.

    Args:
        pred_temp: (N, H, W) predicted temperature fields in °C
        true_temp: (N, H, W) FVM ground-truth temperature fields in °C
    """
    err = pred_temp - true_temp
    mae_c = float(np.mean(np.abs(err)))
    rmse_c = float(np.sqrt(np.mean(err**2)))

    # Relative L2 on excess temperature rise (strict scientific ML PDE metric)
    true_rise = true_temp - t_ambient
    per_scene_num = np.linalg.norm(err.reshape(err.shape[0], -1), axis=-1)
    per_scene_den = np.linalg.norm(true_rise.reshape(true_rise.shape[0], -1), axis=-1)
    rel_l2 = float(np.mean(per_scene_num / np.maximum(per_scene_den, 1e-8)))

    # Peak hotspot temperature error per scene (what matters for thermal failure!)
    pred_peaks = np.max(pred_temp, axis=(1, 2))
    true_peaks = np.max(true_temp, axis=(1, 2))
    peak_mae_c = float(np.mean(np.abs(pred_peaks - true_peaks)))

    return {
        "mae_c": mae_c,
        "rmse_c": rmse_c,
        "rel_l2": rel_l2,
        "peak_mae_c": peak_mae_c,
    }
