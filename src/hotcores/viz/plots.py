"""Visualization utilities for HotCores predictions, error maps, and attention weights."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from hotcores.model.attention import PyTree
from hotcores.model.perceiver import ModelConfig, forward_single
from hotcores.physics.dataset import GRID_SIZE, T_AMBIENT
from hotcores.train.losses import denormalize_temp
from hotcores.train.trainer import make_grid_coords


def _draw_scene_overlays(
    ax: plt.Axes,
    tokens: np.ndarray,
    mask: np.ndarray,
    label_objects: bool = False,
    highlight_idx: int | None = None,
) -> list[str]:
    """Draw cyan circles for HotCores and dashed yellow box for InsulatingCap."""
    labels: list[str] = []
    core_num = 1
    for i, (tok, valid) in enumerate(zip(tokens, mask)):
        if not valid:
            continue
        x, y, hw, hh, _, _, _, is_core, is_cap = tok
        is_hi = highlight_idx == i
        if is_core > 0.5:
            lbl = f"C{core_num}"
            labels.append(lbl)
            core_num += 1
            circ = patches.Circle(
                (x, y),
                radius=hw,
                fill=False,
                edgecolor="#22d3ee" if not is_hi else "#bef264",
                linewidth=2.4 if is_hi else 1.4,
            )
            ax.add_patch(circ)
            if label_objects:
                ax.text(
                    x,
                    y,
                    lbl,
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        facecolor="black",
                        edgecolor="none",
                        alpha=0.55,
                    ),
                )
        elif is_cap > 0.5:
            lbl = "Cap"
            labels.append(lbl)
            rect = patches.Rectangle(
                (x - hw, y - hh),
                2.0 * hw,
                2.0 * hh,
                fill=False,
                edgecolor="#fde047" if not is_hi else "#bef264",
                linestyle="--",
                linewidth=2.6 if is_hi else 1.8,
            )
            ax.add_patch(rect)
            if label_objects:
                ax.text(
                    x,
                    y + hh - 0.04,
                    "Cap",
                    color="#fde047",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="top",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        facecolor="black",
                        edgecolor="none",
                        alpha=0.55,
                    ),
                )
    return labels


def get_object_labels(tokens: np.ndarray, mask: np.ndarray) -> list[str]:
    """Return human-readable names ['C1', 'C2', ..., 'Cap'] for valid tokens."""
    labels: list[str] = []
    c_idx = 1
    for tok, valid in zip(tokens, mask):
        if not valid:
            continue
        if tok[7] > 0.5:
            labels.append(f"C{c_idx}")
            c_idx += 1
        elif tok[8] > 0.5:
            labels.append("Cap")
    return labels


def predict_single_with_attn(
    params: PyTree,
    tokens: np.ndarray,
    mask: np.ndarray,
    cfg: ModelConfig,
    grid_size: int = GRID_SIZE,
    t_ambient: float = T_AMBIENT,
) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    """Run forward_single on an n x n grid and return (T_pred_C, attn_maps_np)."""
    grid_xy = jnp.asarray(make_grid_coords(grid_size))
    preds_norm, attn_maps = forward_single(
        params,
        jnp.asarray(tokens),
        jnp.asarray(mask),
        grid_xy,
        cfg=cfg,
        return_attn=True,
    )
    t_pred = np.asarray(denormalize_temp(preds_norm, t_ambient=t_ambient)).reshape(
        grid_size, grid_size
    )
    attn_np = {
        "self": [np.asarray(w) for w in attn_maps["self"]],
        "cross": [np.asarray(w) for w in attn_maps["cross"]],
    }
    return t_pred, attn_np


def plot_prediction_comparison(
    params: PyTree,
    cfg: ModelConfig,
    val_split: dict[str, np.ndarray],
    ood_split: dict[str, np.ndarray],
    out_path: Path,
    title_prefix: str = "HotCores",
    val_indices: tuple[int, int] = (0, 2),
    ood_index: int = 0,
) -> None:
    """Plot 3 scenes (2 Val + 1 OOD): Ground Truth, Prediction, and |Error|."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_amb = float(val_split["t_ambient"])

    cases = [
        (val_split, val_indices[0], "Val (In-Dist)"),
        (val_split, val_indices[1], "Val (In-Dist)"),
        (ood_split, ood_index, "Test OOD (6–7 Cores)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 11.4), constrained_layout=True)

    for row_i, (split, idx, tag) in enumerate(cases):
        tokens = split["tokens"][idx]
        mask = split["mask"][idx]
        t_true = split["temp"][idx]
        n_cores = int(split["n_cores"][idx])
        t_pred, _ = predict_single_with_attn(params, tokens, mask, cfg, t_ambient=t_amb)

        err = np.abs(t_pred - t_true)
        rel_l2 = np.linalg.norm(t_pred - t_true) / max(
            np.linalg.norm(t_true - t_amb), 1e-8
        )
        peak_err = abs(float(t_pred.max()) - float(t_true.max()))
        vmax = max(float(t_true.max()), float(t_pred.max()))

        # Col 0: Ground Truth
        ax0 = axes[row_i, 0]
        im0 = ax0.imshow(
            t_true, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=t_amb, vmax=vmax
        )
        _draw_scene_overlays(ax0, tokens, mask, label_objects=True)
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03).set_label("°C", fontsize=8)
        ax0.set_title(f"{tag} ({n_cores} cores)\nFVM Truth | Max {t_true.max():.1f}°C", fontsize=9.5)
        ax0.set_ylabel("y (Insulated)")

        # Col 1: Prediction
        ax1 = axes[row_i, 1]
        im1 = ax1.imshow(
            t_pred, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=t_amb, vmax=vmax
        )
        _draw_scene_overlays(ax1, tokens, mask, label_objects=False)
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03).set_label("°C", fontsize=8)
        ax1.set_title(
            f"JAX Prediction | Max {t_pred.max():.1f}°C\nrelL2={100*rel_l2:.1f}% | Peak Err={peak_err:.2f}°C",
            fontsize=9.5,
        )

        # Col 2: Absolute Error
        ax2 = axes[row_i, 2]
        im2 = ax2.imshow(
            err, origin="lower", extent=[0, 1, 0, 1], cmap="magma", vmin=0.0
        )
        _draw_scene_overlays(ax2, tokens, mask, label_objects=False)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03).set_label("|ΔT| °C", fontsize=8)
        ax2.set_title(
            f"Absolute Error |T_hat - T_true|\nMAE={err.mean():.2f}°C | Max Err={err.max():.2f}°C",
            fontsize=9.5,
        )

        if row_i == 2:
            for a in (ax0, ax1, ax2):
                a.set_xlabel("x (Cold Rails at x=0, 1)")

    fig.suptitle(
        f"{title_prefix}: Ground Truth vs. Prediction vs. Error (Cyan = Cores, Dashed Yellow = Cap)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_attention_interpretability(
    params: PyTree,
    cfg: ModelConfig,
    split: dict[str, np.ndarray],
    idx: int,
    out_cross_path: Path,
    out_self_path: Path,
) -> None:
    """Visualize physical Cross-Attention spatial maps and Self-Attention coupling matrix."""
    out_cross_path.parent.mkdir(parents=True, exist_ok=True)
    t_amb = float(split["t_ambient"])
    tokens = split["tokens"][idx]
    mask = split["mask"][idx]
    t_true = split["temp"][idx]

    t_pred, attn_maps = predict_single_with_attn(params, tokens, mask, cfg, t_ambient=t_amb)
    valid_indices = [i for i, v in enumerate(mask) if v]
    labels = get_object_labels(tokens, mask)
    n_valid = len(valid_indices)

    # --- Figure 1: Cross-Attention Spatial Maps (last cross-attention layer) ---
    # Shape: (n_heads, 4096, M_max) -> average over heads -> (64, 64, M_max)
    w_cross_last = attn_maps["cross"][-1]
    w_cross_mean = w_cross_last.mean(axis=0).reshape(GRID_SIZE, GRID_SIZE, -1)

    n_panels = n_valid + 1
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.6 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    # Panel 0: Predicted temperature field with labeled objects
    ax0 = axes_flat[0]
    im0 = ax0.imshow(t_pred, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=t_amb)
    _draw_scene_overlays(ax0, tokens, mask, label_objects=True)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03).set_label("°C", fontsize=8)
    ax0.set_title("Predicted T(x, y)", fontsize=10, fontweight="bold")

    # Panels 1..n_valid: Spatial cross-attention weight map for each object!
    for p_i, (tok_i, lbl) in enumerate(zip(valid_indices, labels), start=1):
        ax = axes_flat[p_i]
        w_map = w_cross_mean[:, :, tok_i]
        im = ax.imshow(w_map, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=0.0)
        _draw_scene_overlays(ax, tokens, mask, label_objects=False, highlight_idx=tok_i)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("α weight", fontsize=8)
        ax.set_title(f"Cross-Attn to {lbl}\n(max α={w_map.max():.2f})", fontsize=9.8)

    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Physical Cross-Attention Maps: Where on the Plate Does the Model Attend to Each Object?",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_cross_path, dpi=180)
    plt.close(fig)

    # --- Figure 2: Self-Attention Coupling Matrix + Per-Head Cross-Attn Preview ---
    if attn_maps["self"]:
        w_self = attn_maps["self"][-1][:, :n_valid, :n_valid]  # (n_heads, n_valid, n_valid)
        w_self_mean = w_self.mean(axis=0)

        fig2, (ax_geo, ax_mat) = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
        im_g = ax_geo.imshow(t_true, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=t_amb)
        _draw_scene_overlays(ax_geo, tokens, mask, label_objects=True)
        fig2.colorbar(im_g, ax=ax_geo, fraction=0.046, pad=0.03).set_label("°C", fontsize=8)
        ax_geo.set_title("Physical Plate Layout (FVM Truth)", fontsize=10.5, fontweight="bold")
        ax_geo.set_xlabel("x (Cold Rails)")
        ax_geo.set_ylabel("y (Insulated)")

        im_m = ax_mat.imshow(w_self_mean, cmap="Purples", vmin=0.0, vmax=1.0)
        ax_mat.set_xticks(range(n_valid))
        ax_mat.set_yticks(range(n_valid))
        ax_mat.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax_mat.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
        ax_mat.set_xlabel("Key Object (Attended To)", fontsize=9.5)
        ax_mat.set_ylabel("Query Object (Receiving Info)", fontsize=9.5)
        ax_mat.set_title("Self-Attention Coupling Matrix (Mean Across 4 Heads)", fontsize=10.5, fontweight="bold")
        for r in range(n_valid):
            for c in range(n_valid):
                val = w_self_mean[r, c]
                ax_mat.text(
                    c,
                    r,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.5 else "#1f2937",
                    fontsize=9,
                    fontweight="bold",
                )
        fig2.colorbar(im_m, ax=ax_mat, fraction=0.046, pad=0.03).set_label("Weight", fontsize=8)
        fig2.suptitle("Self-Attention: Learned Global Thermal Coupling Between Cores & Cap", fontsize=12, fontweight="bold")
        fig2.savefig(out_self_path, dpi=180)
        plt.close(fig2)


def plot_super_resolution(
    params: PyTree,
    cfg: ModelConfig,
    split: dict[str, np.ndarray],
    idx: int,
    out_path: Path,
    hi_res: int = 128,
) -> None:
    """Demonstrate mesh-free continuous querying at 128x128 (4x denser than 64x64 train)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_amb = float(split["t_ambient"])
    tokens = split["tokens"][idx]
    mask = split["mask"][idx]
    t_true = split["temp"][idx]

    t_pred_64, _ = predict_single_with_attn(params, tokens, mask, cfg, grid_size=64, t_ambient=t_amb)
    t_pred_hi, _ = predict_single_with_attn(params, tokens, mask, cfg, grid_size=hi_res, t_ambient=t_amb)
    vmax = max(float(t_true.max()), float(t_pred_hi.max()))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), constrained_layout=True)
    panels = [
        (t_true, "FVM Ground Truth (64×64)"),
        (t_pred_64, "Model Prediction (64×64)"),
        (t_pred_hi, f"Zero-Shot Super-Resolution ({hi_res}×{hi_res})"),
    ]
    for ax, (field, ttl) in zip(axes, panels):
        im = ax.imshow(field, origin="lower", extent=[0, 1, 0, 1], cmap="inferno", vmin=t_amb, vmax=vmax)
        _draw_scene_overlays(ax, tokens, mask, label_objects=False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("°C", fontsize=8)
        ax.set_title(f"{ttl}\nMax {field.max():.1f}°C", fontsize=10)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.suptitle(
        "Continuous Field Querying via Cross-Attention (Trained on 64×64, Queried at 128×128)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
