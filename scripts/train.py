"""Train HotCoreAttentionNet in pure JAX + Optax and log in-dist & OOD metrics."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from hotcores.model.perceiver import ModelConfig, count_parameters, init_model_params
from hotcores.physics.dataset import GRID_SIZE, load_split
from hotcores.train.losses import normalize_temp
from hotcores.train.trainer import (
    EarlyStopper,
    evaluate_split,
    make_grid_coords,
    make_optimizer,
    make_train_step,
    save_checkpoint,
)


def plot_training_curve(history: dict[str, list[float]], out_path: Path) -> None:
    """Save train loss + val/OOD relative L2 convergence curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    ax1.plot(history["epoch"], history["train_loss"], color="#2563eb", lw=2.0)
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Weighted MSE Loss (log scale)")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(
        history["eval_epoch"],
        [100.0 * v for v in history["val_rel_l2"]],
        color="#059669",
        lw=2.2,
        marker="o",
        markersize=3.5,
        label="Val (2–5 cores, in-dist)",
    )
    ax2.plot(
        history["eval_epoch"],
        [100.0 * v for v in history["ood_rel_l2"]],
        color="#ea580c",
        lw=2.2,
        marker="s",
        markersize=3.5,
        label="Test OOD (6–7 cores)",
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Relative L2 Field Error (%)")
    ax2.set_title("Full-Grid Validation & OOD Generalization")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("HotCores JAX Training Progress", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HotCoreAttentionNet in JAX")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-queries", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--n-self-layers", type=int, default=2)
    parser.add_argument("--n-cross-layers", type=int, default=2)
    parser.add_argument("--no-rel-geom", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--run-name", type=str, default="rel_geom")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    ckpt_rel = args.out if args.out is not None else f"checkpoints/{args.run_name}_model.pkl"

    root = Path(__file__).resolve().parents[1]
    train_split = load_split(root / "data" / "train.npz")
    val_split = load_split(root / "data" / "val.npz")
    ood_split = load_split(root / "data" / "test_ood.npz")

    t_amb = float(train_split["t_ambient"])
    n_train = train_split["tokens"].shape[0]
    grid_xy = make_grid_coords(GRID_SIZE)  # (4096, 2)
    n_cells = grid_xy.shape[0]

    # Pre-flatten and normalize training target fields -> (N_train, 4096)
    train_targets_flat = normalize_temp(
        train_split["temp"].reshape(n_train, n_cells), t_ambient=t_amb
    ).astype(np.float32)

    cfg = ModelConfig(
        n_self_layers=args.n_self_layers,
        n_cross_layers=args.n_cross_layers,
        use_rel_geom=not args.no_rel_geom,
    )
    params = init_model_params(jax.random.PRNGKey(args.seed), cfg)
    steps_per_epoch = n_train // args.batch_size
    total_steps = args.epochs * steps_per_epoch

    optimizer = make_optimizer(total_steps=total_steps, peak_lr=args.lr)
    opt_state = optimizer.init(params)
    train_step = make_train_step(optimizer, cfg=cfg, hotspot_weight=1.0)

    print(
        f"Training HotCoreAttentionNet | params={count_parameters(params):,} | "
        f"self={cfg.n_self_layers}, cross={cfg.n_cross_layers} | "
        f"epochs={args.epochs}, steps/epoch={steps_per_epoch}, N_q={args.n_queries}"
    )

    rng = np.random.default_rng(args.seed + 100)
    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "eval_epoch": [],
        "val_rel_l2": [],
        "val_peak_mae_c": [],
        "ood_rel_l2": [],
        "ood_peak_mae_c": [],
    }
    best_val_l2 = float("inf")
    best_params = params
    best_metrics: dict[str, dict[str, float]] = {}
    stopper = EarlyStopper(patience=args.patience, min_delta=args.min_delta)

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(n_train)
        epoch_losses: list[float] = []

        for step in range(steps_per_epoch):
            b_idx = perm[step * args.batch_size : (step + 1) * args.batch_size]
            # Sample N_q random spatial query points independently per scene in batch
            q_idx = rng.integers(0, n_cells, size=(args.batch_size, args.n_queries))

            tok_b = jnp.asarray(train_split["tokens"][b_idx])
            mask_b = jnp.asarray(train_split["mask"][b_idx])
            q_coords_b = jnp.asarray(grid_xy[q_idx])  # (B, N_q, 2)
            targ_b = jnp.asarray(
                np.take_along_axis(train_targets_flat[b_idx], q_idx, axis=1)
            )

            params, opt_state, loss = train_step(
                params, opt_state, tok_b, mask_b, q_coords_b, targ_b
            )
            epoch_losses.append(float(loss))

        mean_loss = float(np.mean(epoch_losses))
        history["epoch"].append(float(epoch))
        history["train_loss"].append(mean_loss)

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val_m = evaluate_split(params, val_split, cfg=cfg)
            ood_m = evaluate_split(params, ood_split, cfg=cfg)
            history["eval_epoch"].append(float(epoch))
            history["val_rel_l2"].append(val_m["rel_l2"])
            history["val_peak_mae_c"].append(val_m["peak_mae_c"])
            history["ood_rel_l2"].append(ood_m["rel_l2"])
            history["ood_peak_mae_c"].append(ood_m["peak_mae_c"])

            marker = ""
            if val_m["rel_l2"] < best_val_l2:
                best_val_l2 = val_m["rel_l2"]
                best_params = params
                best_metrics = {"val": val_m, "test_ood": ood_m}
                save_checkpoint(root / ckpt_rel, best_params, cfg, history, best_metrics)
                marker = " *best*"

            elapsed = time.perf_counter() - t_start
            print(
                f"Epoch {epoch:3d}/{args.epochs} ({elapsed:5.1f}s) | "
                f"loss={mean_loss:.5f} | "
                f"Val: relL2={100*val_m['rel_l2']:5.2f}%, peakMAE={val_m['peak_mae_c']:.2f}°C, MAE={val_m['mae_c']:.2f}°C | "
                f"OOD: relL2={100*ood_m['rel_l2']:5.2f}%, peakMAE={ood_m['peak_mae_c']:.2f}°C{marker}"
            )

            if stopper.update(val_m["rel_l2"]):
                print(
                    f"Early stopping at epoch {epoch}: val relL2 did not improve by "
                    f">= {100*args.min_delta:.2f}% for {args.patience} consecutive evals."
                )
                break

    curve_path = root / "figures" / args.run_name / "training_curve.png"
    plot_training_curve(history, curve_path)
    print(
        f"\nDone! Best Val relL2={100*best_metrics['val']['rel_l2']:.2f}% "
        f"(Peak MAE={best_metrics['val']['peak_mae_c']:.2f}°C) | "
        f"OOD relL2={100*best_metrics['test_ood']['rel_l2']:.2f}% "
        f"(Peak MAE={best_metrics['test_ood']['peak_mae_c']:.2f}°C)"
    )
    print(f"Checkpoint saved to {root / ckpt_rel}")
    print(f"Training curve saved to {curve_path}")


if __name__ == "__main__":
    main()
