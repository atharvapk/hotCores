"""Zero-retraining structured attention-head ablation and pruning diagnostic.

Method:
In Multi-Head Attention, the concatenated head outputs `merged` (N_q, 64) map
head h to columns [h*d_k : (h+1)*d_k], followed by `merged @ o_proj["W"] + b`.
Setting rows [h*d_k : (h+1)*d_k, :] of `o_proj["W"]` to zero cleanly removes
head h from that layer without modifying model code or retraining.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from hotcores.model.attention import PyTree
from hotcores.physics.dataset import load_split
from hotcores.train.trainer import evaluate_split, load_checkpoint


def zero_heads(
    params: PyTree,
    heads_to_zero: list[tuple[str, int, int]],
    d_k: int,
) -> PyTree:
    """Return a copy of `params` with specified (block_group, layer_idx, head_idx) zeroed."""
    p = jax.tree_util.tree_map(lambda x: x, copy.deepcopy(params))
    for group, layer_idx, head_idx in heads_to_zero:
        w = p[group][layer_idx]["mha"]["o_proj"]["W"]
        start = head_idx * d_k
        end = (head_idx + 1) * d_k
        p[group][layer_idx]["mha"]["o_proj"]["W"] = w.at[start:end, :].set(0.0)
    return p


def plot_head_importance(
    labels: list[str],
    deltas_pct: list[float],
    cum_k: list[int],
    cum_val_l2: list[float],
    cum_ood_l2: list[float],
    base_val_l2: float,
    out_path: Path,
) -> None:
    """Plot single-head importance bars and cumulative greedy-pruning curve."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    colors = [
        "#7c3aed" if lbl.startswith("Self") else "#ea580c" for lbl in labels
    ]
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, deltas_pct, color=colors, alpha=0.88)
    ax1.axvline(0.0, color="#374151", lw=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Val Rel L2 Change When Head Removed (percentage points)")
    ax1.set_title("Single-Head Ablation Importance (Purple = Self, Orange = Cross)")
    ax1.grid(True, axis="x", alpha=0.3)

    ax2.plot(
        cum_k,
        [100.0 * v for v in cum_val_l2],
        color="#059669",
        marker="o",
        lw=2.2,
        label="Val (2–5 cores)",
    )
    ax2.plot(
        cum_k,
        [100.0 * v for v in cum_ood_l2],
        color="#ea580c",
        marker="s",
        lw=2.2,
        label="Test OOD (6–7 cores)",
    )
    ax2.axhline(
        100.0 * base_val_l2,
        color="#6b7280",
        ls="--",
        lw=1.2,
        label=f"Unpruned Val ({100.0 * base_val_l2:.2f}%)",
    )
    ax2.set_xlabel("Number of Least-Important Heads Pruned (out of 16)")
    ax2.set_ylabel("Relative L2 Field Error (%)")
    ax2.set_title("Zero-Retraining Cumulative Head Pruning")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(
        "HotCores Structured Head Pruning Diagnostic (No Retraining)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured head-pruning diagnostic")
    parser.add_argument("--ckpt", type=str, default="checkpoints/radial_2d_full_model.pkl")
    parser.add_argument("--run-name", type=str, default="radial_2d_full")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ckpt = load_checkpoint(root / args.ckpt)
    params = ckpt["params"]
    cfg = ckpt["cfg"]
    d_k = cfg.d_model // cfg.n_heads

    val_split = load_split(root / "data" / "val.npz")
    ood_split = load_split(root / "data" / "test_ood.npz")

    base_val = evaluate_split(params, val_split, cfg=cfg)
    base_ood = evaluate_split(params, ood_split, cfg=cfg)
    print(
        f"Unpruned baseline | Val relL2={100*base_val['rel_l2']:.2f}%, "
        f"Peak={base_val['peak_mae_c']:.2f}°C | "
        f"OOD relL2={100*base_ood['rel_l2']:.2f}%, Peak={base_ood['peak_mae_c']:.2f}°C\n"
    )

    # 1. Leave-one-head-out ablation across all Self and Cross layers
    all_heads: list[tuple[str, int, int, str]] = []
    for layer_idx in range(cfg.n_self_layers):
        for h in range(cfg.n_heads):
            all_heads.append(("self_blocks", layer_idx, h, f"Self-L{layer_idx} H{h}"))
    for layer_idx in range(cfg.n_cross_layers):
        for h in range(cfg.n_heads):
            all_heads.append(("cross_blocks", layer_idx, h, f"Cross-L{layer_idx} H{h}"))

    results: list[tuple[float, str, str, int, int, float]] = []
    print(f"{'Head':12s} | {'Val relL2':>9s} | {'Delta':>8s} | {'Val Peak':>8s}")
    print("-" * 47)
    for group, layer_idx, h, label in all_heads:
        p_mod = zero_heads(params, [(group, layer_idx, h)], d_k=d_k)
        m = evaluate_split(p_mod, val_split, cfg=cfg)
        delta_pct = 100.0 * (m["rel_l2"] - base_val["rel_l2"])
        results.append((delta_pct, label, group, layer_idx, h, m["peak_mae_c"]))
        print(
            f"{label:12s} | {100*m['rel_l2']:8.2f}% | {delta_pct:+7.2f}% | {m['peak_mae_c']:7.2f}°C"
        )

    # 2. Sort from least important to most important and test cumulative pruning
    ranked = sorted(results, key=lambda x: x[0])
    print("\nCumulative pruning (removing least-important heads first):")
    print(f"{'Pruned':>6s} | {'Val relL2':>9s} | {'OOD relL2':>9s} | {'Removed Head'}")
    print("-" * 55)

    cum_k = [0]
    cum_val = [base_val["rel_l2"]]
    cum_ood = [base_ood["rel_l2"]]
    print(f"{0:6d} | {100*base_val['rel_l2']:8.2f}% | {100*base_ood['rel_l2']:8.2f}% | (none)")

    to_remove: list[tuple[str, int, int]] = []
    for k, (_delta, label, group, layer_idx, h, _pk) in enumerate(ranked, start=1):
        to_remove.append((group, layer_idx, h))
        if k in (1, 2, 3, 4, 6, 8, 10, 12):
            p_mod = zero_heads(params, to_remove, d_k=d_k)
            vm = evaluate_split(p_mod, val_split, cfg=cfg)
            om = evaluate_split(p_mod, ood_split, cfg=cfg)
            cum_k.append(k)
            cum_val.append(vm["rel_l2"])
            cum_ood.append(om["rel_l2"])
            print(f"{k:6d} | {100*vm['rel_l2']:8.2f}% | {100*om['rel_l2']:8.2f}% | + {label}")

    out_path = root / "figures" / args.run_name / "head_pruning.png"
    plot_head_importance(
        labels=[r[1] for r in results],
        deltas_pct=[r[0] for r in results],
        cum_k=cum_k,
        cum_val_l2=cum_val,
        cum_ood_l2=cum_ood,
        base_val_l2=base_val["rel_l2"],
        out_path=out_path,
    )
    print(f"\nSaved head-pruning plot to {out_path}")


if __name__ == "__main__":
    main()
