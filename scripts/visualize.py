"""Generate prediction comparisons, attention interpretability maps, and super-res plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from hotcores.physics.dataset import load_split
from hotcores.train.trainer import load_checkpoint
from hotcores.viz.plots import (
    plot_attention_interpretability,
    plot_prediction_comparison,
    plot_super_resolution,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize HotCores model predictions & attention")
    parser.add_argument("--ckpt", type=str, default="checkpoints/rel_geom_model.pkl")
    parser.add_argument("--run-name", type=str, default="rel_geom")
    parser.add_argument("--title", type=str, default="HotCores")
    parser.add_argument("--val-idx", type=int, default=0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ckpt = load_checkpoint(root / args.ckpt)
    params = ckpt["params"]
    cfg = ckpt["cfg"]

    val_split = load_split(root / "data" / "val.npz")
    ood_split = load_split(root / "data" / "test_ood.npz")
    fig_dir = root / "figures" / args.run_name

    pred_path = fig_dir / "predictions.png"
    cross_path = fig_dir / "cross_attention.png"
    self_path = fig_dir / "self_attention.png"
    sr_path = fig_dir / "super_resolution.png"

    plot_prediction_comparison(
        params, cfg, val_split, ood_split, pred_path, title_prefix=args.title
    )
    plot_attention_interpretability(
        params, cfg, val_split, args.val_idx, cross_path, self_path
    )
    plot_super_resolution(params, cfg, val_split, args.val_idx, sr_path, hi_res=128)

    print(f"Saved figures in {fig_dir}:")
    for p in (pred_path, cross_path, self_path, sr_path):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
