"""Generate train, validation, and OOD datasets plus a 6-panel sanity gallery."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from hotcores.physics.dataset import (
    GRID_SIZE,
    POWER_SCALE,
    T_AMBIENT,
    generate_split,
    save_split,
)


def plot_dataset_gallery(
    train_split: dict[str, np.ndarray],
    ood_split: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot 4 in-distribution (2–5 cores) and 2 OOD (6–7 cores) ground-truth fields."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), constrained_layout=True)
    panels = [
        (train_split, 0, "Train (In-Dist)"),
        (train_split, 1, "Train (In-Dist)"),
        (train_split, 2, "Train (In-Dist)"),
        (train_split, 3, "Train (In-Dist)"),
        (ood_split, 0, "Test OOD (6–7 Cores)"),
        (ood_split, 1, "Test OOD (6–7 Cores)"),
    ]

    for ax, (split, idx, tag) in zip(axes.ravel(), panels):
        temp = split["temp"][idx]
        tokens = split["tokens"][idx]
        mask = split["mask"][idx]
        n_cores = int(split["n_cores"][idx])
        has_cap = bool(split["has_cap"][idx])

        im = ax.imshow(
            temp,
            origin="lower",
            extent=[0.0, 1.0, 0.0, 1.0],
            cmap="inferno",
            vmin=T_AMBIENT,
        )
        # Overlay contour lines so zero-slope top/bottom insulated walls are visible!
        ax.contour(
            np.linspace(0.5 / GRID_SIZE, 1.0 - 0.5 / GRID_SIZE, GRID_SIZE),
            np.linspace(0.5 / GRID_SIZE, 1.0 - 0.5 / GRID_SIZE, GRID_SIZE),
            temp,
            levels=8,
            colors="white",
            alpha=0.35,
            linewidths=0.7,
        )

        # Draw token geometry overlays (HotCores = cyan circles, Cap = dashed yellow box)
        for tok, valid in zip(tokens, mask):
            if not valid:
                continue
            x, y, hw, hh, p_norm, _, _, is_core, is_cap = tok
            if is_core > 0.5:
                circ = patches.Circle(
                    (x, y),
                    radius=hw,
                    fill=False,
                    edgecolor="cyan",
                    linewidth=1.6,
                )
                ax.add_patch(circ)
                ax.text(
                    x,
                    y,
                    f"q={p_norm * POWER_SCALE:.0f}",
                    color="white",
                    fontsize=6.5,
                    ha="center",
                    va="center",
                    fontweight="bold",
                )
            elif is_cap > 0.5:
                rect = patches.Rectangle(
                    (x - hw, y - hh),
                    2.0 * hw,
                    2.0 * hh,
                    fill=False,
                    edgecolor="#ffe066",
                    linestyle="--",
                    linewidth=2.0,
                )
                ax.add_patch(rect)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("T (°C)", fontsize=8)
        cap_label = "Cap" if has_cap else "No Cap"
        ax.set_title(
            f"{tag} | {n_cores} cores, {cap_label} | Max {temp.max():.1f}°C",
            fontsize=9.5,
        )
        ax.set_xlabel("x (Cold Rails at x=0, 1)")
        ax.set_ylabel("y (Insulated at y=0, 1)")

    fig.suptitle(
        "HotCores 2.5D FVM Ground-Truth Gallery (Cyan = Hot Cores, Dashed Yellow = Insulating Cap)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    fig_path = root / "figures" / "dataset" / "dataset_gallery.png"

    specs = [
        ("train", 3000, 42, 2, 5),
        ("val", 200, 1042, 2, 5),
        ("test_ood", 200, 2042, 6, 7),
    ]

    splits: dict[str, dict[str, np.ndarray]] = {}
    for name, count, seed, min_c, max_c in specs:
        t0 = time.perf_counter()
        split = generate_split(
            num_scenes=count,
            seed=seed,
            min_cores=min_c,
            max_cores=max_c,
        )
        elapsed = time.perf_counter() - t0
        save_split(data_dir / f"{name}.npz", split)
        splits[name] = split

        temps = split["temp"]
        print(
            f"[{name:8s}] {count:4d} scenes ({min_c}-{max_c} cores) in {elapsed:5.2f}s | "
            f"T min={temps.min():.1f}°C, median_max={np.median(temps.max(axis=(1,2))):.1f}°C, "
            f"overall_max={temps.max():.1f}°C"
        )

    plot_dataset_gallery(splits["train"], splits["test_ood"], fig_path)
    print(f"Saved sanity gallery to {fig_path}")


if __name__ == "__main__":
    main()
