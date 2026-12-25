"""Procedural dataset generation and geometric tokenization for HotCores.

Every ThermalScene is converted into a permutation-invariant SET of object tokens
(padded to `MAX_TOKENS = 8` with a boolean `mask`) instead of a fixed pixel grid:

Token schema (TOKEN_DIM = 9):
    col 0: x            — object center x in [0, 1]
    col 1: y            — object center y in [0, 1]
    col 2: half_w       — half-width along x (radius for HotCore; width/2 for Cap)
    col 3: half_h       — half-height along y (radius for HotCore; height/2 for Cap)
    col 4: power_norm   — core.power / POWER_SCALE (0.0 for Cap)
    col 5: k_norm       — core.k / K_SCALE (0.0 for Cap)
    col 6: cap_strength — 1.0 for InsulatingCap (blocks m2_fin), 0.0 for Core
    col 7: is_core      — 1.0 if HotCore else 0.0
    col 8: is_cap       — 1.0 if InsulatingCap else 0.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hotcores.physics.domain import HotCore, InsulatingCap, ThermalScene
from hotcores.physics.solver import solve_scene

# Fixed chassis & normalization constants (shared across train / val / OOD splits)
GRID_SIZE = 64
T_AMBIENT = 25.0
K_MATRIX = 1.0
M2_FIN = 12.0

MAX_TOKENS = 8  # Up to 7 HotCores (OOD test) + 1 InsulatingCap
TOKEN_DIM = 9

POWER_MIN = 1200.0
POWER_MAX = 3600.0
POWER_SCALE = 3600.0

K_CORE_MIN = 0.5
K_CORE_MAX = 4.0
K_SCALE = 4.0


def sample_random_scene(
    rng: np.random.Generator,
    min_cores: int = 2,
    max_cores: int = 5,
    cap_prob: float = 0.85,
) -> ThermalScene:
    """Sample a physically valid multi-core + insulating-cap ThermalScene.

    Uses rejection sampling so hot cores stay inside the plate margins and avoid
    heavy overlap with one another.
    """
    n_cores = int(rng.integers(min_cores, max_cores + 1))
    cores: list[HotCore] = []

    for _ in range(n_cores):
        placed = False
        for _attempt in range(100):
            radius = float(rng.uniform(0.055, 0.095))
            margin = radius + 0.04
            x = float(rng.uniform(margin, 1.0 - margin))
            y = float(rng.uniform(margin, 1.0 - margin))

            # Keep centers separated by at least sum of radii + small gap
            overlaps = any(
                (x - c.x) ** 2 + (y - c.y) ** 2 < (radius + c.radius + 0.02) ** 2
                for c in cores
            )
            if not overlaps:
                power = float(rng.uniform(POWER_MIN, POWER_MAX))
                k_core = float(rng.uniform(K_CORE_MIN, K_CORE_MAX))
                cores.append(HotCore(x=x, y=y, radius=radius, power=power, k=k_core))
                placed = True
                break

        if not placed:
            # Fallback for dense OOD 7-core scenes: allow tighter packing
            radius = float(rng.uniform(0.055, 0.075))
            margin = radius + 0.03
            x = float(rng.uniform(margin, 1.0 - margin))
            y = float(rng.uniform(margin, 1.0 - margin))
            power = float(rng.uniform(POWER_MIN, POWER_MAX))
            k_core = float(rng.uniform(K_CORE_MIN, K_CORE_MAX))
            cores.append(HotCore(x=x, y=y, radius=radius, power=power, k=k_core))

    cap: InsulatingCap | None = None
    if rng.random() < cap_prob:
        width = float(rng.uniform(0.24, 0.44))
        height = float(rng.uniform(0.24, 0.44))
        cx = float(rng.uniform(0.5 * width + 0.04, 1.0 - 0.5 * width - 0.04))
        cy = float(rng.uniform(0.5 * height + 0.04, 1.0 - 0.5 * height - 0.04))
        cap = InsulatingCap(x=cx, y=cy, width=width, height=height)

    return ThermalScene(
        cores=tuple(cores),
        cap=cap,
        k_matrix=K_MATRIX,
        m2_fin=M2_FIN,
    )


def scene_to_tokens(
    scene: ThermalScene,
    max_tokens: int = MAX_TOKENS,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a ThermalScene as a fixed-shape padded token array + boolean mask.

    Returns:
        tokens: (max_tokens, TOKEN_DIM) float32 array (padded rows are 0.0)
        mask:   (max_tokens,) bool array (True = real physical object, False = padding)
    """
    n_needed = len(scene.cores) + (1 if scene.cap is not None else 0)
    if n_needed > max_tokens:
        raise ValueError(
            f"Scene has {n_needed} objects, exceeding max_tokens={max_tokens}"
        )

    tokens = np.zeros((max_tokens, TOKEN_DIM), dtype=np.float32)
    mask = np.zeros((max_tokens,), dtype=np.bool_)

    idx = 0
    for core in scene.cores:
        tokens[idx] = np.array(
            [
                core.x,
                core.y,
                core.radius,
                core.radius,
                core.power / POWER_SCALE,
                core.k / K_SCALE,
                0.0,  # cap_strength
                1.0,  # is_core
                0.0,  # is_cap
            ],
            dtype=np.float32,
        )
        mask[idx] = True
        idx += 1

    if scene.cap is not None:
        tokens[idx] = np.array(
            [
                scene.cap.x,
                scene.cap.y,
                0.5 * scene.cap.width,
                0.5 * scene.cap.height,
                0.0,  # power_norm
                0.0,  # k_norm
                1.0,  # cap_strength
                0.0,  # is_core
                1.0,  # is_cap
            ],
            dtype=np.float32,
        )
        mask[idx] = True

    return tokens, mask


def generate_split(
    num_scenes: int,
    seed: int,
    min_cores: int = 2,
    max_cores: int = 5,
    grid_size: int = GRID_SIZE,
    cap_prob: float = 0.85,
) -> dict[str, np.ndarray]:
    """Generate `num_scenes` randomized scenes and solve each via our FVM solver."""
    rng = np.random.default_rng(seed)

    all_tokens = np.zeros((num_scenes, MAX_TOKENS, TOKEN_DIM), dtype=np.float32)
    all_masks = np.zeros((num_scenes, MAX_TOKENS), dtype=np.bool_)
    all_temps = np.zeros((num_scenes, grid_size, grid_size), dtype=np.float32)
    all_n_cores = np.zeros((num_scenes,), dtype=np.int32)
    all_has_cap = np.zeros((num_scenes,), dtype=np.bool_)

    for i in range(num_scenes):
        scene = sample_random_scene(
            rng, min_cores=min_cores, max_cores=max_cores, cap_prob=cap_prob
        )
        tokens, mask = scene_to_tokens(scene)
        temp = solve_scene(scene, n=grid_size, t_ambient=T_AMBIENT)

        all_tokens[i] = tokens
        all_masks[i] = mask
        all_temps[i] = temp.astype(np.float32)
        all_n_cores[i] = len(scene.cores)
        all_has_cap[i] = scene.cap is not None

    return {
        "tokens": all_tokens,
        "mask": all_masks,
        "temp": all_temps,
        "t_ambient": np.float32(T_AMBIENT),
        "n_cores": all_n_cores,
        "has_cap": all_has_cap,
    }


def save_split(path: str | Path, split: dict[str, np.ndarray]) -> None:
    """Save a generated split dictionary as a compressed `.npz` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **split)


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    """Load a saved `.npz` split back into plain NumPy arrays."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
