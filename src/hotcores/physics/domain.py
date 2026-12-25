"""Geometric primitives and rasterization for the 2.5D HotCores domain.

Coordinate convention:
- Spatial domain is the dimensionless unit square [0, 1] x [0, 1].
- 2D NumPy grids use array shape (ny, nx) indexed as field[iy, ix], where:
    - axis 0 (iy) corresponds to y in [0, 1] (bottom -> top)
    - axis 1 (ix) corresponds to x in [0, 1] (left -> right)
- This matches matplotlib.pyplot.imshow(..., origin="lower", extent=[0, 1, 0, 1]).

Boundary conditions (fixed real-world chassis):
- Left (x = 0) & Right (x = 1): isothermal cold rails (Dirichlet, T = T_ambient).
- Bottom (y = 0) & Top (y = 1): insulated housing walls (Neumann, dT/dy = 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HotCore:
    """A circular heat-generating core embedded in the 2D conducting plate."""

    x: float  # center x in (0, 1)
    y: float  # center y in (0, 1)
    radius: float  # radius r > 0
    power: float  # dimensionless heat generation rate density q_tilde > 0
    k: float  # dimensionless thermal conductivity k_tilde > 0


@dataclass(frozen=True)
class InsulatingCap:
    """A rectangular insulating cap on top (+z) of the plate blocking fin cooling."""

    x: float  # center x in (0, 1)
    y: float  # center y in (0, 1)
    width: float  # full width along x
    height: float  # full height along y


@dataclass(frozen=True)
class ThermalScene:
    """Complete geometric and material specification of a 2.5D HotCores scene."""

    cores: tuple[HotCore, ...]
    cap: InsulatingCap | None = None
    k_matrix: float = 1.0  # background matrix/fluid effective conductivity
    m2_fin: float = 6.0  # dimensionless top-surface fin parameter (m*L)^2


def make_cell_centered_grid(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return 1D cell-center coordinates (x, y) and cell width dx for an n x n grid."""
    dx = 1.0 / n
    centers = (np.arange(n, dtype=np.float64) + 0.5) * dx
    return centers, centers.copy(), dx


def rasterize_scene(
    scene: ThermalScene, n: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample continuous HotCores geometry onto cell-centered n x n FVM fields.

    Returns:
        k_field:  (n, n) dimensionless conductivity field k_tilde(y, x).
        m2_field: (n, n) dimensionless out-of-plane fin sink m^2(y, x)
                  (drops to 0.0 underneath the insulating cap).
        q_field:  (n, n) dimensionless internal heat generation q_tilde(y, x).
    """
    x_1d, y_1d, _ = make_cell_centered_grid(n)
    xx, yy = np.meshgrid(x_1d, y_1d, indexing="xy")  # shape (n, n) -> [iy, ix]

    k_field = np.full((n, n), scene.k_matrix, dtype=np.float64)
    m2_field = np.full((n, n), scene.m2_fin, dtype=np.float64)
    q_field = np.zeros((n, n), dtype=np.float64)

    for core in scene.cores:
        dist_sq = (xx - core.x) ** 2 + (yy - core.y) ** 2
        inside = dist_sq <= core.radius**2
        # Guarantee even a very small core occupies at least its nearest cell.
        if not np.any(inside):
            iy = int(np.argmin(np.abs(y_1d - core.y)))
            ix = int(np.argmin(np.abs(x_1d - core.x)))
            inside[iy, ix] = True
        k_field[inside] = core.k
        q_field[inside] += core.power

    if scene.cap is not None:
        in_cap = (np.abs(xx - scene.cap.x) <= 0.5 * scene.cap.width) & (
            np.abs(yy - scene.cap.y) <= 0.5 * scene.cap.height
        )
        m2_field[in_cap] = 0.0

    return k_field, m2_field, q_field
