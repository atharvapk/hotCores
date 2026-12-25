"""2.5D cell-centered Finite-Volume Method (FVM) steady-state heat transfer solver.

Governing PDE on [0, 1]^2 in terms of temperature T(x, y):
    -div(k(x, y) * grad(T)) + m^2(x, y) * (T - T_ambient) = q(x, y)

Boundary conditions (fixed real-world chassis):
    - Left (x = 0):  Dirichlet cold rail, T = t_left  (default = t_ambient)
    - Right (x = 1): Dirichlet cold rail, T = t_right (default = t_ambient)
    - Bottom (y = 0) & Top (y = 1): Neumann insulated housing walls (dT/dy = 0)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from hotcores.physics.domain import ThermalScene, rasterize_scene


def harmonic_mean(k_a: np.ndarray, k_b: np.ndarray) -> np.ndarray:
    """Compute effective face conductivity between two adjacent half-cells in series.

    From two half-cell thermal resistors in series (each of length dx/2):
        R_tot = (dx/2)/(k_a * A) + (dx/2)/(k_b * A)  =>  k_eff = 2 * k_a * k_b / (k_a + k_b)

    Must safely return 0.0 wherever k_a + k_b == 0.0 (avoiding 0/0 NaNs).
    """
    k_a = np.asarray(k_a, dtype=np.float64)
    k_b = np.asarray(k_b, dtype=np.float64)

    denom = k_a + k_b
    safe_denom = np.where(denom > 0, denom, 1.0)
    return np.where(denom > 0, 2.0 * k_a * k_b / safe_denom, 0.0)


def assemble_fvm_system(
    k_field: np.ndarray,
    m2_field: np.ndarray,
    q_field: np.ndarray,
    t_ambient: float = 25.0,
    t_left: float | None = None,
    t_right: float | None = None,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Assemble sparse linear system A @ T_flat = b for cell-centered 2.5D FVM.

    Args:
        k_field:   (n, n) thermal conductivity k[iy, ix]
        m2_field:  (n, n) out-of-plane fin sink m^2[iy, ix]
        q_field:   (n, n) internal heat generation q[iy, ix]
        t_ambient: ambient fluid temperature T_inf (default 25.0 C)
        t_left:    left cold-rail temperature (defaults to t_ambient)
        t_right:   right cold-rail temperature (defaults to t_ambient)

    Returns:
        A: (n^2, n^2) symmetric positive-definite sparse CSC matrix
        b: (n^2,) right-hand-side vector
    """
    n, nx = k_field.shape
    if n != nx:
        raise ValueError(f"Expected square grid, got shape {k_field.shape}")
    dx = 1.0 / n
    t_l = t_ambient if t_left is None else float(t_left)
    t_r = t_ambient if t_right is None else float(t_right)

    # Interior face conductances (harmonic mean) and cold-rail boundary conductances
    g_x = harmonic_mean(k_field[:, :-1], k_field[:, 1:])
    g_y = harmonic_mean(k_field[:-1, :], k_field[1:, :])
    g_left = 2.0 * k_field[:, 0]
    g_right = 2.0 * k_field[:, -1]

    # Diagonal: sum of all active conductances leaving each cell (faces + top fins)
    diag = m2_field * (dx**2)
    diag[:, 1:] += g_x
    diag[:, :-1] += g_x
    diag[1:, :] += g_y
    diag[:-1, :] += g_y
    diag[:, 0] += g_left
    diag[:, -1] += g_right

    # Right-hand side b: internal heat generation + known ambient/rail boundary terms
    rhs = (q_field + m2_field * t_ambient) * (dx**2)
    rhs[:, 0] += g_left * t_l
    rhs[:, -1] += g_right * t_r

    # Sparse matrix assembly (COO triplets -> CSC)
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)

    # Diagonal entries
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]

    # Horizontal (West <-> East) off-diagonal couplings: -g_x
    left_cells = idx[:, :-1].ravel()
    right_cells = idx[:, 1:].ravel()
    gx_flat = -g_x.ravel()
    rows.extend([left_cells, right_cells])
    cols.extend([right_cells, left_cells])
    vals.extend([gx_flat, gx_flat])

    # Vertical (South <-> North) off-diagonal couplings: -g_y
    south_cells = idx[:-1, :].ravel()
    north_cells = idx[1:, :].ravel()
    gy_flat = -g_y.ravel()
    rows.extend([south_cells, north_cells])
    cols.extend([north_cells, south_cells])
    vals.extend([gy_flat, gy_flat])

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    ).tocsc()
    return A, rhs.ravel()


def solve_fields(
    k_field: np.ndarray,
    m2_field: np.ndarray,
    q_field: np.ndarray,
    t_ambient: float = 25.0,
    t_left: float | None = None,
    t_right: float | None = None,
) -> np.ndarray:
    """Solve the 2.5D steady-state heat conduction PDE directly for T(y, x)."""
    n = k_field.shape[0]
    A, b = assemble_fvm_system(
        k_field,
        m2_field,
        q_field,
        t_ambient=t_ambient,
        t_left=t_left,
        t_right=t_right,
    )
    t_flat = spla.spsolve(A, b)
    return t_flat.reshape(n, n)


def solve_scene(
    scene: ThermalScene,
    n: int = 64,
    t_ambient: float = 25.0,
) -> np.ndarray:
    """Rasterize a ThermalScene onto an n x n grid and solve for T(y, x)."""
    k_field, m2_field, q_field = rasterize_scene(scene, n=n)
    return solve_fields(k_field, m2_field, q_field, t_ambient=t_ambient)


@dataclass(frozen=True)
class EnergyBalanceReport:
    """Global discrete conservation-of-energy audit (per unit plate thickness)."""

    heat_in_cores: float
    heat_out_fins: float
    heat_out_left_rail: float
    heat_out_right_rail: float

    @property
    def heat_out_total(self) -> float:
        return self.heat_out_fins + self.heat_out_left_rail + self.heat_out_right_rail

    @property
    def relative_error(self) -> float:
        scale = max(abs(self.heat_in_cores), abs(self.heat_out_total), 1e-12)
        return abs(self.heat_in_cores - self.heat_out_total) / scale


def check_energy_balance(
    k_field: np.ndarray,
    m2_field: np.ndarray,
    q_field: np.ndarray,
    temp: np.ndarray,
    t_ambient: float = 25.0,
    t_left: float | None = None,
    t_right: float | None = None,
) -> EnergyBalanceReport:
    """Audit global energy conservation: Q_gen == Q_fins + Q_left_rail + Q_right_rail."""
    n = k_field.shape[0]
    dx = 1.0 / n
    t_l = t_ambient if t_left is None else float(t_left)
    t_r = t_ambient if t_right is None else float(t_right)

    q_in = float(np.sum(q_field) * dx**2)
    q_fins = float(np.sum(m2_field * (temp - t_ambient)) * dx**2)
    q_left = float(np.sum(2.0 * k_field[:, 0] * (temp[:, 0] - t_l)))
    q_right = float(np.sum(2.0 * k_field[:, -1] * (temp[:, -1] - t_r)))

    return EnergyBalanceReport(
        heat_in_cores=q_in,
        heat_out_fins=q_fins,
        heat_out_left_rail=q_left,
        heat_out_right_rail=q_right,
    )
