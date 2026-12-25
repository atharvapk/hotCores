"""Physics verification suite for the 2.5D Finite-Volume heat transfer solver."""

from __future__ import annotations

import numpy as np

from hotcores.physics.domain import (
    HotCore,
    InsulatingCap,
    ThermalScene,
    make_cell_centered_grid,
    rasterize_scene,
)
from hotcores.physics.solver import (
    check_energy_balance,
    harmonic_mean,
    solve_fields,
    solve_scene,
)


def test_harmonic_mean_properties() -> None:
    """Harmonic mean matches equal values, shuts off at k=0, and avoids 0/0 NaNs."""
    k_a = np.array([4.0, 10.0, 5.0, 0.0])
    k_b = np.array([4.0, 0.0, 1.0, 0.0])
    expected = np.array([4.0, 0.0, 2.0 * 5.0 * 1.0 / 6.0, 0.0])

    got = harmonic_mean(k_a, k_b)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    # Symmetry check
    np.testing.assert_allclose(harmonic_mean(k_a, k_b), harmonic_mean(k_b, k_a))


def test_1d_analytical_fin_with_uniform_generation() -> None:
    """Uniform heating between L/R cold rails (T = T_amb) with insulated T/B walls.

    Analytical ODE: -T'' + m^2 * (T - T_amb) = q,  T(0) = T(1) = T_amb
    Exact solution: T(x) = T_amb + (q / m^2) * (1 - cosh(m * (x - 0.5)) / cosh(m / 2))
    """
    n = 64
    m = 3.0
    q_val = 5.0
    t_amb = 25.0

    k_field = np.ones((n, n))
    m2_field = np.full((n, n), m**2)
    q_field = np.full((n, n), q_val)

    temp = solve_fields(k_field, m2_field, q_field, t_ambient=t_amb)

    x_1d, _, _ = make_cell_centered_grid(n)
    exact_1d = t_amb + (q_val / m**2) * (
        1.0 - np.cosh(m * (x_1d - 0.5)) / np.cosh(0.5 * m)
    )
    exact_2d = np.broadcast_to(exact_1d[None, :], (n, n))

    # Top/bottom walls are insulated, so solution must be constant along y!
    y_spread = np.max(np.abs(temp - temp[0:1, :]))
    assert y_spread < 1e-12, f"Expected zero y-variation, got {y_spread}"

    # FVM is 2nd-order accurate in dx, so at n=64 max error should be well below 5e-4.
    max_err = np.max(np.abs(temp - exact_2d))
    assert max_err < 5e-4, f"Max error vs analytical 1D fin solution too large: {max_err}"


def test_energy_conservation_multi_core_with_cap() -> None:
    """Heat generated in heterogeneous cores must equal heat removed by fins + cold rails."""
    t_amb = 25.0
    scene = ThermalScene(
        cores=(
            HotCore(x=0.30, y=0.35, radius=0.09, power=120.0, k=4.5),
            HotCore(x=0.68, y=0.65, radius=0.08, power=80.0, k=0.4),
            HotCore(x=0.52, y=0.25, radius=0.07, power=150.0, k=2.5),
        ),
        cap=InsulatingCap(x=0.32, y=0.40, width=0.28, height=0.30),
        k_matrix=1.0,
        m2_fin=8.0,
    )
    k_field, m2_field, q_field = rasterize_scene(scene, n=64)
    temp = solve_fields(k_field, m2_field, q_field, t_ambient=t_amb)

    report = check_energy_balance(k_field, m2_field, q_field, temp, t_ambient=t_amb)
    assert report.heat_in_cores > 0.0
    assert report.heat_out_fins > 0.0
    assert report.heat_out_left_rail > 0.0
    assert report.heat_out_right_rail > 0.0
    assert report.relative_error < 1e-10, f"Energy balance failed: {report}"


def test_insulating_cap_strictly_raises_hotspot_temperature() -> None:
    """Covering a hot core with an insulating cap blocks fin cooling and raises peak T."""
    t_amb = 25.0
    core = HotCore(x=0.5, y=0.5, radius=0.10, power=100.0, k=2.0)
    scene_open = ThermalScene(cores=(core,), cap=None, k_matrix=1.0, m2_fin=10.0)
    scene_capped = ThermalScene(
        cores=(core,),
        cap=InsulatingCap(x=0.5, y=0.5, width=0.30, height=0.30),
        k_matrix=1.0,
        m2_fin=10.0,
    )

    t_open = solve_scene(scene_open, n=48, t_ambient=t_amb)
    t_capped = solve_scene(scene_capped, n=48, t_ambient=t_amb)

    # Temperature rise above ambient should increase noticeably under the cap
    assert (np.max(t_capped) - t_amb) > (np.max(t_open) - t_amb) * 1.05
    # Maximum principle: with positive heat generation, T >= T_ambient everywhere
    assert np.min(t_open) >= t_amb - 1e-12
    assert np.min(t_capped) >= t_amb - 1e-12


def test_spatial_symmetry() -> None:
    """A symmetric scene produces a field symmetric across both x=0.5 and y=0.5."""
    scene = ThermalScene(
        cores=(
            HotCore(x=0.3, y=0.5, radius=0.08, power=100.0, k=3.0),
            HotCore(x=0.7, y=0.5, radius=0.08, power=100.0, k=3.0),
        ),
        cap=InsulatingCap(x=0.5, y=0.5, width=0.25, height=0.25),
        k_matrix=1.0,
        m2_fin=6.0,
    )
    temp = solve_scene(scene, n=48, t_ambient=25.0)

    # Mirror left-right and top-bottom
    np.testing.assert_allclose(temp, temp[:, ::-1], atol=1e-11)
    np.testing.assert_allclose(temp, temp[::-1, :], atol=1e-11)
