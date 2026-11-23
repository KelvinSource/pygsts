"""Fluid properties and convection: Gnielinski (2013) for tubes, Hellström (1991) for annuli and walls."""

from math import log, log10, pi

import numpy as np
import pytest
from _geometry import coaxial, u_tube
from scp.propylene_glycol import PropyleneGlycol
from scp.water import Water

from pygsts.fluid import (
    RE_LAMINAR,
    RE_TURBULENT,
    annulus_film_resistances,
    film_resistance,
    fluid_state,
    friction_factor,
    nusselt_annulus,
    nusselt_laminar,
    nusselt_tube,
    nusselt_turbulent,
    reynolds_number,
    tube_film_resistance,
    tube_length,
    wall_resistance,
)

WATER = fluid_state(Water(), 20.0)
POS2 = [(-0.03, 0.0), (0.03, 0.0)]
POS4 = [(-0.03, 0.0), (0.0, 0.03), (0.03, 0.0), (0.0, -0.03)]
SINGLE = u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS2, "single")
PARALLEL = u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS4, "double_parallel")
SERIES = u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS4, "double_series")
COAX = coaxial(0.0221, 0.025, 0.0487, 0.055, 0.4, 0.4, 1.5e6, 1.5e6)


def test_properties_come_from_secondary_coolant_props():
    fluid = PropyleneGlycol(0.25)
    state = fluid_state(fluid, 12.0)
    assert (state.rho, state.mu, state.cp, state.k) == (fluid.rho(12.0), fluid.mu(12.0), fluid.cp(12.0), fluid.k(12.0))
    assert state.Pr == pytest.approx(fluid.prandtl(12.0))
    assert fluid_state(state, 30.0) == fluid_state(fluid, 30.0)  # re-evaluated at another temperature


def test_rejects_other_fluids():
    with pytest.raises(TypeError, match="SecondaryCoolantProps"):
        fluid_state("Water", 20.0)


def test_tube_reynolds_number():
    """Eq. 7.25 for one leg; a parallel double U-tube splits the flow, a series one does not."""
    Re = reynolds_number(SINGLE, 0.5, Water(), 20.0)
    assert Re == pytest.approx(4 * 0.5 / (pi * WATER.mu * 2 * SINGLE.tube.inner_radius_m), rel=1e-12)
    assert reynolds_number(PARALLEL, 0.5, WATER) == pytest.approx(Re / 2, rel=1e-12)
    assert reynolds_number(SERIES, 0.5, WATER) == pytest.approx(Re, rel=1e-12)


def test_annulus_reynolds_number():
    """Eq. 7.69, with the annulus between the center pipe's outer wall and the outer pipe's inner wall."""
    r_i, r_o = COAX.annulus_radii_m
    assert reynolds_number(COAX, 0.5, WATER) == pytest.approx(4 * 0.5 / (pi * WATER.mu * 2 * (r_o + r_i)), rel=1e-12)


def test_rejects_unknown_geometry():
    with pytest.raises(TypeError):
        reynolds_number(object(), 0.5, WATER)


D_OVER_L = 0.0274 / 200.0  # a 27.4 mm U-tube in a 100 m borehole: flow length 2H


def test_laminar_by_hand():
    """Gnielinski (2013), Eqs. 7-10, uniform wall temperature."""
    Re, Pr = 1500.0, 7.0
    gz = Re * Pr * D_OVER_L
    nu_2 = 1.615 * gz ** (1 / 3)
    nu_3 = (2 / (1 + 22 * Pr)) ** (1 / 6) * gz**0.5
    expected = (3.66**3 + 0.7**3 + (nu_2 - 0.7) ** 3 + nu_3**3) ** (1 / 3)
    assert nusselt_laminar(Re, Pr, D_OVER_L) == pytest.approx(expected, rel=1e-14)
    assert nusselt_tube(Re, Pr, D_OVER_L) == nusselt_laminar(Re, Pr, D_OVER_L)
    assert 3.66 < expected < 4.0  # a few percent above the fully developed 3.66 (Eq. 8)


def test_turbulent_by_hand():
    """Gnielinski (2013), Eq. 2 with Konakov's friction factor (Eq. 6) and K = 1."""
    Re, Pr = 1e4, 7.0
    xi = (1.8 * log10(Re) - 1.5) ** -2
    assert friction_factor(Re) == pytest.approx(xi, rel=1e-14)
    expected = (
        (xi / 8) * (Re - 1000) * Pr / (1 + 12.7 * (xi / 8) ** 0.5 * (Pr ** (2 / 3) - 1)) * (1 + D_OVER_L ** (2 / 3))
    )
    assert nusselt_turbulent(Re, Pr, D_OVER_L) == pytest.approx(expected, rel=1e-14)
    assert nusselt_tube(Re, Pr, D_OVER_L) == nusselt_turbulent(Re, Pr, D_OVER_L)
    assert 60 < expected < 80  # close to Dittus-Boelter's 0.023 Re^0.8 Pr^0.4 ~ 79


def test_transition_is_a_linear_interpolation():
    """Eqs. 16-17: between the laminar value at 2300 and the turbulent value at 4000."""
    Pr = 7.0
    lam, turb = nusselt_laminar(RE_LAMINAR, Pr, D_OVER_L), nusselt_turbulent(RE_TURBULENT, Pr, D_OVER_L)
    assert nusselt_tube(RE_LAMINAR, Pr, D_OVER_L) == pytest.approx(lam, rel=1e-14)
    assert nusselt_tube(RE_TURBULENT, Pr, D_OVER_L) == pytest.approx(turb, rel=1e-14)
    assert nusselt_tube(3150.0, Pr, D_OVER_L) == pytest.approx(0.5 * (lam + turb), rel=1e-14)


@pytest.mark.parametrize("Pr", [4.0, 7.0, 30.0])
def test_continuous_in_reynolds_number(Pr):
    """No jump at 2300 or 4000 (the gap Gnielinski 2013 removes), and Nu rises with Re."""
    for Re_edge in (RE_LAMINAR, RE_TURBULENT):
        below, above = (
            nusselt_tube(Re_edge * (1 - 1e-9), Pr, D_OVER_L),
            nusselt_tube(Re_edge * (1 + 1e-9), Pr, D_OVER_L),
        )
        assert above == pytest.approx(below, rel=1e-6)
    Re = np.linspace(500.0, 2e4, 400)
    assert np.all(np.diff([nusselt_tube(r, Pr, D_OVER_L) for r in Re]) > 0)


def test_tube_length_is_the_flow_length():
    assert tube_length(SINGLE, 100.0) == tube_length(PARALLEL, 100.0) == tube_length(SERIES, 100.0) == 200.0
    assert tube_length(COAX, 100.0) == 100.0


def test_annulus_nusselt_numbers():
    """Laminar: Hellström Eqs. 7.81-7.82; turbulent: Eq. 7.87 (zeta = 1) on Gnielinski's tube value."""
    r_star, d_h_over_L = 0.5, 0.05 / 100.0
    assert nusselt_annulus(1000.0, 7.0, r_star, d_h_over_L) == (3.66 + 1.2 * r_star**-0.8, 3.66 + 1.2 * r_star**0.5)
    nu_pipe = nusselt_turbulent(2e4, 7.0, d_h_over_L)
    nu_i, nu_o = nusselt_annulus(2e4, 7.0, r_star, d_h_over_L)
    assert nu_i == pytest.approx(nu_pipe * 0.86 * r_star**-0.16, rel=1e-14)
    assert nu_o == pytest.approx(nu_pipe * (1 - 0.14 * r_star**0.6), rel=1e-14)


def test_film_resistances():
    """Hellström Eq. 7.29 for a tube, Eqs. 7.73 and 7.76 for the annulus surfaces, Eq. 8.2 for a wall."""
    m, r, H = 0.5, SINGLE.tube.inner_radius_m, 100.0
    Re = 2 * m / (pi * r * WATER.mu)
    R_fc = tube_film_resistance(m, r, WATER, 2 * H)
    assert R_fc == pytest.approx(1 / (pi * WATER.k * nusselt_tube(Re, WATER.Pr, 2 * r / (2 * H))), rel=1e-14)
    R_wall = log(SINGLE.tube.outer_radius_m / r) / (2 * pi * SINGLE.tube.thermal_conductivity_w_per_m_k)
    assert wall_resistance(r, SINGLE.tube.outer_radius_m, SINGLE.tube.thermal_conductivity_w_per_m_k) == pytest.approx(
        R_wall
    )
    assert film_resistance(m, SINGLE, WATER, H) == pytest.approx(R_fc + R_wall, rel=1e-14)  # Eq. 8.1

    r_i, r_o = 0.025, 0.05
    R_fai, R_fao = annulus_film_resistances(m, r_i, r_o, WATER, H)
    d_h = 2 * (r_o - r_i)
    nu_i, nu_o = nusselt_annulus(2 * m / (pi * (r_o + r_i) * WATER.mu), WATER.Pr, r_i / r_o, d_h / H)
    # alpha = Nu lambda / d_h: R = 1 / (2 pi r alpha) at each surface
    assert R_fai == pytest.approx(d_h / (2 * pi * r_i * nu_i * WATER.k), rel=1e-12)
    assert R_fao == pytest.approx(d_h / (2 * pi * r_o * nu_o * WATER.k), rel=1e-12)


def test_resistance_falls_with_flow():
    R = [tube_film_resistance(m, SINGLE.tube.inner_radius_m, WATER, 200.0) for m in (0.05, 0.1, 0.3, 0.6, 1.2)]
    assert np.all(np.diff(R) < 0)
