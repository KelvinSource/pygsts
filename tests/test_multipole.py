"""The multipole method and the effective borehole resistance, checked against the literature.

- Claesson & Hellström (2011): Table 1 (resistances and conductances for J = 0 ... 3), the
  heat flows of Eq. 56, and the symmetry of the resistance matrix (Eq. 50).
- A centered pipe, where the multipoles vanish and Eq. 33 is the exact radial resistance.
- Hellström (1991, Sec. 8.6.1): the channel heat balance reproduces ``R_b* = R_b eta coth(eta)``
  (Eqs. 8.87-8.88), its small-``eta`` expansion (Eq. 8.90) and limit ``R_b* -> R_b`` (Eq. 8.91),
  is independent of the flow direction (Sec. 8.6.2), and for a symmetric parallel double U-tube
  equals the two-channel problem the symmetry reduces it to (Sec. 8.5).
"""

from math import log, pi, tanh

import numpy as np
import pytest
from bhtypes import Borehole, BoreholeHeatExchanger, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
from scp.water import Water

from pygsts import effective_borehole_resistance
from pygsts.fluid import fluid_state
from pygsts.resistance._multipole import borehole_resistance, resistance_matrix
from pygsts.resistance.multipole import _network, effective_resistance, local_borehole_resistance

# Claesson & Hellström (2011), Eq. 55
CASE = {"z": [0.03 + 0.0j, -0.03 + 0.02j], "r_p": 0.02, "beta": 1.2, "r_b": 0.07, "k_b": 1.5, "k_s": 2.5}
# Table 1: J -> (100 R11, 100 R12, 100 R22, K1b, K12, K2b, Kb)
TABLE_1 = {
    0: (25.486, 1.538, 25.207, 3.698, 0.240, 3.742, 7.439),
    1: (25.569, 1.562, 25.288, 3.683, 0.243, 3.727, 7.410),
    2: (25.590, 1.561, 25.309, 3.681, 0.242, 3.724, 7.405),
    3: (25.592, 1.561, 25.311, 3.680, 0.242, 3.724, 7.404),
}


def _table_1_row(order):
    R = resistance_matrix(**CASE, order=order)
    det = R[0, 0] * R[1, 1] - R[0, 1] ** 2
    conductances = ((R[1, 1] - R[0, 1]) / det, R[0, 1] / det, (R[0, 0] - R[0, 1]) / det)  # Eq. 44
    return R, (100 * R[0, 0], 100 * R[0, 1], 100 * R[1, 1], *conductances, conductances[0] + conductances[2])


@pytest.mark.parametrize("order", list(TABLE_1))
def test_claesson_hellstrom_table_1(order):
    R, row = _table_1_row(order)
    np.testing.assert_allclose(row, TABLE_1[order], rtol=0, atol=5e-4)  # three decimals
    assert R[0, 1] == pytest.approx(R[1, 0], rel=1e-12)  # Eq. 50
    assert 1 / borehole_resistance(R) == pytest.approx(TABLE_1[order][-1], abs=5e-4)  # Eq. 54


def test_claesson_hellstrom_eq_56():
    """J = 3, both fluids at 1 above the wall: q_1 = K_1b = 3.680, q_2 = K_2b = 3.724."""
    q = np.linalg.solve(resistance_matrix(**CASE, order=3), np.ones(2))
    np.testing.assert_allclose(q, [3.680, 3.724], atol=5e-4)


def test_multipoles_converge():
    """Each order changes the resistances less than the one before (Table 1)."""
    rows = [np.array(_table_1_row(order)[1][:3]) for order in range(4)]
    steps = [np.max(np.abs(rows[j + 1] - rows[j])) for j in range(3)]
    assert steps[2] < steps[1] < steps[0]


def test_centered_pipe_is_the_radial_resistance():
    """One pipe on the axis: the multipoles vanish and R = (ln(r_b/r_p) + beta) / (2 pi lambda_b)."""
    r_p, beta, r_b, k_b = 0.03, 0.8, 0.075, 1.5
    exact = (log(r_b / r_p) + beta) / (2 * pi * k_b)
    for order in (0, 3):
        R = resistance_matrix([0j], r_p, beta, r_b, k_b, 2.0, order=order)
        assert R[0, 0] == pytest.approx(exact, rel=1e-12)


def test_geometry_checked():
    """Eq. 5: pipes inside the borehole and not overlapping."""
    with pytest.raises(ValueError, match="outside the borehole"):
        resistance_matrix([0.06 + 0j], 0.02, 1.2, 0.07, 1.5, 2.5)
    with pytest.raises(ValueError, match="overlap"):
        resistance_matrix([0.015 + 0j, -0.015 + 0j], 0.02, 1.2, 0.07, 1.5, 2.5)


# --- effective resistance ------------------------------------------------------------------


def _two_channel_closed_form(K, m_flow, cp, H):
    """Hellström (1991), Eqs. 8.87-8.88, from the Δ-circuit of conductance matrix K."""
    R_b = 1.0 / K.sum()
    R_12 = -1.0 / K[0, 1]
    eta = H / (m_flow * cp) / (2 * R_b) * np.sqrt(1 + 4 * R_b / R_12)
    return R_b * eta / tanh(eta), R_b, R_12


def _single_u_joins(down):
    return {"bottom": [(down, 1 - down)], "top": [], "inlets": [down], "outlets": [1 - down]}


@pytest.mark.parametrize(("m_flow", "H"), [(0.3, 100.0), (0.05, 200.0), (1.0, 50.0)])
def test_effective_resistance_is_eta_coth_eta(m_flow, H):
    """The asymmetric two-pipe case of Eq. 55, in both flow directions."""
    K, cp = np.linalg.inv(resistance_matrix(**CASE, order=3)), 4000.0
    expected, _, _ = _two_channel_closed_form(K, m_flow, cp, H)
    for down in (0, 1):
        directions = [1, -1] if down == 0 else [-1, 1]
        R = effective_resistance(K, [m_flow, m_flow], directions, _single_u_joins(down), cp, H)
        assert R == pytest.approx(expected, rel=1e-12)


def test_small_eta_expansion_and_limit():
    """Eq. 8.90 for eta <= 1, and R_b* -> R_b as eta -> 0 (Eq. 8.91: within 5 % for eta < 0.4)."""
    K, cp, H = np.linalg.inv(resistance_matrix(**CASE, order=3)), 4000.0, 100.0
    for m_flow in (0.6, 2.0, 20.0):
        R = effective_resistance(K, [m_flow, m_flow], [1, -1], _single_u_joins(0), cp, H)
        _, R_b, R_12 = _two_channel_closed_form(K, m_flow, cp, H)
        R_v = H / (m_flow * cp)
        eta = R_v / (2 * R_b) * np.sqrt(1 + 4 * R_b / R_12)
        assert eta <= 1.0
        series = R_b + R_v**2 / (3 * R_12) + R_v**2 / (12 * R_b)
        assert R == pytest.approx(series, rel=eta**4 / 10)  # the next term of eta coth(eta) is -eta^4/45
        if eta < 0.4:
            assert 1.0 <= R / R_b < 1.05


BOREHOLE, GROUT, SOIL = Borehole(150.0, 0.15), Grout(1.5, 3.9e6), Soil(2.5, 2.5e6)
WATER = Water()


@pytest.mark.parametrize("inlets", ["adjacent", "diagonal"])
def test_parallel_double_u_reduces_by_symmetry(inlets):
    """The two inlet legs, and the two outlet legs, stay at one temperature (Hellström 1991, Sec. 8.5):
    the four-channel balance equals two channels with the grouped conductances and the full flow."""
    pipe = DoubleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.0266, inlets=inlets, flow="parallel")
    m_flow, T = 0.4, 15.0
    state = fluid_state(WATER, T)
    K, flows, directions, joins, _ = _network(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), state, m_flow, 3)
    groups = [[0, 1], [2, 3]]  # inlets, outlets
    K2 = np.array([[K[np.ix_(a, b)].sum() for b in groups] for a in groups])
    expected, _, _ = _two_channel_closed_form(K2, m_flow, state.cp, BOREHOLE.length_m)
    four_channel = effective_resistance(K, flows, directions, joins, state.cp, BOREHOLE.length_m)
    assert four_channel == pytest.approx(expected, rel=1e-10)
    assert (
        effective_borehole_resistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), WATER, m_flow, T)
        == four_channel
    )


@pytest.mark.parametrize(
    "pipe",
    [
        SingleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.032),
        DoubleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.0266, flow="parallel"),
        DoubleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.0266, flow="series"),
        Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6)),
        Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6), inlet="annulus"),
    ],
    ids=["single", "double_parallel", "double_series", "coaxial_center_in", "coaxial_annulus_in"],
)
def test_effective_exceeds_local_and_approaches_it_at_high_flow(pipe):
    """The leg-to-leg exchange only adds resistance, and vanishes as the flow grows (Eq. 8.91).

    The convective resistances are frozen at one flow so that only the axial effect varies."""
    T = 15.0
    state = fluid_state(WATER, T)
    K, flows, directions, joins, R_b = _network(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), state, 0.5, 3)
    assert local_borehole_resistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), state, 0.5) == R_b
    previous = np.inf
    for scale in (0.2, 1.0, 5.0, 100.0):
        R = effective_resistance(K, np.asarray(flows) * scale, directions, joins, state.cp, BOREHOLE.length_m)
        assert R_b <= R < previous
        previous = R
    assert previous == pytest.approx(R_b, rel=1e-3)


def test_coaxial_is_eta_coth_eta_with_no_center_to_wall_path():
    """Hellström (1991), Eqs. 8.22-8.24 and 8.87: R_2 infinite, R_a = R_12."""
    pipe = Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6))
    state = fluid_state(WATER, 15.0)
    K, flows, directions, joins, R_b = _network(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), state, 0.3, 3)
    expected, R_b_closed, _ = _two_channel_closed_form(K, 0.3, state.cp, BOREHOLE.length_m)
    assert R_b == pytest.approx(R_b_closed, rel=1e-12)
    assert effective_resistance(K, flows, directions, joins, state.cp, BOREHOLE.length_m) == pytest.approx(
        expected, rel=1e-12
    )


# --- convection-layer resistance (Xu & Spitler 2006, Eq. 5) --------------------------------


def _leg_film(pipe, state, m_flow):
    """One U-tube leg's fluid film resistance, without the wall."""
    from pygsts.fluid import pipe_mass_flow, tube_film_resistance, tube_length

    return tube_film_resistance(
        pipe_mass_flow(pipe, m_flow), pipe.tube.inner_radius_m, state, tube_length(pipe, BOREHOLE.length_m)
    )


@pytest.mark.parametrize(
    ("pipe", "legs"),
    [
        (SingleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.032), 2),
        (DoubleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.0266, flow="parallel"), 4),
        (DoubleUTube(Tube(0.0274, 0.0334, 0.4, 1.5e6), 0.0266, flow="series"), 4),
    ],
    ids=["single", "double_parallel", "double_series"],
)
def test_convection_layer_is_the_film_per_leg_for_line_sources(pipe, legs):
    """At J = 0 the film enters each leg's self-resistance only (Eq. 33), so R_BH - R_TG is the
    film resistance with the legs in parallel."""
    from pygsts.resistance.multipole import convection_layer_resistance

    state = fluid_state(WATER, 15.0)
    bhe = BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL)
    expected = _leg_film(pipe, state, 0.3) / legs
    assert convection_layer_resistance(bhe, state, 0.3, order=0) == pytest.approx(expected, rel=1e-12)
    # with multipoles the film also changes the legs' interaction through beta
    assert convection_layer_resistance(bhe, state, 0.3) != pytest.approx(expected, rel=1e-3)


def test_convection_layer_of_a_coaxial_exchanger_is_the_outer_annulus_film():
    """The annulus reaches the wall through a series circuit (Hellström 1991, Eq. 8.23)."""
    from pygsts.fluid import annulus_film_resistances
    from pygsts.resistance.multipole import MultipoleResistance

    pipe = Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6))
    state = fluid_state(WATER, 15.0)
    R_fao = annulus_film_resistances(0.3, 0.025, 0.0485, state, BOREHOLE.length_m)[1]
    model = MultipoleResistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), WATER)
    assert model.convective(0.3, 15.0) == pytest.approx(R_fao, rel=1e-12)
