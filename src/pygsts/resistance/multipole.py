"""Multipole backend: local and effective borehole resistances, with no external dependency.

**Local resistances.**  For U-tubes, the multipole method (Claesson & Hellström 2011;
:mod:`._multipole`) gives the resistance matrix between the legs and the average borehole
wall, with each leg's fluid-to-grout resistance ``R_p`` from :mod:`pygsts.fluid` (Eq. 2).
For a coaxial exchanger the cross-section is radially symmetric, and Hellström's (1991,
Sec. 8.3) Δ-circuit is exact: the annulus is coupled to the wall through
``R_1 = R_fao + R'_p,outer + ln(r_b/r_po)/(2 pi lambda_b)`` (Eq. 8.23, plus the grout
annulus) and to the center pipe through ``R_12 = R_fc + R'_p,inner + R_fai`` (Eq. 8.22); the
center pipe has no direct path to the wall (Eq. 8.24).  The local borehole resistance
``R_b`` has all fluids at one temperature (Claesson & Hellström 2011, Eq. 54).

**Effective resistance.**  ``R_b*`` relates the mean fluid temperature,
``(T_in + T_out)/2``, to the average borehole-wall temperature (Hellström 1991, Eqs. 8.83-8.85).
It is obtained from the steady heat balance along the flow channels (Eq. 8.77) for a uniform
borehole-wall temperature (Sec. 8.6.1), written for any number of channels::

    s_m m_m c_f dT_m/dz = -q_m = -sum_n K_mn (T_n - T_b),    0 <= z <= H

with ``K`` the inverse of the resistance matrix, ``m_m`` the channel's mass flow and
``s_m = +1`` (down) or ``-1`` (up), the channels joined at the bottom (Eq. 8.81) and, for
U-tubes in series, at the top.  Its solution is a matrix exponential.  For two channels it is
Hellström's closed form ``R_b* = R_b eta coth(eta)`` (Eqs. 8.87-8.88).

**Convection-layer resistance.**  Xu & Spitler (2006, Eq. 5; Xu 2007, Eq. 4-6) give the
convection layer of their radial model the resistance that convection adds to the borehole:
``R_conv = R_BH - R_TG``, the local borehole resistance with the fluid film less the same
resistance without it (fluid at the inner pipe wall), both from the multipole method.  The
film enters the multipoles through ``beta`` (Eq. 2), so ``R_conv`` differs from the film
resistance divided by the number of legs where the legs interact.  For a coaxial exchanger
(not treated by Xu & Spitler) the same definition gives the film on the inside of the outer
pipe, ``R_fao``: the annulus reaches the wall through a series circuit (Eq. 8.23).

References
----------
Xu, X. and Spitler, J. D. (2006). Modeling of vertical ground loop heat exchangers with
variable convective resistance and thermal mass of the fluid. Proc. 10th International
Conference on Thermal Energy Storage (Ecostock), Pomona, NJ.
Xu, X. (2007). Simulation and optimal control of hybrid ground source heat pump systems.
PhD thesis, Oklahoma State University.
"""

from __future__ import annotations

from math import log, pi

import numpy as np
from bhtypes import Coaxial, DoubleUTube, SingleUTube
from scipy.linalg import expm

from .._inputs import check_heat_exchanger
from ..fluid import (
    annulus_film_resistances,
    film_resistance,
    fluid_state,
    pipe_mass_flow,
    scp_fluid,
    tube_film_resistance,
    wall_resistance,
)
from ._multipole import DEFAULT_ORDER, borehole_resistance, resistance_matrix

TWO_PI = 2.0 * pi


def _u_tube_network(borehole, pipe, grout, soil, fluid, m_flow, order, convection=True):
    """``(R_hat, flows, directions, joins)`` for a U-tube, legs ordered inlets then outlets.

    ``convection=False`` leaves out the fluid film: each leg's ``R_p`` is its wall alone.
    """
    k_b = grout.thermal_conductivity_w_per_m_k
    m_pipe = pipe_mass_flow(pipe, m_flow)
    if convection:
        R_p = film_resistance(m_pipe, pipe, fluid, borehole.length_m)
    else:
        tube = pipe.tube
        R_p = wall_resistance(tube.inner_radius_m, tube.outer_radius_m, tube.thermal_conductivity_w_per_m_k)
    z = [complex(x, y) for x, y in pipe.leg_positions()]
    r_hat = resistance_matrix(
        z,
        pipe.tube.outer_radius_m,
        TWO_PI * k_b * R_p,
        borehole.radius_m,
        k_b,
        soil.thermal_conductivity_w_per_m_k,
        order,
    )
    if isinstance(pipe, SingleUTube):
        return r_hat, [m_pipe] * 2, [1, -1], {"bottom": [(0, 1)], "top": [], "inlets": [0], "outlets": [1]}
    # legs [in_1, in_2, out_1, out_2]; U-tube i joins in_i and out_i at the bottom
    joins = {"bottom": [(0, 2), (1, 3)]}
    if pipe.flow == "parallel":
        joins |= {"top": [], "inlets": [0, 1], "outlets": [2, 3]}
    else:  # out_1 feeds in_2 at the top
        joins |= {"top": [(2, 1)], "inlets": [0], "outlets": [3]}
    return r_hat, [m_pipe] * 4, [1, 1, -1, -1], joins


def _coaxial_resistances(borehole, pipe, grout, fluid, m_flow, convection=True):
    """``(R_1, R_12)`` of Hellström's (1991) Δ-circuit for a coaxial exchanger (Eqs. 8.22-8.23).

    ``convection=False`` leaves out the fluid films.
    """
    r_ci, r_co = (pipe.center.inner_radius_m, pipe.center.outer_radius_m)
    r_oi, r_oo = (pipe.outer.inner_radius_m, pipe.outer.outer_radius_m)
    H = borehole.length_m
    R_fai, R_fao = annulus_film_resistances(m_flow, r_co, r_oi, fluid, H) if convection else (0.0, 0.0)
    R_fc = tube_film_resistance(m_flow, r_ci, fluid, H) if convection else 0.0
    R_1 = (
        R_fao
        + wall_resistance(r_oi, r_oo, pipe.outer.thermal_conductivity_w_per_m_k)
        + log(borehole.radius_m / r_oo) / (TWO_PI * grout.thermal_conductivity_w_per_m_k)
    )
    R_12 = R_fc + wall_resistance(r_ci, r_co, pipe.center.thermal_conductivity_w_per_m_k) + R_fai
    return R_1, R_12


def _coaxial_network(borehole, pipe, grout, fluid, m_flow, convection=True):
    """``(K, flows, directions, joins)`` for a coaxial exchanger, channels [annulus, center]."""
    R_1, R_12 = _coaxial_resistances(borehole, pipe, grout, fluid, m_flow, convection)
    K = np.array([[1.0 / R_1 + 1.0 / R_12, -1.0 / R_12], [-1.0 / R_12, 1.0 / R_12]])
    down = 1 if pipe.inlet == "center" else 0
    directions = [-1, 1] if down == 1 else [1, -1]
    joins = {"bottom": [(down, 1 - down)], "top": [], "inlets": [down], "outlets": [1 - down]}
    return K, [m_flow, m_flow], directions, joins


def effective_resistance(K, flows, directions, joins, cp: float, H: float) -> float:
    """``R_b*`` [m.K/W] from the channel heat balance at a uniform borehole-wall temperature.

    ``K`` is the conductance matrix (``q = K (T - T_b)``), ``flows`` the channel mass flows
    [kg/s], ``directions`` +1 (down) or -1 (up), and ``joins`` the connections: ``bottom``
    and ``top`` pairs ``(from, to)`` of channels sharing a temperature there, and the
    ``inlets`` and ``outlets`` at the top (outlets mixed by flow).
    """
    K = np.asarray(K, dtype=float)
    flows, directions = np.asarray(flows, dtype=float), np.asarray(directions, dtype=float)
    n = K.shape[0]
    A = -K / (directions * flows * cp)[:, None]  # d(theta)/dz = A theta, theta = T - T_b
    E = expm(A * H)
    rows, rhs = [], []
    for channel in joins["inlets"]:  # theta(0) = theta_in = 1 at each inlet
        rows.append(np.eye(n)[channel])
        rhs.append(1.0)
    for a, b in joins["bottom"]:  # theta_a(H) = theta_b(H)
        rows.append(E[a] - E[b])
        rhs.append(0.0)
    for a, b in joins["top"]:  # theta_a(0) = theta_b(0)
        rows.append(np.eye(n)[a] - np.eye(n)[b])
        rhs.append(0.0)
    theta_0 = np.linalg.solve(np.array(rows), np.array(rhs))
    outlets = joins["outlets"]
    theta_out = float(np.dot(flows[outlets], theta_0[outlets]) / flows[outlets].sum())
    m_total = float(flows[joins["inlets"]].sum())
    # Eqs. 8.83-8.85: R_b* = (theta_mean - 0) / q_mean, q_mean = m c (theta_in - theta_out) / H
    return H / (m_total * cp) * 0.5 * (1.0 + theta_out) / (1.0 - theta_out)


def _network(bhe, fluid, m_flow, order, convection=True):
    """``(K, flows, directions, joins, R_b)``: conductances, flow arrangement and local ``R_b``.

    ``convection=False`` leaves out the fluid films (the fluid at the inner pipe walls).
    """
    borehole, pipe, grout, soil = bhe.borehole, bhe.pipe, bhe.grout, bhe.soil
    if isinstance(pipe, Coaxial):
        K, flows, directions, joins = _coaxial_network(borehole, pipe, grout, fluid, m_flow, convection)
        return K, flows, directions, joins, 1.0 / K.sum()
    if isinstance(pipe, SingleUTube | DoubleUTube):
        r_hat, flows, directions, joins = _u_tube_network(borehole, pipe, grout, soil, fluid, m_flow, order, convection)
        return np.linalg.inv(r_hat), flows, directions, joins, borehole_resistance(r_hat)
    raise TypeError(f"unsupported pipe geometry {type(pipe).__name__}")


def local_borehole_resistance(bhe, fluid, m_flow, order=DEFAULT_ORDER) -> float:
    """Local borehole resistance ``R_b`` [m.K/W], all fluids at one temperature (Eq. 54; Eq. 8.15).

    ``fluid`` is a :class:`~pygsts.fluid.FluidState` (a fluid at a temperature).
    """
    return _network(check_heat_exchanger(bhe), fluid, m_flow, order)[4]


def convection_layer_resistance(bhe, fluid, m_flow, order=DEFAULT_ORDER) -> float:
    """``R_BH - R_TG`` [m.K/W]: what the fluid films add to the local ``R_b`` (Xu & Spitler 2006, Eq. 5).

    ``fluid`` is a :class:`~pygsts.fluid.FluidState` (a fluid at a temperature).
    """
    bhe = check_heat_exchanger(bhe)
    R_BH = _network(bhe, fluid, m_flow, order)[4]
    R_TG = _network(bhe, fluid, m_flow, order, convection=False)[4]
    return R_BH - R_TG


def effective_borehole_resistance(bhe, fluid, m_flow, fluid_temperature_c, order=DEFAULT_ORDER) -> float:
    """Effective borehole resistance ``R_b*`` [m.K/W] for a uniform borehole-wall temperature.

    Single U-tubes, double U-tubes (parallel or series) and coaxial exchangers.  Flow- and
    temperature-dependent through the convective resistances and the fluid's heat capacity;
    cheap (no STS solve), so it may be called every step of a variable-flow simulation.

    Parameters
    ----------
    bhe : bhtypes ``BoreholeHeatExchanger``
        Single U-tube, double U-tube or coaxial pipe, in its borehole, grout and soil.
    fluid : SecondaryCoolantProps fluid
    m_flow : float
        Borehole mass flow rate [kg/s].
    fluid_temperature_c : float
        Bulk fluid temperature [degC] at which the fluid properties are evaluated.
    order : int
        Multipole order ``J`` (U-tubes).
    """
    bhe = check_heat_exchanger(bhe)
    state = fluid_state(fluid, fluid_temperature_c)
    K, flows, directions, joins, _R_b = _network(bhe, state, m_flow, order)
    return effective_resistance(K, flows, directions, joins, state.cp, bhe.borehole.length_m)


class MultipoleResistance:
    """Multipole resistances for one borehole, at any flow and fluid temperature.

    ``effective`` is :func:`effective_borehole_resistance`, ``local`` the local ``R_b`` and
    ``convective`` the convection-layer resistance :func:`convection_layer_resistance`
    (Xu & Spitler 2006, Eq. 5).
    """

    source = "multipole"

    def __init__(self, bhe, fluid, order: int = DEFAULT_ORDER):
        self.bhe, self.order = check_heat_exchanger(bhe), order
        self.fluid = scp_fluid(fluid)  # properties are evaluated per call

    def effective(self, m_flow: float, temperature: float) -> float:
        return effective_borehole_resistance(self.bhe, self.fluid, m_flow, temperature, self.order)

    def local(self, m_flow: float, temperature: float) -> float:
        return local_borehole_resistance(self.bhe, fluid_state(self.fluid, temperature), m_flow, self.order)

    def convective(self, m_flow: float, temperature: float) -> float:
        return convection_layer_resistance(self.bhe, fluid_state(self.fluid, temperature), m_flow, self.order)
