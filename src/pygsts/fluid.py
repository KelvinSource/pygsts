"""Fluid properties and fluid-side heat transfer.

The fluid is a SecondaryCoolantProps (``scp``) fluid, e.g. ``scp.water.Water()`` or
``scp.propylene_glycol.PropyleneGlycol(0.25)``, whose properties are evaluated at a
temperature (:func:`fluid_state`).

**Circular tube**: Gnielinski, V. (2013), "On heat transfer in tubes", International Journal
of Heat and Mass Transfer 63: 134-140, for the uniform wall temperature to which the effective
borehole resistance refers.  ``Re = 4 m / (pi mu d)`` (Hellström 1991, Eq. 7.25).

- Laminar, ``Re < 2300``: Eq. 7, the mean Nusselt number with thermal entrance effects,
  ``Nu = (3.66^3 + 0.7^3 + (Nu_2 - 0.7)^3 + Nu_3^3)^(1/3)`` with
  ``Nu_2 = 1.615 (Re Pr d/L)^(1/3)`` and ``Nu_3 = (2/(1 + 22 Pr))^(1/6) (Re Pr d/L)^(1/2)``
  (Eqs. 8-10).
- Turbulent, ``Re > 4000``: Eq. 2, ``Nu = (xi/8)(Re - 1000) Pr / (1 + 12.7 (xi/8)^(1/2)
  (Pr^(2/3) - 1)) [1 + (d/L)^(2/3)] K``, with Konakov's friction factor
  ``xi = (1.8 log10 Re - 1.5)^-2`` (Eq. 6) and ``K = 1``: the wall temperature, which sets
  ``K = (Pr/Pr_w)^0.11`` (Eq. 3), is not known here, and Gnielinski takes ``K = 1`` himself.
- Transition, ``2300 <= Re <= 4000``: linear interpolation between the laminar value at
  ``Re = 2300`` and the turbulent value at ``Re = 4000`` (Eqs. 16-17), so ``Nu`` is
  continuous in ``Re``.

``L`` is the tube's flow length: ``2H`` for each U-tube, ``H`` for a coaxial center pipe
(:func:`tube_length`).

**Annulus** (Hellström 1991, Sec. 7.3; Gnielinski 2013 covers tubes only), hydraulic
diameter ``d_h = 2 (r_o - r_i)`` (Eq. 7.67).  Laminar (``Re < 2300``): ``Nu_ii = 3.66 + 1.2
r*^-0.8`` and ``Nu_oo = 3.66 + 1.2 r*^0.5`` (Eqs. 7.81-7.82), ``r* = r_i / r_o``.  Turbulent:
the tube value at ``d_h``, for which Hellström refers to Gnielinski's formula (here Gnielinski
2013, Eq. 2), corrected for each surface (Eq. 7.87, with ``zeta = 1`` as in the
VDI-Wärmeatlas).  The heat flow between the two channels is small next to that to the ground,
so the single-surface values are used (Sec. 7.3).

**Resistances** (Hellström 1991): ``R_fc = 1/(pi lambda_f Nu)`` for a tube (Eq. 7.29);
``R_fai = (1/r* - 1)/(pi lambda_f Nu_i)`` and ``R_fao = (1 - r*)/(pi lambda_f Nu_o)`` for the
inner and outer annulus surfaces (Eqs. 7.73, 7.76); the pipe wall ``R'_p = ln(r_po/r_pi)/(2 pi
lambda_p)`` (Eq. 8.2); and the fluid-to-grout resistance of a pipe ``R_p = R_fc + R'_p``
(Eq. 8.1, without a contact resistance).  Pipe roughness is not used: the correlations are for
smooth tubes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, log10, pi

from bhtypes import Coaxial, DoubleUTube, SingleUTube

#: Laminar below, transitional from (Gnielinski 2013, Eqs. 16-17).
RE_LAMINAR = 2300.0
#: Turbulent above (Gnielinski 2013, Eqs. 16-17).
RE_TURBULENT = 4000.0


@dataclass(frozen=True)
class FluidState:
    """A SecondaryCoolantProps fluid's properties at one temperature."""

    fluid: object  # the scp fluid
    T_C: float  # [degC]
    rho: float  # [kg/m^3]
    mu: float  # [Pa.s]
    cp: float  # [J/kg/K]
    k: float  # [W/m/K]

    @property
    def rhoCp(self) -> float:
        """Volumetric heat capacity [J/m^3/K]."""
        return self.rho * self.cp

    @property
    def Pr(self) -> float:
        return self.mu * self.cp / self.k


def scp_fluid(fluid):
    """The SecondaryCoolantProps fluid itself (unwrapping a :class:`FluidState`); ``TypeError`` otherwise."""
    if isinstance(fluid, FluidState):
        return fluid.fluid
    if not all(callable(getattr(fluid, name, None)) for name in ("rho", "mu", "cp", "k")):
        hint = (
            " (a pygfunction Fluid? pass its SecondaryCoolantProps fluid, fluid.fluid)"
            if hasattr(fluid, "fluid")
            else ""
        )
        raise TypeError(
            f"fluid must be a SecondaryCoolantProps fluid, e.g. scp.water.Water(), got {type(fluid).__name__}{hint}"
        )
    return fluid


def fluid_state(fluid, temperature_c: float) -> FluidState:
    """``fluid`` (a SecondaryCoolantProps fluid, or a :class:`FluidState`) evaluated at ``temperature_c``."""
    fluid = scp_fluid(fluid)
    T = float(temperature_c)
    return FluidState(fluid, T, fluid.rho(T), fluid.mu(T), fluid.cp(T), fluid.k(T))


def friction_factor(Re: float) -> float:
    """Konakov's friction factor for smooth tubes, ``xi = (1.8 log10 Re - 1.5)^-2`` (Gnielinski 2013, Eq. 6)."""
    return (1.8 * log10(Re) - 1.5) ** -2


def nusselt_laminar(Re: float, Pr: float, d_over_L: float) -> float:
    """Mean laminar Nusselt number at uniform wall temperature (Gnielinski 2013, Eqs. 7-10)."""
    graetz = Re * Pr * d_over_L
    nu_1 = 3.66
    nu_2 = 1.615 * graetz ** (1.0 / 3.0)
    nu_3 = (2.0 / (1.0 + 22.0 * Pr)) ** (1.0 / 6.0) * graetz**0.5
    return (nu_1**3 + 0.7**3 + (nu_2 - 0.7) ** 3 + nu_3**3) ** (1.0 / 3.0)


def nusselt_turbulent(Re: float, Pr: float, d_over_L: float) -> float:
    """Turbulent Nusselt number, Gnielinski (2013) Eq. 2 with Eq. 6 and ``K = 1``."""
    xi8 = friction_factor(Re) / 8.0
    return (
        xi8 * (Re - 1000.0) * Pr / (1.0 + 12.7 * xi8**0.5 * (Pr ** (2.0 / 3.0) - 1.0)) * (1.0 + d_over_L ** (2.0 / 3.0))
    )


def nusselt_tube(Re: float, Pr: float, d_over_L: float) -> float:
    """Circular tube, all flow regimes (Gnielinski 2013): laminar, interpolated, turbulent."""
    if Re < RE_LAMINAR:
        return nusselt_laminar(Re, Pr, d_over_L)
    if Re > RE_TURBULENT:
        return nusselt_turbulent(Re, Pr, d_over_L)
    gamma = (Re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR)  # Eq. 17
    return (1.0 - gamma) * nusselt_laminar(RE_LAMINAR, Pr, d_over_L) + gamma * nusselt_turbulent(
        RE_TURBULENT, Pr, d_over_L
    )  # Eq. 16


def nusselt_annulus(Re: float, Pr: float, r_star: float, d_h_over_L: float) -> tuple[float, float]:
    """``(Nu_i, Nu_o)`` of the inner and outer surfaces of an annulus, ``r* = r_i/r_o``."""
    if Re < RE_LAMINAR:
        return 3.66 + 1.2 * r_star**-0.8, 3.66 + 1.2 * r_star**0.5  # Hellström (1991), Eqs. 7.81-7.82
    nu_pipe = nusselt_turbulent(Re, Pr, d_h_over_L)
    return nu_pipe * 0.86 * r_star**-0.16, nu_pipe * (1.0 - 0.14 * r_star**0.6)  # Eq. 7.87, zeta = 1


def reynolds_tube(m_flow: float, r_in: float, fluid: FluidState) -> float:
    """``Re = 4 m / (pi mu 2 r_in)`` for mass flow ``m`` in a tube (Eq. 7.25)."""
    return 2.0 * abs(m_flow) / (pi * r_in * fluid.mu)


def reynolds_annulus(m_flow: float, r_i: float, r_o: float, fluid: FluidState) -> float:
    """``Re = 4 m / (pi mu 2 (r_o + r_i))`` for mass flow ``m`` in an annulus (Eq. 7.69)."""
    return 2.0 * abs(m_flow) / (pi * (r_o + r_i) * fluid.mu)


def tube_film_resistance(m_flow: float, r_in: float, fluid: FluidState, length: float) -> float:
    """``R_fc = 1/(pi lambda_f Nu)`` [m.K/W] for mass flow ``m_flow`` in a tube of flow length ``length``."""
    Re = reynolds_tube(m_flow, r_in, fluid)
    return 1.0 / (pi * fluid.k * nusselt_tube(Re, fluid.Pr, 2.0 * r_in / length))


def annulus_film_resistances(
    m_flow: float, r_i: float, r_o: float, fluid: FluidState, length: float
) -> tuple[float, float]:
    """``(R_fai, R_fao)`` [m.K/W] at the inner and outer surfaces of an annulus (Eqs. 7.73, 7.76)."""
    r_star = r_i / r_o
    Re = reynolds_annulus(m_flow, r_i, r_o, fluid)
    nu_i, nu_o = nusselt_annulus(Re, fluid.Pr, r_star, 2.0 * (r_o - r_i) / length)
    return (1.0 / r_star - 1.0) / (pi * fluid.k * nu_i), (1.0 - r_star) / (pi * fluid.k * nu_o)


def wall_resistance(r_in: float, r_out: float, k_p: float) -> float:
    """``R'_p = ln(r_out/r_in) / (2 pi lambda_p)`` [m.K/W] (Eq. 8.2)."""
    return log(r_out / r_in) / (2.0 * pi * k_p)


def pipe_mass_flow(pipe, m_flow: float) -> float:
    """Mass flow in each U-tube leg: half the borehole flow in a parallel double U-tube."""
    return m_flow / 2.0 if isinstance(pipe, DoubleUTube) and pipe.flow == "parallel" else m_flow


def tube_length(pipe, borehole_length: float) -> float:
    """Flow length of one tube: ``2H`` for each U-tube (down and up), ``H`` for a coaxial center pipe."""
    if isinstance(pipe, Coaxial):
        return borehole_length
    if isinstance(pipe, SingleUTube | DoubleUTube):
        return 2.0 * borehole_length
    raise TypeError(f"unsupported pipe geometry {type(pipe).__name__}")


def film_resistance(m_flow_pipe: float, pipe, fluid: FluidState, borehole_length: float) -> float:
    """``R_p = R_fc + R'_p`` [m.K/W], fluid to the outer wall of one U-tube leg (Eq. 8.1)."""
    return tube_film_resistance(
        m_flow_pipe, pipe.tube.inner_radius_m, fluid, tube_length(pipe, borehole_length)
    ) + wall_resistance(pipe.tube.inner_radius_m, pipe.tube.outer_radius_m, pipe.tube.thermal_conductivity_w_per_m_k)


def reynolds_number(pipe, m_flow: float, fluid, temperature_c: float | None = None) -> float:
    """Reynolds number of the ground-coupled channel for a borehole flow ``m_flow`` [kg/s].

    One U-tube leg (half the flow in a parallel double U-tube), or the annulus of a coaxial
    exchanger.  ``fluid`` is a SecondaryCoolantProps fluid evaluated at ``temperature_c``, or
    a :class:`FluidState`.
    """
    fluid = fluid if isinstance(fluid, FluidState) and temperature_c is None else fluid_state(fluid, temperature_c)
    if isinstance(pipe, Coaxial):
        return reynolds_annulus(m_flow, pipe.center.outer_radius_m, pipe.outer.inner_radius_m, fluid)
    if isinstance(pipe, SingleUTube | DoubleUTube):
        return reynolds_tube(pipe_mass_flow(pipe, m_flow), pipe.tube.inner_radius_m, fluid)
    raise TypeError(f"unsupported pipe geometry {type(pipe).__name__}")
