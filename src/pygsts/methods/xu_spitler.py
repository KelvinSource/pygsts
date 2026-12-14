"""Xu & Spitler (2006) short-time-step g-function.

A 1-D radial finite-volume model of the borehole cross-section: fluid annulus ->
artificial convection layer -> tube -> grout -> soil.  The equivalent conductivities are
set so the model's resistance equals the borehole resistance, while each layer keeps its
real thermal mass.  A unit heat flux enters the fluid and the model is time-marched; the
whole g-function curve comes from one integration.

Every detail below is taken from the literature: Xu & Spitler (2006) and Xu (2007,
Sec. 4.1.2) for the model, and Yavuzturk & Spitler (1999) and Yavuzturk (1999) for the
short-time-step g-function it produces.

**Grid and properties** (Xu & Spitler 2006, "Geometry and gridding procedure", Eqs. 2-6;
Xu 2007, Eqs. 4-4 to 4-7), working outward:

- fluid: an annulus from ``r_fluid = r_in,convection - 3/4 dr_tube`` to
  ``r_in,convection``, 3 cells, conductivity 200 W/m/K, and the equivalent volumetric heat
  capacity of Eq. (2) -- the fluid in both legs -- times the fluid factor;
- convection layer: ``r_in,convection = r_in,tube - 1/4 dr_tube``, 1 cell, the conductivity
  of Eq. (6) from the convective resistance, and a heat capacity of 1 J/m^3/K;
- tube: ``r_out,tube = sqrt(2) r_p,out``, ``r_in,tube = r_out,tube - dr_tube`` (the real wall
  thickness), 4 cells, the real tube heat capacity;
- grout: from ``r_out,tube`` to the real borehole radius, 27 cells, the real grout heat
  capacity; tube and grout share the conductivity of Eq. (3);
- soil: from the borehole radius to a far-field radius of 10 m, 500 cells.

Each bullet of the paper's gridding list gives the cell count of the region the stated
radius bounds (``r_far``: soil; ``r_borehole``: grout; ``r_out,tube``: tube).  The bullet for
``r_fluid`` describes the fluid annulus, so its "3 cells" are the fluid's, although its
wording repeats "the artificial convection layer" (as does Xu 2007, p. 93).

**Fluid factor** (Xu & Spitler 2006; Xu 2007, Sec. 4.1.2): fluid outside the borehole is
represented by multiplying the fluid's equivalent heat capacity by a "fluid factor".  The
default of 1 is the borehole's own fluid, as in Xu's (2007) validation (Table 4.2); a
typical value for an actual system is 2.

**Solvers.**  The same layered problem -- the grid's regions, radii, conductivities and heat
capacities -- is solved one of two ways, selected with ``method``, each with its own settings:

- ``Laplace(lntts)`` (default): exactly, in the Laplace domain.  Each region is a cylindrical
  shell with an exact transfer relation between the temperature and the heat flow at its two
  faces (Carslaw & Jaeger 1959, Sec. 13.3), the fluid annulus included; chained from the far
  field inwards, they give the
  fluid's input impedance ``Z(s) = T_fluid / Q``, so the fluid temperature for a unit step of
  heat is ``Z(s)/s``.  This is the thermal-network form Javed & Claesson (2011) use for their
  composite cylinder, with Xu & Spitler's five regions as its rungs.  It is inverted at the
  requested ``lntts`` with an AAA rational approximation (:func:`pygsts.inversion.rational`).  No
  time step and no radial grid: the continuum solution of the equations the finite-volume model
  discretizes.
- ``FiniteVolume(time_step_s, final_time_s, *_cells)``: the paper's model.  Fully implicit
  (backward Euler) finite volumes (Xu 2007, after Patankar 1991; Yavuzturk 1999, Sec. 4.6.2),
  returning ``g`` at the end of every step.  The default step is 1 minute, the step Xu (2007,
  Table 4.3) used to validate this model against GEMS2D; GHEDesigner uses 2 minutes.  It converges to the
  Laplace solution as the step shrinks; at 1 minute it differs by about 0.01-0.02 in ``g`` in
  the first minutes and 0.0005 after a few hours.  Its grid defaults to the paper's cells per
  region (3 fluid, 1 convection, 4 tube, 27 grout, 500 soil); each count is an option.

In both, the far field is held at the initial temperature, which is uniform at the start
(Yavuzturk 1999, Sec. 4.4; Yavuzturk & Spitler 1999).

**The g-function** (Yavuzturk & Spitler 1999, Eqs. 1 and 7)::

    g(t_n / t_s) = 2 pi k_s [(T_fluid(t_n) - T_0) / q - R_b*]

with ``t_n`` the end of the ``n``-th time step and ``t_s = H^2 / (9 alpha_s)``.  Between
steps it is interpolated linearly (Yavuzturk & Spitler 1999).

**Borehole-wall response** (Mitchell 2019, Secs. 1.2.2 and 3.3.5).  With
``response="borehole_wall"`` the model returns the response of the borehole wall instead::

    g_bw(t_n / t_s) = 2 pi k_s (T_wall(t_n) - T_0) / q

the same run read at the wall, with no resistance subtracted.  The fluid g-function above
subtracts the steady ``R_b*`` from the fluid's response, as if the heat entering the fluid
reached the wall at once; its implied wall temperature is then negative at short times and
tends to ``-2 pi k_s R_b*`` as ``t -> 0`` (Brussieux & Bernier 2018; Mitchell 2019, Eq. 1.12).
The wall response is the physical one: it starts at 0, rises once heat has crossed the
grout, and meets the fluid g-function once the borehole interior is at steady state, by the
end of the range.  Mitchell (2019, Eqs. 3.8-3.10) uses it for the borehole-wall
temperature, with the fluid's own transient carried by separate exiting-fluid-temperature
response factors.  The Laplace solver evaluates it as the fluid impedance times each inner
shell's temperature ratio from its inner to its outer face; the finite volumes, as the
temperature of the face between the last grout cell and the first soil cell, weighted by the
half-cell conductances on either side.

**Effective borehole resistance.**  The model is calibrated to, and the g-function
subtracts, the effective borehole thermal resistance ``R_b*`` rather than the local
(cross-sectional) ``R_b``.  The g-function is the response of the *average* borehole wall
temperature (Eskilson 1987; Yavuzturk & Spitler 1999, Eq. 1), and a simulation recovers
the *average* fluid temperature from it as ``T_f = T_b + q R`` (Xu 2007, Eq. 4-2).
Hellstrom (1991, Eqs. 4.2 and 8.83-8.84; Claesson & Hellstrom 2011, Eqs. 59-60) defines
the resistance between exactly those two temperatures::

    T_f,mean - T_b,mean = q R_b*,    T_f,mean = (T_f,in + T_f,out) / 2

It includes the fluid temperature variation along the flow channels and the heat exchange
between them, which the local ``R_b`` (heat transfer at one depth) does not.  Xu &
Spitler (2006) and Yavuzturk & Spitler (1999) used the local resistance; that is the
limit ``R_b* ~ R_b`` when this counter-flow effect is small (Hellstrom 1991, Eq. 8.91:
within 5% for ``eta < 0.4``).  It is not small for long boreholes or low flow rates.

``R_b*`` is a steady-state result (Claesson & Hellstrom 2011): the axial fluid temperature
profile it accounts for takes about one fluid circulation time, ``pi r_p^2 2H / V_f``
(Eskilson 1987, Eq. 16) -- typically a few minutes -- to develop.  Before then neither
resistance is exact in a 1-D model, which has no axial dimension (Xu 2007, p. 118).

It is computed up to the later of 200 h, the range of the
short-time-step g-function (Yavuzturk & Spitler 1999), and ``Fo = alpha_s t / r_b^2 = 200``.
The second limit is pygsts' extension, so that the branch reaches its crossover with the
long-time (line-source) g-function, where :func:`pygsts.stitch` joins them.  Eskilson's
(1987, Eq. 32) borehole time ``t_b = 5 r_b^2/alpha_s`` (``Fo = 5``) is only the line source's
lower limit: the crossover comes later, by an amount set by the grout, pipe and fluid
(``Fo`` about 50 to 180 for grouts from 0.8 to 2.5 W/m.K; see :mod:`pygsts.gfunction`), and
for some of these it is past 200 h.  :func:`pygsts.sts_g_function` refuses times past this
end with either solver, rather than extrapolate; before it, the Laplace solver evaluates any
time, and the finite volumes start at their first step.

Every configuration -- single U, double U (parallel/series), coaxial -- reduces to the
paper's single-U-tube grid.  A single U-tube uses its real radii, as in the paper; double
U-tubes and coaxial exchangers (pygsts' extension) use an equivalent U-tube keeping the real
fluid and pipe-wall cross-sections (:func:`_equivalent_pipe_radii`).  The layers carry the
borehole resistance directly through Eqs. (3), (5) and (6), so no equivalent-geometry
root-solve is needed: the convection layer ``R_conv = R_BH - R_TG`` (Eq. 5), what the fluid
films add to the local multipole resistance, and the tube and grout ``R_b* - R_conv``.  The
paper uses the local ``R_BH`` throughout; here the tube and grout also carry the increase from
``R_b`` to ``R_b*``, so the layers add to ``R_b*``.

The borehole and convective resistances come from a
:class:`~pygsts.resistance.ResistanceModel`, selected with ``resistance``:

- ``"multipole"`` (default) -- the multipole method (Claesson & Hellström 2011) and
  the convection correlations of :mod:`pygsts.fluid`, :mod:`pygsts.resistance.multipole`.
- ``"bhresist"`` -- the ``bhresist`` package, for single U-tubes, parallel double U-tubes
  and coaxial exchangers; series double U-tubes fall back to multipole with a
  :class:`~pygsts.resistance.ResistanceWarning`.
- any :class:`~pygsts.resistance.ResistanceModel` instance, e.g. one a simulation already
  holds for its per-step resistance.

References
----------
Brussieux, Y. and Bernier, M. (2018). A hybrid model for generating short-time g-functions.
IGSHPA Research Conference Proceedings, Stockholm, Sweden: 48-57.

Carslaw, H. S. and Jaeger, J. C. (1959). Conduction of Heat in Solids, 2nd ed. Oxford
University Press.

Eskilson, P. (1987). Thermal analysis of heat extraction boreholes. PhD thesis, University
of Lund.

Claesson, J. and Hellstrom, G. (2011). Multipole method to calculate borehole thermal
resistances in a borehole heat exchanger. HVAC&R Research 17(6): 895-911.

Hellstrom, G. (1991). Ground heat storage: thermal analyses of duct storage systems. I.
Theory. PhD thesis, University of Lund.

Javed, S. and Claesson, J. (2011). New analytical and numerical solutions for the short-term
analysis of vertical ground heat exchangers. ASHRAE Transactions 117(1): 3-12.

Mitchell, M. S. (2019). An enhanced vertical ground heat exchanger model for whole building
energy simulation. PhD thesis, Oklahoma State University.

Patankar, S. V. (1991). Computation of Conduction and Duct Flow Heat Transfer. Innovative
Research.

Xu, X. (2007). Simulation and optimal control of hybrid ground source heat pump systems.
PhD thesis, Oklahoma State University.

Xu, X. and Spitler, J. D. (2006). Modeling of vertical ground loop heat exchangers with
variable convective resistance and thermal mass of the fluid. Proc. 10th International
Conference on Thermal Energy Storage (EcoStock), Pomona, NJ.

Yavuzturk, C. (1999). Modeling of vertical ground loop heat exchangers for ground source
heat pump systems. PhD thesis, Oklahoma State University.

Yavuzturk, C. and Spitler, J. D. (1999). A short time step response factor model for
vertical ground loop heat exchangers. ASHRAE Transactions 105(2): 475-485.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi, sqrt
from numbers import Integral, Real

import numpy as np
from bhtypes import Coaxial, DoubleUTube, SingleUTube
from scipy.linalg.lapack import dgtsv
from scipy.special import ive, kve

from .. import inversion
from ..base import STSMethod
from ..gfunction import claesson_javed_times
from ..resistance import SOURCES, ResistanceModel, resistance_model

__all__ = ["FiniteVolume", "Laplace"]  # the solvers; everything else is internal

TWO_PI = 2.0 * pi

# Xu & Spitler (2006), "Geometry and gridding procedure" and Eqs. (2)-(6)
R_FAR_FIELD = 10.0  # far-field radius, from the borehole axis [m]
N_FLUID, N_CONVECTION, N_TUBE, N_GROUT, N_SOIL = 3, 1, 4, 27, 500  # the finite volumes' defaults
CELLS = (N_FLUID, N_CONVECTION, N_TUBE, N_GROUT, N_SOIL)
K_FLUID = 200.0  # fluid conductivity [W/m/K]: "a high value", lumped fluid temperature
RHO_CP_CONVECTION = 1.0  # convection layer heat capacity [J/m^3/K]: "a near-zero value"

# Xu (2007), Table 4.3: the time step of the model's validation
TIME_STEP = 60.0  # [s]
# Yavuzturk & Spitler (1999): the short-time-step g-function covers times up to 200 h
SHORT_TIME_STEP_RANGE = 200.0 * 3600.0  # [s]
# pygsts' extension: also run to Fo = alpha_s t / r_b^2 = 200, past the crossover with the
# long-time g-function (Fo ~ 50-180 for grouts from 0.8 to 2.5 W/m.K)
CROSSOVER_FOURIER = 200.0
HEAT_FLUX = 1.0  # [W/m]; the g-function is linear in it
#: the responses the model returns: the fluid's, less R_b* (Yavuzturk & Spitler 1999), or the
#: borehole wall's (Mitchell 2019)
RESPONSES = ("fluid", "borehole_wall")
INITIAL_TEMPERATURE = 20.0  # [C]; only differences enter the g-function


@dataclass(frozen=True)
class _RadialFVInputs:
    """The equivalent single-pipe problem fed to :func:`_radial_fv`.

    Every configuration (single / double U-tube, coaxial) reduces to exactly this
    set of inputs.  A frozen dataclass makes that contract explicit and checked at
    construction, rather than a loose dict unpacked with ``**`` -- a missing or
    mistyped field fails where it is built, not deep inside the FV core.
    """

    H: float  # borehole length [m]
    r_b: float  # borehole radius [m]
    soil_k: float  # soil thermal conductivity [W/m/K]
    soil_rho_cp: float  # soil volumetric heat capacity [J/m^3/K]
    grout_rho_cp: float  # grout volumetric heat capacity [J/m^3/K]
    rho_cp_pipe: float  # pipe-wall volumetric heat capacity [J/m^3/K]
    fluid_rho_cp: float  # fluid volumetric heat capacity [J/m^3/K]
    r_in_eq: float  # equivalent single-pipe inner radius [m]
    r_out_eq: float  # equivalent single-pipe outer radius [m]
    R_b_eff: float  # effective borehole thermal resistance [m.K/W]
    R_conv: float  # convection-layer resistance, R_BH - R_TG (Eq. 5) [m.K/W]
    fluid_factor: float = 1.0  # multiplier on the fluid's heat capacity (Xu & Spitler 2006)


def _equivalent_pipe_radii(pipe) -> tuple[float, float]:
    """``(r_in, r_out)`` [m] of one leg of the U-tube that stands in for ``pipe`` in the radial grid.

    The grid's tube layer has outer radius ``sqrt(2) r_out`` (two legs).  A single U-tube is its
    own equivalent, as in Xu & Spitler (2006): the real radii and wall thickness.  Double U-tubes
    and coaxial exchangers are pygsts' extension of the model: a two-leg equivalent keeping the
    real total fluid and pipe-wall cross-sections, so its wall is not the real wall thickness.
    """
    if isinstance(pipe, SingleUTube):
        return pipe.tube.inner_radius_m, pipe.tube.outer_radius_m
    if isinstance(pipe, DoubleUTube):
        area_fluid = 4.0 * pi * pipe.tube.inner_radius_m**2
        area_pipe = 4.0 * pi * pipe.tube.outer_radius_m**2 - area_fluid
    elif isinstance(pipe, Coaxial):
        r_ci, r_co = pipe.center.inner_radius_m, pipe.center.outer_radius_m
        r_oi, r_oo = pipe.outer.inner_radius_m, pipe.outer.outer_radius_m
        area_fluid = pi * (r_ci**2 + r_oi**2 - r_co**2)
        area_pipe = pi * (r_co**2 - r_ci**2 + r_oo**2 - r_oi**2)
    else:
        raise TypeError(f"unsupported pipe geometry {type(pipe).__name__}")
    return sqrt(area_fluid / (2.0 * pi)), sqrt((area_fluid + area_pipe) / (2.0 * pi))


def _regions(inp: _RadialFVInputs, cells=CELLS):
    """The paper's regions, innermost first: ``(inner radius, outer radius, cells, k, rho c)``.

    Radii [m], cell count of the finite-volume grid (``cells``: fluid, convection, tube, grout,
    soil), conductivity [W/m/K] and volumetric heat capacity [J/m^3/K].  Both solvers use
    exactly these radii and properties; only the finite volumes use the cell counts.
    """
    n_fluid, n_convection, n_tube, n_grout, n_soil = cells
    # Geometry, "Geometry and gridding procedure": the tube layer keeps the equivalent pipe's wall
    wall = inp.r_out_eq - inp.r_in_eq
    r_out_tube = sqrt(2.0) * inp.r_out_eq
    r_in_tube = r_out_tube - wall
    r_in_convection = r_in_tube - wall / 4.0
    r_fluid = r_in_convection - 3.0 / 4.0 * wall

    # Equivalent properties
    # Eq. (2): the fluid annulus holds the thermal mass of the fluid in both legs
    rho_cp_fluid = inp.fluid_factor * 2.0 * inp.r_in_eq**2 * inp.fluid_rho_cp / (r_in_convection**2 - r_fluid**2)
    # Eq. (6): the convection layer carries the convective resistance
    k_convection = log(r_in_tube / r_in_convection) / (TWO_PI * inp.R_conv)
    # Eqs. (3), (5): tube and grout share one conductivity, carrying R_b* less the convective resistance
    k_tube_grout = log(inp.r_b / r_in_tube) / (TWO_PI * (inp.R_b_eff - inp.R_conv))

    return (
        (r_fluid, r_in_convection, n_fluid, K_FLUID, rho_cp_fluid),
        (r_in_convection, r_in_tube, n_convection, k_convection, RHO_CP_CONVECTION),
        (r_in_tube, r_out_tube, n_tube, k_tube_grout, inp.rho_cp_pipe),
        (r_out_tube, inp.r_b, n_grout, k_tube_grout, inp.grout_rho_cp),
        (inp.r_b, R_FAR_FIELD, n_soil, inp.soil_k, inp.soil_rho_cp),
    )


def _radial_grid(inp: _RadialFVInputs, cells=CELLS):
    """The paper's grid, with ``cells`` per region: one entry per cell, innermost first.

    Returns ``(r_in, r_center, r_out, k, rho_cp)``: cell faces and center radius [m],
    conductivity [W/m/K] and volumetric heat capacity [J/m^3/K].
    """
    r_in, r_out, k, rho_cp = [], [], [], []
    for inner, outer, n, k_region, rho_cp_region in _regions(inp, cells):
        faces = inner + (outer - inner) / n * np.arange(n + 1)
        r_in.append(faces[:-1])
        r_out.append(faces[1:])
        k.append(np.full(n, k_region))
        rho_cp.append(np.full(n, rho_cp_region))
    r_in, r_out, k, rho_cp = (np.concatenate(a) for a in (r_in, r_out, k, rho_cp))
    return r_in, 0.5 * (r_in + r_out), r_out, k, rho_cp


def integration_end(r_b: float, soil_alpha: float) -> float:
    """The end of the integration [s]: the later of 200 h and ``Fo = alpha t / r_b^2 = 200``.

    200 h is Yavuzturk & Spitler's (1999) short-time-step range; ``Fo = 200`` is pygsts'
    extension, past the crossover with the long-time g-function.
    """
    return max(SHORT_TIME_STEP_RANGE, CROSSOVER_FOURIER * r_b**2 / soil_alpha)


def _shell(Z_outer, s, r1, r2, k, rho_cp):
    """Input impedance ``T/Q`` at the inner face ``r1`` of a cylindrical shell ``r1 < r2``, and
    the temperature ratio ``T(r2)/T(r1)`` across it.

    ``Z_outer`` is the impedance seen at ``r2``; ``Q`` is the radial heat flow per unit length.
    Inside the shell ``T = A I0(q r) + B K0(q r)``, ``q = sqrt(s rho_cp / k)`` (Carslaw & Jaeger
    1959, Sec. 13.3); ``A`` and ``B`` follow from ``Z_outer``.  Written with the exponentially
    scaled Bessel functions (``ive``, ``kve``), ``T(r) = B e^(-q r) [E(r) ive0(q r) + kve0(q r)]``
    with ``E(r1) = E(r2) exp(-(r2 - r1)(q + Re q))``.  With ``Re q >= 0`` the only exponentials
    left, that one and ``exp(-q (r2 - r1))`` in the ratio, decay, so this is stable at every ``s``.
    """
    q = np.sqrt(s * rho_cp / k)
    x1, x2 = q * r1, q * r2
    c2 = TWO_PI * k * r2 * q * Z_outer
    eps2 = (c2 * kve(1, x2) - kve(0, x2)) / (ive(0, x2) + c2 * ive(1, x2))
    eps1 = np.exp(-(r2 - r1) * (q + q.real)) * eps2
    inner = eps1 * ive(0, x1) + kve(0, x1)
    impedance = inner / (TWO_PI * k * r1 * q * (kve(1, x1) - eps1 * ive(1, x1)))
    ratio = np.exp(-(x2 - x1)) * (eps2 * ive(0, x2) + kve(0, x2)) / inner
    return impedance, ratio


def _shell_impedance(Z_outer, s, r1, r2, k, rho_cp):
    """Input impedance ``T/Q`` at the inner face ``r1`` of a cylindrical shell ``r1 < r2`` (:func:`_shell`)."""
    return _shell(Z_outer, s, r1, r2, k, rho_cp)[0]


def _fluid_impedance(s, inp: _RadialFVInputs):
    """``Z(s) = T_fluid / Q`` for heat entering the fluid: the regions' shells chained inwards.

    Every region, the fluid annulus included (its 200 W/m/K and equivalent heat capacity), is a
    shell, exactly as in the finite-volume grid.  The far field (``R_FAR_FIELD``) is held at the
    initial temperature, ``Z = 0`` there; the fluid temperature is taken at the fluid annulus'
    inner face, where the heat enters.
    """
    return _impedances(s, inp)[0]


def _wall_impedance(s, inp: _RadialFVInputs):
    """``Z_w(s) = T_wall / Q`` for heat entering the fluid: the borehole-wall temperature.

    The fluid impedance times the temperature ratio ``T(r2)/T(r1)`` of every shell inside the
    borehole, from the fluid annulus' inner face out to the wall (Mitchell 2019, Sec. 3.3.5).
    """
    return _impedances(s, inp)[1]


def _impedances(s, inp: _RadialFVInputs):
    """``(Z_fluid, Z_wall)``: the shells chained from the far field inwards (:func:`_fluid_impedance`)."""
    s = np.asarray(s, dtype=complex)
    Z = np.zeros_like(s)
    to_wall = np.ones_like(s)
    for inner, outer, _cells, k, rho_cp in reversed(_regions(inp)):
        Z, ratio = _shell(Z, s, inner, outer, k, rho_cp)
        if outer <= inp.r_b:  # inside the borehole
            to_wall *= ratio
    return Z, Z * to_wall


def _radial_laplace(inp: _RadialFVInputs, t, method: str = "rational", response: str = "fluid"):
    """The STS g-function at times ``t`` [s], solving the regions exactly in the Laplace domain.

    ``method`` selects the inversion of ``Z(s)/s``: ``"rational"`` (AAA fit; the default) or
    ``"talbot"`` (fixed Talbot, one contour per time; an independent check).  ``response`` is
    ``"fluid"`` (``R_b*`` subtracted) or ``"borehole_wall"`` (the wall's own response).
    """
    t = np.asarray(t, dtype=float)
    impedance = _fluid_impedance if _check_response(response) == "fluid" else _wall_impedance
    if method == "rational":
        rise = inversion.rational(lambda s: impedance(s, inp), t)
    elif method == "talbot":
        rise = np.array([inversion.talbot(lambda s: impedance(s, inp) / s, ti) for ti in t])
    else:
        raise ValueError(f"inversion method must be 'rational' or 'talbot', got {method!r}")
    return _g(np.real(rise), inp, response)


def _check_response(response):
    if response not in RESPONSES:
        raise ValueError(f"response must be one of {RESPONSES}, got {response!r}")
    return response


def _g(temperature_rise, inp: _RadialFVInputs, response: str):
    """The g-function from a temperature rise under ``HEAT_FLUX``: less ``R_b*`` for the fluid."""
    resistance = inp.R_b_eff if response == "fluid" else 0.0
    return TWO_PI * inp.soil_k * (temperature_rise / HEAT_FLUX - resistance)


def _radial_fv(
    inp: _RadialFVInputs,
    time_step: float = TIME_STEP,
    final_time: float | None = None,
    response: str = "fluid",
    cells=CELLS,
):
    """The 1-D radial finite-volume STS g-function on an equivalent single pipe.

    Returns ``(lntts, g)`` at the end of every time step, ``t = n dt``, up to the last step
    not past ``final_time`` (default: ``max(200 h, Fo = 200)``, see :func:`integration_end`), with
    ``g = 2 pi k_s [(T_fluid - T_0)/q - R_b*]`` for ``response="fluid"`` and
    ``g = 2 pi k_s (T_wall - T_0)/q`` for ``response="borehole_wall"``.  ``time_step``,
    ``final_time`` and ``cells`` (fluid, convection, tube, grout, soil) default to the
    literature values; other values are for convergence studies.
    """
    _check_response(response)
    soil_alpha = inp.soil_k / inp.soil_rho_cp
    t_s = inp.H**2 / (9.0 * soil_alpha)
    if final_time is None:
        final_time = integration_end(inp.r_b, soil_alpha)
    n_steps = max(1, int(np.floor(final_time / time_step + 1e-9)))
    wall = sum(cells[:4]) - 1  # the last grout cell; the wall is its outer face
    fluid_rise, wall_rise = _march(_radial_grid(inp, cells), n_steps, time_step, wall)
    g = _g(fluid_rise if response == "fluid" else wall_rise, inp, response)
    time = time_step * np.arange(1, n_steps + 1)
    return np.log(time / t_s), g


def _march(grid, n_steps, time_step, wall):
    """Fluid and borehole-wall temperature rises after each of ``n_steps`` steps, for a grid
    from :func:`_radial_grid` whose last grout cell is ``wall``.

    A heat flux ``HEAT_FLUX`` enters the innermost (fluid) cell; the outermost cell is
    held at the initial temperature.  Each step is backward Euler, solved as one
    tridiagonal system.  The wall is the face between the last grout cell and the first soil
    cell; its temperature is the two cell temperatures weighted by the half-cell conductances
    on either side, the ones that couple the two cells.
    """
    r_in, r_center, r_out, k, rho_cp = grid
    n_cells = r_in.size

    # Conductance between neighbouring cell centers [W/m/K]: half-cell resistances in series
    outer_half = np.log(r_out[:-1] / r_center[:-1]) / (TWO_PI * k[:-1])
    inner_half = np.log(r_center[1:] / r_in[1:]) / (TWO_PI * k[1:])
    conductance = 1.0 / (outer_half + inner_half)
    grout_weight = (1.0 / outer_half[wall]) / (1.0 / outer_half[wall] + 1.0 / inner_half[wall])
    capacity = rho_cp * pi * (r_out**2 - r_in**2) / time_step  # [W/m/K]

    # Backward Euler: (C + a_w + a_e) T_i - a_w T_(i-1) - a_e T_(i+1) = C T_i^old (+ q in cell 0)
    lower = np.zeros(n_cells - 1)
    diagonal = np.ones(n_cells)
    upper = np.zeros(n_cells - 1)
    interior = slice(0, n_cells - 1)  # every cell but the fixed-temperature far field
    a_west = np.concatenate(([0.0], conductance[:-1]))
    a_east = conductance
    diagonal[interior] = capacity[interior] + a_west + a_east
    upper[:] = -a_east
    lower[: n_cells - 2] = -a_west[1:]
    # last row: T_far = T_0 (lower[-1] = 0, diagonal[-1] = 1)

    temperature = np.full(n_cells, INITIAL_TEMPERATURE)
    fluid_rise = np.empty(n_steps)
    wall_rise = np.empty(n_steps)
    rhs = np.empty(n_cells)
    for step in range(n_steps):
        rhs[interior] = capacity[interior] * temperature[interior]
        rhs[0] += HEAT_FLUX
        rhs[-1] = INITIAL_TEMPERATURE
        temperature = dgtsv(lower, diagonal, upper, rhs)[3]
        fluid_rise[step] = temperature[0] - INITIAL_TEMPERATURE
        wall_temperature = grout_weight * temperature[wall] + (1.0 - grout_weight) * temperature[wall + 1]
        wall_rise[step] = wall_temperature - INITIAL_TEMPERATURE
    return fluid_rise, wall_rise


@dataclass(frozen=True, eq=False)
class Laplace:
    """Solve exactly, in the Laplace domain, at the times ``lntts``.

    ``lntts`` : array_like, optional
        Non-dimensional log-times ``ln(t / t_s)``, ``t_s = H^2/(9 alpha_soil)``, at which to
        evaluate ``g``, up to the model's end (:func:`pygsts.sts_end_time`).  Default: Claesson
        & Javed's (2012) geometrically expanding grid from 60 s to the model's end, the start
        of a load-aggregation grid with 1-minute steps (pygfunction's
        ``ClaessonJaved(60, t_max)``).
    """

    lntts: object = None

    def __post_init__(self):
        if self.lntts is not None:
            lntts = np.asarray(self.lntts, dtype=float)
            if lntts.ndim != 1:
                raise ValueError(f"lntts must be a 1-D array of log-times, got shape {lntts.shape}")
            object.__setattr__(self, "lntts", lntts)


@dataclass(frozen=True)
class FiniteVolume:
    """Solve by the paper's fully implicit finite volumes, returning every step.

    ``time_step_s`` : float
        The step [s].  Default: the paper's 60 s (Xu 2007, Table 4.3); GHEDesigner uses 120 s.
    ``final_time_s`` : float, optional
        Where to stop [s]: the result runs to the last step not past it, so no time is past
        the model's end.  At least one step, and not past the model's end
        (:func:`pygsts.sts_end_time`), the default.
    ``fluid_cells``, ``convection_cells``, ``tube_cells``, ``grout_cells``, ``soil_cells`` : int
        The radial grid: cells in each region, evenly spaced in radius.  Default: the paper's
        3, 1, 4, 27 and 500 (Xu & Spitler 2006, "Geometry and gridding procedure").
    """

    time_step_s: float = TIME_STEP
    final_time_s: float | None = None
    fluid_cells: int = N_FLUID
    convection_cells: int = N_CONVECTION
    tube_cells: int = N_TUBE
    grout_cells: int = N_GROUT
    soil_cells: int = N_SOIL

    @property
    def cells(self) -> tuple[int, int, int, int, int]:
        """Cells per region, innermost first: fluid, convection, tube, grout, soil."""
        return (self.fluid_cells, self.convection_cells, self.tube_cells, self.grout_cells, self.soil_cells)

    def __post_init__(self):
        for name in ("time_step_s", "final_time_s"):
            value = getattr(self, name)
            if value is None and name == "final_time_s":
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a number of seconds, got {type(value).__name__}")
            object.__setattr__(self, name, float(value))
        if not self.time_step_s > 0:
            raise ValueError(f"time_step_s must be positive, got {self.time_step_s!r}")
        if self.final_time_s is not None and not self.final_time_s >= self.time_step_s:
            raise ValueError(
                f"final_time_s must be at least time_step_s ({self.time_step_s:g} s), got {self.final_time_s!r}"
            )
        for name in ("fluid_cells", "convection_cells", "tube_cells", "grout_cells", "soil_cells"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a whole number of cells, at least 1, got {value!r}")
            object.__setattr__(self, name, int(value))


class XuSpitler(STSMethod):
    """Xu & Spitler's (2006) layered radial model of the borehole: see the module docstring.

    Internal: use it through :func:`pygsts.sts_g_function`, choosing the method with
    :class:`Laplace` or :class:`FiniteVolume`.  The borehole, fluid, flow and fluid temperature
    are as for :func:`pygsts.sts_g_function`.

    Parameters
    ----------
    resistance : {'multipole', 'bhresist'} or ResistanceModel
        Source of the borehole and convective resistances.
    fluid_factor : float
        Multiplier on the fluid's heat capacity, for fluid outside the borehole (Xu & Spitler
        2006); 1 (default) is the borehole's own fluid.
    method : Laplace or FiniteVolume, optional
        How the model is solved, with that solver's own settings.  Default:
        ``Laplace()``.
    response : {'fluid', 'borehole_wall'}
        The fluid's response less ``R_b*`` (default), or the borehole wall's (Mitchell 2019).

    The model covers times up to the later of 200 h and ``Fo = 200`` (:meth:`range_end`);
    :meth:`g_function` refuses times past it with either solver.
    """

    SUPPORTED_GEOMETRIES = (SingleUTube, DoubleUTube, Coaxial)

    def __init__(
        self,
        bhe,
        fluid,
        m_flow,
        *,
        fluid_temperature_c,
        resistance="multipole",
        fluid_factor=1.0,
        method=None,
        response="fluid",
    ):
        super().__init__(bhe, fluid, m_flow, fluid_temperature_c=fluid_temperature_c)
        self.response = _check_response(response)
        method = Laplace() if method is None else method
        if not isinstance(method, (Laplace, FiniteVolume)):
            raise TypeError(f"method must be xu_spitler.Laplace(...) or xu_spitler.FiniteVolume(...), got {method!r}")
        self.method = method
        if not fluid_factor > 0:
            raise ValueError(f"fluid_factor must be positive, got {fluid_factor!r}")
        self.fluid_factor = float(fluid_factor)
        if isinstance(resistance, str):
            if resistance not in SOURCES:
                raise ValueError(f"resistance must be one of {SOURCES} or a ResistanceModel, got {resistance!r}")
            resistance = resistance_model(self.bhe, self.fluid, source=resistance)
        elif not isinstance(resistance, ResistanceModel):
            raise TypeError(
                f"resistance must be one of {SOURCES} or a ResistanceModel, got {type(resistance).__name__}"
            )
        self.resistance = resistance

    @classmethod
    def range_end(cls, bhe) -> float:
        """The end of the model's range [s]: the later of 200 h and ``Fo = 200`` (:func:`integration_end`)."""
        return integration_end(bhe.borehole.radius_m, bhe.soil.thermal_diffusivity_m2_per_s)

    def g_function(self):
        """The g-function ``(lntts, g)`` on the solver's times.

        ``Laplace``: exactly, at its ``lntts`` (default: the Claesson & Javed grid).
        ``FiniteVolume``: at the end of every step, up to the last step not past its
        ``final_time_s``.  Raises ``ValueError`` for times past the model's end, the later
        of 200 h (Yavuzturk & Spitler 1999) and ``Fo = alpha t/r_b^2 = 200``.
        """
        inputs = self.fv_inputs()
        end = self.end_time
        if isinstance(self.method, FiniteVolume):
            final = end if self.method.final_time_s is None else self.method.final_time_s
            if final > end:
                raise ValueError(
                    f"final_time_s {final:g} s is past the model's end, {end:g} s (the later of 200 h, "
                    "Yavuzturk & Spitler 1999, and Fo = alpha t/r_b^2 = 200)."
                )
            return _radial_fv(inputs, self.method.time_step_s, final, self.response, self.method.cells)
        lntts = self.method.lntts
        if lntts is None:
            lntts = np.log(claesson_javed_times(TIME_STEP, end) / self.t_s)
        hi = np.log(end / self.t_s)
        if lntts.size and lntts.max() > hi + 1e-9:
            raise ValueError(
                f"Xu & Spitler covers ln(t/t_s) up to {hi:.3f} (the later of 200 h, Yavuzturk & Spitler "
                f"1999, and Fo = alpha t/r_b^2 = 200); got up to {lntts.max():.3f}.  Cut the times at "
                "pygsts.sts_end_time(bhe)."
            )
        g = _radial_laplace(inputs, self.t_s * np.exp(lntts), response=self.response) if lntts.size else np.empty(0)
        return lntts, g

    def fv_inputs(self) -> _RadialFVInputs:
        """The equivalent single-pipe problem for this borehole, at the fluid's temperature.

        Coaxial exchangers are flow-direction-agnostic here: the effective borehole
        resistance is invariant under flow reversal (CXA vs CXB).
        """
        pipe, fluid = self.pipe, self.fluid
        r_in_eq, r_out_eq = _equivalent_pipe_radii(pipe)
        temperature = fluid.T_C
        return _RadialFVInputs(
            H=self.borehole.length_m,
            r_b=self.borehole.radius_m,
            soil_k=self.soil.thermal_conductivity_w_per_m_k,
            soil_rho_cp=self.soil.volumetric_heat_capacity_j_per_m3_k,
            grout_rho_cp=self.grout.volumetric_heat_capacity_j_per_m3_k,
            rho_cp_pipe=(
                pipe.outer.volumetric_heat_capacity_j_per_m3_k
                if isinstance(pipe, Coaxial)
                else pipe.tube.volumetric_heat_capacity_j_per_m3_k
            ),
            fluid_rho_cp=fluid.rhoCp,
            r_in_eq=r_in_eq,
            r_out_eq=r_out_eq,
            R_b_eff=self.resistance.effective(self.m_flow, temperature),
            R_conv=self.resistance.convective(self.m_flow, temperature),
            fluid_factor=self.fluid_factor,
        )
