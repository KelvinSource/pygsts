"""The Xu & Spitler (2006) model checked against its own equations and an exact solution.

- **Grid** (Xu & Spitler 2006, Eqs. 2-6): the equivalent properties make the conduction
  resistance between the fluid and the borehole wall equal ``R_b*``, and the fluid annulus
  hold the fluid's thermal mass.
- **Exact solution**: with no thermal mass inside the borehole, a constant heat rate at the
  wall is the cylindrical heat source (Carslaw & Jaeger; Lamarche & Beauchamp 2007, Eq. 7),
  and the g-function must reproduce it.  With real thermal mass the response is delayed and
  converges to it (Yavuzturk & Spitler 1999; Xu & Spitler 2006).
- **Time integration**: fully implicit, so first order (Yavuzturk 1999, Sec. 4.6.2): the
  error falls with the step and is largest at the start.
- **Laplace solver**: the same regions solved exactly.  Its two inversions (AAA rational,
  fixed Talbot) agree; the finite-volume model converges to it as its time step shrinks, at
  first order; with no thermal mass it is the cylindrical heat source; ``Z(s) -> Z(0)``, the
  regions' steady resistances in series.
- **Fluid factor** (Xu & Spitler 2006): more fluid thermal mass slows the early response only.
- **Range**: one value per 1-minute step (Xu 2007) up to ``max(200 h, Fo = 200)`` (Yavuzturk &
  Spitler 1999; Fo = 200 is pygsts' extension, past the crossover with the line source).
"""

import dataclasses
from math import log, pi

import numpy as np
import pytest
from bhtypes import Borehole, BoreholeHeatExchanger, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
from scipy.integrate import quad
from scipy.special import j1, y1
from scp.water import Water

from pygsts import sts_g_function
from pygsts.methods.xu_spitler import (
    N_FLUID,
    SHORT_TIME_STEP_RANGE,
    TIME_STEP,
    XuSpitler,
    _fluid_impedance,
    _radial_fv,
    _radial_grid,
    _radial_laplace,
    integration_end,
)

BOREHOLE = Borehole(100.0, 0.15)
GROUT = Grout(1.5, 3.9e6)
SOIL = Soil(2.0, 2.5e6)
M_FLOW = 0.5  # kg/s, turbulent
PIPES = {
    "single_u": SingleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.032),
    "double_u": DoubleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.0266, inlets="adjacent", flow="parallel"),
    "coaxial": Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6)),
}


def _method(pipe="single_u", **options):
    return XuSpitler(
        BoreholeHeatExchanger(BOREHOLE, PIPES[pipe], GROUT, SOIL), Water(), M_FLOW, fluid_temperature_c=20.0, **options
    )


def _hours(inputs, lntts):
    alpha = inputs.soil_k / inputs.soil_rho_cp
    return np.exp(lntts) * inputs.H**2 / (9.0 * alpha) / 3600.0


def cylindrical_heat_source(fourier):
    """g of a constant heat rate at the wall of an empty cylinder in an infinite medium.

    Lamarche & Beauchamp (2007, Eq. 7) at the wall, ``r = r_b``, after Carslaw & Jaeger.  The
    Wronskian ``J_1 Y_0 - J_0 Y_1 = 2/(pi beta)`` makes the integrand smooth:
    ``g = 2 pi (2/pi^3) int (1 - exp(-beta^2 Fo)) / (beta^3 (J_1^2 + Y_1^2)) d beta``.
    """

    def integrand(u):  # beta = e^u
        beta = np.exp(u)
        return (1.0 - np.exp(-(beta**2) * fourier)) / (beta**2 * (j1(beta) ** 2 + y1(beta) ** 2))

    value, _ = quad(integrand, -30.0, 10.0, limit=500)
    return 2.0 * pi * 2.0 / pi**3 * value


def _cylinder_source_at(inputs, lntts):
    alpha = inputs.soil_k / inputs.soil_rho_cp
    seconds = _hours(inputs, lntts) * 3600.0
    return np.array([cylindrical_heat_source(alpha * t / inputs.r_b**2) for t in seconds])


# --- grid ----------------------------------------------------------------------------------


@pytest.mark.parametrize("pipe", list(PIPES))
def test_grid_resistance_is_the_borehole_resistance(pipe):
    """Eqs. 3, 5, 6: from the fluid cells to the borehole wall, the cells add up to R_b*."""
    inputs = _method(pipe).fv_inputs()
    r_in, _, r_out, k, _ = _radial_grid(inputs)
    resistance = np.log(r_out / r_in) / (2 * pi * k)
    inside = r_out <= inputs.r_b * (1 + 1e-12)
    assert resistance[N_FLUID:][inside[N_FLUID:]].sum() == pytest.approx(inputs.R_b_eff, rel=1e-12)
    assert resistance[:N_FLUID].sum() < 1e-3 * inputs.R_b_eff  # the fluid itself: "a high conductivity"
    assert r_out[inside][-1] == pytest.approx(inputs.r_b, rel=1e-12)


@pytest.mark.parametrize("fluid_factor", [1.0, 2.0])
def test_fluid_cells_hold_the_fluid_thermal_mass(fluid_factor):
    """Eq. 2: the fluid annulus holds the fluid of both legs, times the fluid factor."""
    inputs = _method(fluid_factor=fluid_factor).fv_inputs()
    r_in, _, r_out, _, rho_cp = _radial_grid(inputs)
    capacity = np.sum(rho_cp[:N_FLUID] * pi * (r_out[:N_FLUID] ** 2 - r_in[:N_FLUID] ** 2))
    assert capacity == pytest.approx(fluid_factor * 2 * pi * inputs.r_in_eq**2 * inputs.fluid_rho_cp, rel=1e-12)


def test_far_field_and_cell_counts():
    """The paper's grid: 3 fluid, 1 convection, 4 tube, 27 grout and 500 soil cells to 10 m."""
    inputs = _method().fv_inputs()
    r_in, _, r_out, _, _ = _radial_grid(inputs)
    assert r_in.size == 3 + 1 + 4 + 27 + 500
    assert r_out[-1] == pytest.approx(10.0)
    assert r_out[7] == pytest.approx(np.sqrt(2) * inputs.r_out_eq)  # outer tube radius
    np.testing.assert_allclose(r_in[1:], r_out[:-1])  # contiguous


# --- exact solution ------------------------------------------------------------------------


def test_massless_borehole_is_the_cylindrical_heat_source():
    """Without thermal mass inside the borehole, the model is the cylindrical heat source."""
    inputs = dataclasses.replace(_method().fv_inputs(), grout_rho_cp=1.0, rho_cp_pipe=1.0, fluid_rho_cp=1.0)
    lntts, g = _radial_fv(inputs)
    hours = _hours(inputs, lntts)
    pick = np.searchsorted(hours, [1.0, 3.0, 10.0, 50.0, 200.0])
    np.testing.assert_allclose(g[pick], _cylinder_source_at(inputs, lntts[pick]), rtol=0, atol=2e-3)


@pytest.mark.parametrize("pipe", list(PIPES))
def test_thermal_mass_delays_the_response_then_vanishes(pipe):
    """The borehole's thermal mass lowers the early g-function; the gap closes with time."""
    inputs = _method(pipe).fv_inputs()
    lntts, g = _radial_fv(inputs)
    hours = _hours(inputs, lntts)
    pick = np.searchsorted(hours, [0.5, 3.0, 10.0, 50.0, 200.0])
    gap = _cylinder_source_at(inputs, lntts[pick]) - g[pick]
    assert np.all(gap > 0)
    assert np.all(np.diff(gap) < 0)
    assert gap[-1] < 0.05


# --- time integration ----------------------------------------------------------------------


def test_time_step_error_shrinks_with_the_step():
    """First-order implicit: the error falls with the step and is largest near the beginning."""
    inputs = _method().fv_inputs()
    final = 24 * 3600.0
    reference = _radial_fv(inputs, time_step=15.0, final_time=final)
    errors = {}
    for step in (60.0, 180.0):
        lntts, g = _radial_fv(inputs, time_step=step, final_time=final)
        errors[step] = np.abs(g - np.interp(lntts, *reference))
    one_hour = {step: np.interp(3600.0, step * np.arange(1, e.size + 1), e) for step, e in errors.items()}
    assert one_hour[60.0] < one_hour[180.0]
    assert errors[60.0][-1] < one_hour[60.0]


def test_g_increases_monotonically():
    _, g = _method().native_branch()
    assert np.all(np.diff(g) > 0)


# --- fluid factor --------------------------------------------------------------------------


def test_fluid_factor_damps_the_early_response():
    _lntts, g1 = _radial_fv(_method().fv_inputs())
    _, g2 = _radial_fv(_method(fluid_factor=2.0).fv_inputs())
    assert np.all(g2 <= g1 + 1e-12)
    assert g1[29] - g2[29] > 0.05  # 30 min
    assert g1[-1] - g2[-1] < 0.5 * (g1[29] - g2[29])  # the difference fades


def test_fluid_factor_must_be_positive():
    with pytest.raises(ValueError, match="fluid_factor"):
        _method(fluid_factor=0.0)


def test_fluid_factor_is_an_xu_spitler_option():
    args = (BoreholeHeatExchanger(BOREHOLE, PIPES["single_u"], GROUT, SOIL), Water(), M_FLOW)
    g = sts_g_function(*args, lntts=np.array([-14.0, -12.0]), fluid_temperature_c=20.0, fluid_factor=2.0)
    assert np.all(np.isfinite(g))


# --- Laplace solver ------------------------------------------------------------------------


def _seconds(inputs, hours):
    return np.asarray(hours, float) * 3600.0


@pytest.mark.parametrize("pipe", list(PIPES))
def test_laplace_inversions_agree(pipe):
    """The AAA rational inversion and fixed Talbot, two independent inversions, agree."""
    inputs = _method(pipe).fv_inputs()
    t = np.geomspace(60.0, integration_end(inputs.r_b, inputs.soil_k / inputs.soil_rho_cp), 25)
    np.testing.assert_allclose(_radial_laplace(inputs, t), _radial_laplace(inputs, t, "talbot"), rtol=0, atol=1e-5)


def test_laplace_steady_value_is_the_regions_resistance_in_series():
    inputs = _method().fv_inputs()
    r_in, _, r_out, k, _ = _radial_grid(inputs)
    small_s = np.array([1e-12, 1e-11])
    series = np.sum(np.log(r_out / r_in) / (2 * pi * k))
    np.testing.assert_allclose(_fluid_impedance(small_s, inputs).real, series, rtol=1e-3)


def test_finite_volume_converges_to_the_laplace_solution():
    """Backward Euler is first order: a 4x smaller step cuts the gap about 4x, until the gap
    nears the radial grid's own (smaller) error."""
    inputs = _method().fv_inputs()
    day = 24 * 3600.0
    t = 60.0 * np.arange(1, 1441)  # every minute of the first day
    exact = _radial_laplace(inputs, t)
    gaps = []
    for step in (60.0, 15.0, 3.75):
        _, g = _radial_fv(inputs, time_step=step, final_time=day)
        every_minute = slice(int(60.0 / step) - 1, None, int(60.0 / step))
        gaps.append(np.max(np.abs(g[every_minute][: t.size] - exact)))
    assert gaps[0] < 0.02  # the paper's 1-minute step
    assert 3.0 < gaps[0] / gaps[1] < 5.0  # first order
    assert gaps[1] > gaps[2] and gaps[2] < 2e-3


def test_laplace_massless_borehole_is_the_cylindrical_heat_source():
    inputs = dataclasses.replace(_method().fv_inputs(), grout_rho_cp=1.0, rho_cp_pipe=1.0, fluid_rho_cp=1.0)
    t = _seconds(inputs, [1.0, 3.0, 10.0, 50.0, 200.0])
    alpha = inputs.soil_k / inputs.soil_rho_cp
    reference = [cylindrical_heat_source(alpha * ti / inputs.r_b**2) for ti in t]
    # as for the finite volume, within the fluid annulus' own small conduction resistance
    np.testing.assert_allclose(_radial_laplace(inputs, t), reference, rtol=0, atol=2e-3)


def test_solver_option():
    assert _method().solver == "laplace"
    lntts = np.log(np.array([3600.0, 36000.0]) / _method().t_s)
    np.testing.assert_allclose(
        _method(solver="finite_volume").g_function(lntts), _method().g_function(lntts), rtol=0, atol=5e-3
    )
    with pytest.raises(ValueError, match="solver must be one of"):
        _method(solver="explicit")


# --- range ---------------------------------------------------------------------------------


def test_native_branch_has_one_point_per_step_up_to_the_integration_end():
    method = _method()
    inputs = method.fv_inputs()
    lntts, g = method.native_branch()
    seconds = _hours(inputs, lntts) * 3600.0
    np.testing.assert_allclose(seconds, TIME_STEP * np.arange(1, lntts.size + 1), rtol=1e-12)
    end = integration_end(inputs.r_b, inputs.soil_k / inputs.soil_rho_cp)
    assert end <= seconds[-1] < end + TIME_STEP
    np.testing.assert_array_equal(_method(solver="finite_volume").g_function(lntts), g)


def test_integration_end_is_the_later_of_200_hours_and_fourier_200():
    assert integration_end(0.05, 1e-6) == SHORT_TIME_STEP_RANGE  # Fo = 200 at 139 h
    assert integration_end(0.075, 8e-7) == pytest.approx(200 * 0.075**2 / 8e-7)  # 391 h


@pytest.mark.parametrize("solver", ["laplace", "finite_volume"])
def test_refuses_times_outside_its_range(solver):
    method = _method(solver=solver)
    inputs = method.fv_inputs()
    end = np.log(integration_end(inputs.r_b, inputs.soil_k / inputs.soil_rho_cp) / method.t_s)
    first = np.log(TIME_STEP / method.t_s)
    method.g_function(np.array([first, end]))  # both ends are in range
    with pytest.raises(ValueError, match="200 h"):
        method.g_function(np.array([end + 0.1]))
    with pytest.raises(ValueError, match="first 60 s step"):
        method.g_function(np.array([first - 0.1]))


@pytest.mark.parametrize("solver", ["laplace", "finite_volume"])
def test_time_step_sets_the_finite_volume_step_and_the_start_of_the_range(solver):
    """GHEDesigner's 120 s step: the finite volumes march at it, and both solvers start there."""
    method = _method(solver=solver, time_step=120.0)
    inputs = method.fv_inputs()
    lntts, _ = method.native_branch()
    np.testing.assert_allclose(_hours(inputs, lntts) * 3600.0, 120.0 * np.arange(1, lntts.size + 1), rtol=1e-12)
    np.testing.assert_array_equal(lntts, _radial_fv(inputs, time_step=120.0)[0])
    first = np.log(120.0 / method.t_s)
    method.g_function(np.array([first]))
    with pytest.raises(ValueError, match="first 120 s step"):
        method.g_function(np.array([np.log(TIME_STEP / method.t_s)]))
    default_lntts, _ = sts_g_function(
        method.bhe, Water(), M_FLOW, fluid_temperature_c=20.0, solver=solver, time_step=120.0
    )
    assert default_lntts[0] == pytest.approx(first)


@pytest.mark.parametrize("solver", ["laplace", "finite_volume"])
def test_final_time_sets_the_end_of_the_range(solver):
    """GHEDesigner's end, 49 h here: the finite volumes stop at the first step reaching it, and
    both solvers end their range and default grid there."""
    final = 49.0 * 3600.0 + 30.0  # not a whole number of steps
    method = _method(solver=solver, time_step=120.0, final_time=final)
    inputs = method.fv_inputs()
    lntts, _ = method.native_branch()
    seconds = _hours(inputs, lntts) * 3600.0
    assert final <= seconds[-1] < final + 120.0
    end = np.log(final / method.t_s)
    method.g_function(np.array([end]))
    with pytest.raises(ValueError, match="final_time"):
        method.g_function(np.array([np.log(seconds[-1] / method.t_s) + 0.1]))
    default_lntts, _ = sts_g_function(
        method.bhe, Water(), M_FLOW, fluid_temperature_c=20.0, solver=solver, time_step=120.0, final_time=final
    )
    assert default_lntts[-1] <= end + 1e-12
    # the same early g as running to the default end: the march does not depend on where it stops
    _, full_g = _method(time_step=120.0).native_branch()
    np.testing.assert_array_equal(method.native_branch()[1], full_g[: lntts.size])


def test_final_time_must_be_at_least_one_step():
    with pytest.raises(ValueError, match="final_time must be at least time_step"):
        _method(time_step=120.0, final_time=60.0)


def test_sts_g_function_refuses_an_unknown_option():
    with pytest.raises(TypeError, match="time_stpe"):
        sts_g_function(_method().bhe, Water(), M_FLOW, fluid_temperature_c=20.0, time_stpe=120.0)


def test_time_step_must_be_positive():
    with pytest.raises(ValueError, match="time_step must be positive"):
        _method(time_step=0.0)


def test_cylinder_source_reference_reaches_the_line_source():
    """The reference itself: at long times the cylinder source approaches the line source."""
    fourier = 1e4
    line_source = 0.5 * (log(4 * fourier) - np.euler_gamma)  # 2 pi of Eq. 6's large-time limit
    assert cylindrical_heat_source(fourier) == pytest.approx(line_source, abs=1e-3)
