"""The borehole-wall response of the Xu & Spitler model (Mitchell 2019, Sec. 3.3.5).

``response="borehole_wall"`` reads the same model at the borehole wall, with no resistance
subtracted: ``g_bw = 2 pi k_s (T_wall - T_0)/q``.

- **Physics**: it starts at 0, since no heat has reached the wall, never goes negative, and
  meets the fluid g-function (which subtracts ``R_b*``) once the borehole interior is at
  steady state (Mitchell 2019; Brussieux & Bernier 2018 for the fluid's ``-2 pi k_s R_b*``).
- **Steady state**: ``Z_wall(0) = Z_fluid(0) - R_b*``, the soil's resistance alone.
- **Exact solution**: with no thermal mass inside the borehole, the wall carries the heat at
  once, so the wall response is the cylindrical heat source, like the fluid response.
- **Solvers**: the two Laplace inversions agree, and the finite volumes agree with the
  Laplace solution within their time-step error.
"""

import dataclasses
from math import pi

import numpy as np
import pytest
from bhtypes import Borehole, BoreholeHeatExchanger, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
from scipy.integrate import quad
from scipy.special import j1, y1
from scp.water import Water

from pygsts import sts_end_time, sts_g_function, xu_spitler
from pygsts.methods import xu_spitler as xu_spitler_module
from pygsts.methods.xu_spitler import (
    XuSpitler,
    _fluid_impedance,
    _radial_fv,
    _radial_laplace,
    _wall_impedance,
    integration_end,
)

BOREHOLE = Borehole(100.0, 0.15)
GROUT = Grout(1.5, 3.9e6)
SOIL = Soil(2.0, 2.5e6)
PIPES = {
    "single_u": SingleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.032),
    "double_u": DoubleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.0266, inlets="adjacent", flow="parallel"),
    "coaxial": Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6)),
}
FLOWS = [0.2, 1.0]  # kg/s
WALL = "borehole_wall"


def _bhe(pipe):
    return BoreholeHeatExchanger(BOREHOLE, PIPES[pipe], GROUT, SOIL)


def _inputs(pipe="single_u", m_flow=0.5):
    return XuSpitler(_bhe(pipe), Water(), m_flow, fluid_temperature_c=20.0).fv_inputs()


def _times(inputs, n=40):
    return np.geomspace(60.0, integration_end(inputs.r_b, inputs.soil_k / inputs.soil_rho_cp), n)


def _cylindrical_heat_source(fourier):
    """g of a constant heat rate at the wall of an empty cylinder (Lamarche & Beauchamp 2007, Eq. 7)."""

    def integrand(u):  # beta = e^u
        beta = np.exp(u)
        return (1.0 - np.exp(-(beta**2) * fourier)) / (beta**2 * (j1(beta) ** 2 + y1(beta) ** 2))

    value, _ = quad(integrand, -30.0, 10.0, limit=500)
    return 2.0 * pi * 2.0 / pi**3 * value


# --- physics -------------------------------------------------------------------------------


@pytest.mark.parametrize("m_flow", FLOWS)
@pytest.mark.parametrize("pipe", list(PIPES))
def test_wall_response_starts_at_zero_and_is_never_negative(pipe, m_flow):
    inputs = _inputs(pipe, m_flow)
    g_wall = _radial_laplace(inputs, _times(inputs), response=WALL)
    assert abs(g_wall[0]) < 1e-3  # at 1 minute no heat has reached the wall
    # within the inversion's accuracy (about 1e-7) while the wall is still at its initial temperature
    assert np.all(g_wall > -1e-6)
    assert np.all(np.diff(g_wall) > -1e-6)
    assert g_wall[-1] > 1.0


@pytest.mark.parametrize("m_flow", FLOWS)
@pytest.mark.parametrize("pipe", list(PIPES))
def test_wall_response_meets_the_fluid_response_by_the_end_of_the_range(pipe, m_flow):
    """The fluid response subtracts the steady R_b*; once the borehole is steady they coincide."""
    inputs = _inputs(pipe, m_flow)
    t = _times(inputs)
    g_fluid = _radial_laplace(inputs, t)
    g_wall = _radial_laplace(inputs, t, response=WALL)
    assert g_fluid[0] < 0  # the fluid response's non-physical start (Brussieux & Bernier 2018)
    # Late on, the wall can sit just below the fluid response: the fluid temperature is taken at the
    # fluid annulus' inner face, so the annulus' own small resistance (< 1e-3 R_b*) adds to R_b*.
    annulus = 2 * pi * inputs.soil_k * 1e-3 * inputs.R_b_eff
    assert np.all(g_wall > g_fluid - annulus)
    assert g_wall[-1] - g_fluid[-1] == pytest.approx(0.0, abs=3e-3)


@pytest.mark.parametrize("pipe", list(PIPES))
def test_fluid_response_tends_to_minus_two_pi_k_rb_where_the_wall_is_zero(pipe):
    inputs = _inputs(pipe)
    t = np.array([1e-3, 1e-2])
    g_fluid = _radial_laplace(inputs, t, "talbot")
    g_wall = _radial_laplace(inputs, t, "talbot", response=WALL)
    np.testing.assert_allclose(g_wall, 0.0, atol=1e-9)
    assert g_fluid[0] == pytest.approx(-2 * pi * inputs.soil_k * inputs.R_b_eff, rel=0.02)


def test_wall_steady_impedance_is_the_soil_resistance():
    """At s -> 0 the borehole's shells are pure resistances, so Z_wall(0) = Z_fluid(0) - R_b*."""
    inputs = _inputs()
    small_s = np.array([1e-12, 1e-11])
    np.testing.assert_allclose(
        _wall_impedance(small_s, inputs).real, _fluid_impedance(small_s, inputs).real - inputs.R_b_eff, rtol=1e-3
    )
    np.testing.assert_allclose(
        _wall_impedance(small_s, inputs).real, np.log(10.0 / inputs.r_b) / (2 * pi * inputs.soil_k), rtol=1e-3
    )


def test_massless_borehole_wall_is_the_cylindrical_heat_source():
    inputs = dataclasses.replace(_inputs(), grout_rho_cp=1.0, rho_cp_pipe=1.0, fluid_rho_cp=1.0)
    t = np.array([1.0, 3.0, 10.0, 50.0, 200.0]) * 3600.0
    alpha = inputs.soil_k / inputs.soil_rho_cp
    reference = [_cylindrical_heat_source(alpha * ti / inputs.r_b**2) for ti in t]
    np.testing.assert_allclose(_radial_laplace(inputs, t, response=WALL), reference, rtol=0, atol=2e-3)


# --- solvers -------------------------------------------------------------------------------


@pytest.mark.parametrize("pipe", list(PIPES))
def test_laplace_inversions_agree_for_the_wall(pipe):
    inputs = _inputs(pipe)
    t = _times(inputs, 25)
    np.testing.assert_allclose(
        _radial_laplace(inputs, t, response=WALL),
        _radial_laplace(inputs, t, "talbot", response=WALL),
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize("pipe", list(PIPES))
def test_finite_volume_wall_agrees_with_the_laplace_wall(pipe):
    """The wall-face temperature from the two neighbouring cells matches the exact solution."""
    inputs = _inputs(pipe)
    lntts, g_fv = _radial_fv(inputs, response=WALL)
    t_s = inputs.H**2 / (9.0 * inputs.soil_k / inputs.soil_rho_cp)
    pick = np.unique(np.geomspace(1, lntts.size, 30).astype(int) - 1)
    g_exact = _radial_laplace(inputs, t_s * np.exp(lntts[pick]), response=WALL)
    np.testing.assert_allclose(g_fv[pick], g_exact, rtol=0, atol=5e-3)


def test_finite_volume_fluid_response_is_unchanged_by_the_wall_output():
    inputs = _inputs()
    lntts_fluid, g_fluid = _radial_fv(inputs, time_step=120.0, final_time=49 * 3600.0)
    lntts_wall, g_wall = _radial_fv(inputs, time_step=120.0, final_time=49 * 3600.0, response=WALL)
    np.testing.assert_array_equal(lntts_fluid, lntts_wall)
    assert g_wall[0] == pytest.approx(0.0, abs=1e-3)
    assert g_fluid[0] < 0


# --- the API -------------------------------------------------------------------------------


@pytest.mark.parametrize("solver", [None, xu_spitler.FiniteVolume(time_step_s=120.0)], ids=["laplace", "fv"])
def test_sts_g_function_response_option(solver):
    bhe = _bhe("single_u")
    fluid = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=solver)
    default = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=solver, response="fluid")
    wall = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=solver, response=WALL)
    np.testing.assert_array_equal(fluid[1], default[1])  # "fluid" is the default
    np.testing.assert_array_equal(fluid[0], wall[0])  # the same times
    assert wall[1][0] > fluid[1][0]
    assert wall[1][-1] == pytest.approx(fluid[1][-1], abs=3e-3)
    t_end = np.log(sts_end_time(bhe) / (BOREHOLE.length_m**2 / (9 * SOIL.thermal_diffusivity_m2_per_s)))
    assert wall[0][-1] <= t_end + 1e-9


def test_unknown_response_is_refused():
    with pytest.raises(ValueError, match="response must be one of"):
        sts_g_function(_bhe("single_u"), Water(), 0.5, fluid_temperature_c=20.0, response="wall")
    with pytest.raises(ValueError, match="response must be one of"):
        _radial_fv(_inputs(), final_time=3600.0, response="outlet")


# --- both responses from one solve ---------------------------------------------------------------------

BOTH = ("fluid", WALL)


@pytest.mark.parametrize(
    "method", [None, xu_spitler.FiniteVolume(time_step_s=120.0, final_time_s=24 * 3600.0)], ids=["laplace", "fv"]
)
@pytest.mark.parametrize("pipe", ["single_u", "double_u", "coaxial"])
def test_a_tuple_of_responses_matches_one_call_per_response(method, pipe):
    bhe = _bhe(pipe)
    lntts, g_fluid, g_wall = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=method, response=BOTH)
    lntts_f, fluid = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=method)
    lntts_w, wall = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, method=method, response=WALL)
    np.testing.assert_array_equal(lntts, lntts_f)
    np.testing.assert_array_equal(lntts, lntts_w)
    np.testing.assert_array_equal(g_fluid, fluid)
    np.testing.assert_array_equal(g_wall, wall)


def test_a_tuple_of_responses_keeps_its_order():
    bhe = _bhe("single_u")
    _, g_fluid, g_wall = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, response=BOTH)
    _, g_wall_first, g_fluid_second = sts_g_function(
        bhe, Water(), 0.5, fluid_temperature_c=20.0, response=(WALL, "fluid")
    )
    np.testing.assert_array_equal(g_wall_first, g_wall)
    np.testing.assert_array_equal(g_fluid_second, g_fluid)
    _, only_wall = sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, response=(WALL,))
    np.testing.assert_array_equal(only_wall, g_wall)


def test_finite_volumes_march_once_for_both_responses(monkeypatch):
    calls = []
    march = xu_spitler_module._march
    monkeypatch.setattr(xu_spitler_module, "_march", lambda *a, **k: calls.append(1) or march(*a, **k))
    _radial_fv(_inputs(), time_step=120.0, final_time=3600.0, response=BOTH)
    assert len(calls) == 1


def test_laplace_evaluates_the_shells_once_per_sample_for_both_responses(monkeypatch):
    calls = []
    impedances = xu_spitler_module._impedances
    monkeypatch.setattr(xu_spitler_module, "_impedances", lambda *a, **k: calls.append(1) or impedances(*a, **k))
    inputs = _inputs()
    _radial_laplace(inputs, _times(inputs), response=BOTH)
    assert len(calls) == 1


@pytest.mark.parametrize("response", [(), ("fluid", "outlet"), ["wall"], 3])
def test_an_unknown_or_empty_tuple_of_responses_is_refused(response):
    with pytest.raises(ValueError, match="response must be one of"):
        sts_g_function(_bhe("single_u"), Water(), 0.5, fluid_temperature_c=20.0, response=response)


def test_an_empty_time_grid_returns_one_empty_array_per_response():
    lntts, g_fluid, g_wall = sts_g_function(
        _bhe("single_u"), Water(), 0.5, fluid_temperature_c=20.0, method=xu_spitler.Laplace([]), response=BOTH
    )
    assert lntts.size == g_fluid.size == g_wall.size == 0
