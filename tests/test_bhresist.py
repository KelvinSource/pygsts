"""The optional ``bhresist`` resistance source, and pygsts' multipole method checked against it.

bhresist implements the multipole method to first order (Claesson & Javed 2019), so pygsts'
multipole resistances with ``J = 1`` must reproduce its ``R_b*``, for every geometry both
model, wherever their convection correlations agree.  Elsewhere they differ by design (pygsts
uses Gnielinski 2013 for tubes; bhresist, e.g., Nu = 4.01 for laminar tube flow), so the
comparison feeds pygsts bhresist's own fluid-side resistances.  The rest checks that the geometry
reaches bhresist and that unsupported cases are refused.
"""

import sys

import numpy as np
import pytest

pytest.importorskip("bhr")

from bhtypes import Borehole, BoreholeHeatExchanger, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
from scp.propylene_glycol import PropyleneGlycol
from scp.water import Water

import pygsts
from pygsts import resistance_model, sts_g_function, xu_spitler
from pygsts.fluid import reynolds_number
from pygsts.methods.xu_spitler import XuSpitler
from pygsts.resistance import BhresistResistance, MultipoleResistance

BOREHOLE = Borehole(100.0, 0.15)
GROUT = Grout(1.5, 3.9e6)
SOIL = Soil(2.0, 2.5e6)
FLUID = Water()
T_FLUID = 20.0  # degC
M_FLOW = 0.5  # kg/s, turbulent


def _double_u(flow="parallel", inlets="adjacent"):
    return DoubleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.0266, inlets=inlets, flow=flow)


PIPES = {
    "single_u": SingleUTube(Tube(0.0274, 0.0334, 0.42, 1.5e6), 0.032),
    "double_u_parallel": _double_u(),
    "coaxial": Coaxial(Tube(0.044, 0.050, 0.4, 1.5e6), Tube(0.097, 0.110, 0.4, 1.5e6)),
}


def _model(pipe, source="bhresist"):
    return resistance_model(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), FLUID, source=source)


# (fluid, mass flow): turbulent water, laminar propylene glycol
REGIMES = {"turbulent": (Water(), 0.8), "laminar": (PropyleneGlycol(0.25), 0.05)}
GEOMETRIES = {**PIPES, "double_u_diagonal": _double_u(inlets="diagonal")}


def _with_bhresist_films(monkeypatch, bhresist, pipe):
    """Make pygsts' multipole model use bhresist's own fluid-side resistances."""
    from pygsts.resistance import multipole

    bh = bhresist.bhr._bh
    if isinstance(pipe, Coaxial):
        # bhresist's local resistances [R_a + R_b, R_a, R_b] are the Δ-circuit's R_12 and R_1
        monkeypatch.setattr(
            multipole,
            "_coaxial_resistances",
            lambda borehole, pipe, grout, fluid, m_flow, convection=True: tuple(
                bh.calc_local_bh_resistance(m_flow, fluid.T_C)[:0:-1]
            ),
        )
    else:  # fluid-to-grout resistance of one leg, R_p (Claesson & Hellström 2011, Eq. 2)
        monkeypatch.setattr(
            multipole,
            "film_resistance",
            lambda m_pipe, pipe, fluid, borehole_length: bh.calc_fluid_pipe_resist(m_pipe, fluid.T_C),
        )


@pytest.mark.parametrize("regime", list(REGIMES))
@pytest.mark.parametrize("name", list(GEOMETRIES))
def test_first_order_multipole_reproduces_bhresist(monkeypatch, name, regime):
    """Given bhresist's fluid-side resistances, J = 1 reproduces its R_b*; J = 3 refines it slightly."""
    fluid, m_flow = REGIMES[regime]
    pipe = GEOMETRIES[name]
    bhresist = resistance_model(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), fluid, source="bhresist")
    assert isinstance(bhresist, BhresistResistance)
    expected = bhresist.effective(m_flow, T_FLUID)
    _with_bhresist_films(monkeypatch, bhresist, pipe)
    first_order = MultipoleResistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), fluid, order=1)
    assert first_order.effective(m_flow, T_FLUID) == pytest.approx(expected, rel=1e-6)
    third_order = MultipoleResistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), fluid, order=3)
    assert third_order.effective(m_flow, T_FLUID) == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("name", ["single_u", "double_u_parallel", "double_u_diagonal"])
def test_turbulent_u_tubes_agree_end_to_end(name):
    """In fully turbulent flow both use Gnielinski's formula, so the whole R_b* agrees closely."""
    fluid, m_flow = REGIMES["turbulent"]
    pipe = GEOMETRIES[name]
    assert reynolds_number(pipe, m_flow, fluid, T_FLUID) > 1e4
    bhresist = resistance_model(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), fluid, source="bhresist")
    first_order = MultipoleResistance(BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL), fluid, order=1)
    assert first_order.effective(m_flow, T_FLUID) == pytest.approx(bhresist.effective(m_flow, T_FLUID), rel=2e-4)


@pytest.mark.parametrize("name", list(PIPES))
def test_resistances_positive_and_flow_dependent(name):
    model = _model(PIPES[name])
    for m_flow in (0.1, M_FLOW):
        R_b, R_conv = model.effective(m_flow, 20.0), model.convective(m_flow, 20.0)
        assert 0 < R_conv < R_b
    assert model.effective(0.1, 20.0) > model.effective(M_FLOW, 20.0)


@pytest.mark.parametrize("name", ["double_u_parallel", "coaxial"])
def test_xu_spitler_runs_on_bhresist_resistances(name):
    args = (BoreholeHeatExchanger(BOREHOLE, PIPES[name], GROUT, SOIL), FLUID, M_FLOW)
    lntts = np.linspace(-16.0, -12.0, 7)
    _, g = sts_g_function(*args, fluid_temperature_c=T_FLUID, method=xu_spitler.Laplace(lntts), resistance="bhresist")
    assert np.all(np.isfinite(g)) and np.all(np.diff(g) > 0)
    # the resistance source changes the borehole's interior only: at the end of the branch,
    # with the borehole near steady state, the two curves are close
    fv = xu_spitler.FiniteVolume()
    end_bhr = XuSpitler(*args, fluid_temperature_c=T_FLUID, resistance="bhresist", method=fv).g_function()[1][-1]
    end_multipole = XuSpitler(*args, fluid_temperature_c=T_FLUID, method=fv).g_function()[1][-1]
    assert abs(end_bhr - end_multipole) < 0.1


def test_double_u_inlet_arrangement_reaches_bhresist():
    R_b = {inlets: _model(_double_u(inlets=inlets)).effective(M_FLOW, 20.0) for inlets in ("adjacent", "diagonal")}
    assert R_b["diagonal"] > R_b["adjacent"]  # each diagonal inlet sits between two outlets


def test_series_double_u_tube_falls_back_to_multipole():
    pipe = _double_u(flow="series")
    bhe = BoreholeHeatExchanger(BOREHOLE, pipe, GROUT, SOIL)
    at = xu_spitler.Laplace(np.array([-10.0]))
    with pytest.warns(pygsts.ResistanceWarning, match="series double U-tubes"):
        model = _model(pipe)
    assert model.source == "multipole"
    assert model.effective(M_FLOW, 20.0) == pygsts.effective_borehole_resistance(bhe, FLUID, M_FLOW, 20.0)
    with pytest.warns(pygsts.ResistanceWarning, match="series double U-tubes"):
        _, g_bhr = sts_g_function(bhe, FLUID, M_FLOW, fluid_temperature_c=T_FLUID, method=at, resistance="bhresist")
    np.testing.assert_array_equal(g_bhr, sts_g_function(bhe, FLUID, M_FLOW, fluid_temperature_c=T_FLUID, method=at)[1])


def test_unknown_resistance_source_rejected():
    args = (BoreholeHeatExchanger(BOREHOLE, PIPES["single_u"], GROUT, SOIL), FLUID, M_FLOW)
    with pytest.raises(ValueError, match="resistance must be one of"):
        sts_g_function(*args, fluid_temperature_c=T_FLUID, resistance="pygfunction")


def test_missing_bhresist_explains_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "bhr.borehole", None)
    args = (BoreholeHeatExchanger(BOREHOLE, PIPES["single_u"], GROUT, SOIL), FLUID, M_FLOW)
    with pytest.raises(ImportError, match=r"pygsts\[bhresist\]"):
        sts_g_function(*args, fluid_temperature_c=T_FLUID, resistance="bhresist")


# --- bhresist's argument names (formerly bhtypes.convert.bhresist) ---------------------------


def test_bhresist_args_and_init_method():
    from pygsts.resistance.bhresist import _pipe_args, bhresist_args, init_method

    args = bhresist_args(BoreholeHeatExchanger(BOREHOLE, _double_u(inlets="diagonal"), GROUT, SOIL))
    assert args["pipe_inlet_arrangement"] == "DIAGONAL"
    assert args["length"] == BOREHOLE.length_m
    assert args["borehole_diameter"] == BOREHOLE.diameter_m
    assert args["grout_conductivity"] == GROUT.thermal_conductivity_w_per_m_k
    assert args["soil_conductivity"] == SOIL.thermal_conductivity_w_per_m_k
    assert set(_pipe_args(PIPES["coaxial"])) == {
        "outer_pipe_outer_diameter", "outer_pipe_dimension_ratio", "outer_pipe_conductivity",
        "inner_pipe_outer_diameter", "inner_pipe_dimension_ratio", "inner_pipe_conductivity",
    }  # fmt: skip
    assert [init_method(PIPES[name]) for name in ("single_u", "double_u_parallel", "coaxial")] == [
        "init_single_u_borehole",
        "init_double_u_borehole",
        "init_coaxial_borehole",
    ]
