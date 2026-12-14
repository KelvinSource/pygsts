"""Effective borehole thermal resistance accessor (all four geometries).

The flow- and temperature-dependent R_b* a variable-flow simulation calls per step,
extracted from the Xu & Spitler paths so it stands alone (no STS solve).
"""

import numpy as np
import pytest
from _geometry import coaxial, u_tube
from bhtypes import Borehole, BoreholeHeatExchanger, Grout, Soil
from scp.propylene_glycol import PropyleneGlycol
from scp.water import Water

from pygsts import effective_borehole_resistance, xu_spitler
from pygsts.methods.xu_spitler import XuSpitler

BORE = Borehole(100.0, 0.15)
GROUT, SOIL = Grout(1.5, 3.9e6), Soil(2.0, 2.5e6)
POS2 = [(-0.03, 0.0), (0.03, 0.0)]
POS4 = [(-0.03, 0.0), (0.0, 0.03), (0.03, 0.0), (0.0, -0.03)]
GEOMS = {
    "single": u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS2, "single"),
    "double_parallel": u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS4, "double_parallel"),
    "double_series": u_tube(0.0137, 0.0167, 0.42, 1.5e6, POS4, "double_series"),
    "coaxial": coaxial(0.0221, 0.025, 0.0487, 0.055, 0.4, 0.4, 1.5e6, 1.5e6),
}


@pytest.mark.parametrize("name,pipe", list(GEOMS.items()))
def test_positive_all_geometries(name, pipe):
    R_b = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, 20.0)
    assert 0.0 < R_b < 1.0


@pytest.mark.parametrize("name,pipe", list(GEOMS.items()))
def test_matches_xu_spitler_internal(name, pipe):
    # XuSpitler now feeds its FV core the SAME accessor, so they must agree exactly
    x = XuSpitler(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, fluid_temperature_c=20.0)
    eq = x.fv_inputs()
    R_b = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, 20.0)
    np.testing.assert_allclose(R_b, eq.R_b_eff, rtol=1e-12)


def test_flow_dependent():
    # lower flow -> weaker convection -> higher R_b* (the variable-flow signal)
    pipe = GEOMS["single"]
    R_hi = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, 20.0)
    R_lo = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.2, 20.0)
    assert R_lo > R_hi


def test_temperature_dependent():
    # R_b* tracks fluid viscosity, so a colder fluid gives a different R_b*
    pipe = GEOMS["single"]
    R_cold = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, 5.0)
    R_warm = effective_borehole_resistance(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), Water(), 0.5, 35.0)
    assert abs(R_cold - R_warm) > 1e-4


def test_rejects_unknown_geometry():
    class Weird:
        pass

    with pytest.raises(TypeError):
        effective_borehole_resistance(BoreholeHeatExchanger(BORE, Weird(), GROUT, SOIL), Water(), 0.5, 20.0)


# --- ResistanceModel interface -------------------------------------------------------
from pygsts import ResistanceModel, resistance_model
from pygsts.resistance import SOURCES, MultipoleResistance, supports


@pytest.mark.parametrize("name", list(GEOMS))
def test_multipole_model_evaluates_at_any_temperature(name):
    pipe = GEOMS[name]
    fluid = PropyleneGlycol(0.25)
    model = resistance_model(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), fluid)
    assert isinstance(model, MultipoleResistance) and isinstance(model, ResistanceModel)
    for temperature in (2.0, 12.0, 30.0):
        expected = effective_borehole_resistance(
            BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), fluid, 0.4, temperature
        )
        assert model.effective(0.4, temperature) == expected
    assert 0 < model.convective(0.4, 12.0) < model.effective(0.4, 12.0)


def test_supports_by_source():
    assert all(supports(pipe, "multipole") for pipe in GEOMS.values())
    assert {name for name, pipe in GEOMS.items() if supports(pipe, "bhresist")} == {
        "single",
        "double_parallel",
        "coaxial",
    }
    with pytest.raises(ValueError, match="resistance source must be one of"):
        supports(GEOMS["single"], "pygfunction")
    assert SOURCES == ("multipole", "bhresist")


class _ConstantResistance:
    """A user-supplied model: fixed R_b* and R_conv."""

    source = "constant"

    def __init__(self, R_b, R_conv):
        self.R_b, self.R_conv = R_b, R_conv

    def effective(self, m_flow, temperature):
        return self.R_b

    def convective(self, m_flow, temperature):
        return self.R_conv


def test_xu_spitler_accepts_a_model_object():
    pipe, fluid = GEOMS["single"], Water()
    builtin = resistance_model(BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), fluid)
    at = xu_spitler.Laplace(np.linspace(-16.0, -12.0, 5))  # below t_b
    by_name = XuSpitler(
        BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL), fluid, 0.5, fluid_temperature_c=20.0, method=at
    ).g_function()[1]
    by_model = XuSpitler(
        BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL),
        fluid,
        0.5,
        fluid_temperature_c=20.0,
        resistance=builtin,
        method=at,
    ).g_function()[1]
    np.testing.assert_array_equal(by_model, by_name)
    custom = _ConstantResistance(builtin.effective(0.5, 20.0), builtin.convective(0.5, 20.0))
    np.testing.assert_array_equal(
        XuSpitler(
            BoreholeHeatExchanger(BORE, pipe, GROUT, SOIL),
            fluid,
            0.5,
            fluid_temperature_c=20.0,
            resistance=custom,
            method=at,
        ).g_function()[1],
        by_name,
    )


def test_xu_spitler_rejects_other_objects():
    with pytest.raises(TypeError, match="ResistanceModel"):
        XuSpitler(
            BoreholeHeatExchanger(BORE, GEOMS["single"], GROUT, SOIL),
            Water(),
            0.5,
            fluid_temperature_c=20.0,
            resistance=0.12,
        )


def test_missing_bhresist_raises_a_useful_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "bhr.borehole", None)  # as if bhresist were not installed
    bhe = BoreholeHeatExchanger(BORE, GEOMS["single"], GROUT, SOIL)
    with pytest.raises(ImportError, match=r"pip install 'pygsts\[bhresist\]'.*source='multipole'"):
        resistance_model(bhe, Water(), source="bhresist")
