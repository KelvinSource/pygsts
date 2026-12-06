"""Smoke test: the package imports and dispatches to its methods."""

import numpy as np
import pytest
from _geometry import coaxial, u_tube
from bhtypes import Borehole, BoreholeHeatExchanger, Grout, Soil
from scp.propylene_glycol import PropyleneGlycol

import pygsts
from pygsts import sts_end_time, sts_g_function, xu_spitler
from pygsts.methods.xu_spitler import XuSpitler


def _inputs(pipe=None):
    """``(bhe, fluid, m_flow)``: the heat exchanger, then the operating conditions."""
    pipe = pipe or u_tube(0.0137, 0.0167, 0.42, 1.5e6, [(-0.03, 0.0), (0.03, 0.0)])
    bhe = BoreholeHeatExchanger(Borehole(100.0, 0.15), pipe, Grout(1.5, 3.9e6), Soil(2.0, 2.5e6))
    return bhe, PropyleneGlycol(0.2), 0.5  # a SecondaryCoolantProps fluid, kg/s


def _sts(bhe, fluid, m_flow, lntts, **kwargs):
    """``g`` from ``sts_g_function``, solved exactly at ``lntts``, with the fluid at 20 degC."""
    return sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=20.0, solver=xu_spitler.Laplace(lntts), **kwargs)[1]


def _coaxial():
    return coaxial(0.020, 0.023, 0.045, 0.050, 0.42, 0.42, 1.5e6, 1.5e6)


def test_public_api():
    assert set(pygsts.__all__) == {
        "sts_g_function",  # 1. compute the STS, its range, and its method's solvers
        "sts_end_time",
        "xu_spitler",
        "stitch",  # 2. stitch it onto an LTS
        "FullScaleGFunction",
        "StitchWarning",
        "resistance_model",  # borehole resistances
        "effective_borehole_resistance",
        "ResistanceModel",
        "ResistanceWarning",
    }
    # everything comes from pygsts.api
    assert set(pygsts.api.__all__) == set(pygsts.__all__)
    assert all(getattr(pygsts, name) is getattr(pygsts.api, name) for name in pygsts.__all__)
    # a method is a module whose public names are its solvers; its model class is internal
    assert pygsts.xu_spitler is pygsts.methods.xu_spitler
    assert set(pygsts.xu_spitler.__all__) == {"Laplace", "FiniteVolume"}
    # internals live in their modules
    for name in ("STSMethod", "XuSpitler", "reynolds_number"):
        assert not hasattr(pygsts, name)
    # the input types belong to BHTypes and SecondaryCoolantProps, and are not re-exported
    for name in ("Borehole", "Fluid", "Grout", "Soil", "SingleUTube", "DoubleUTube", "Coaxial", "Pipe"):
        assert not hasattr(pygsts, name)


def test_fluid_is_secondary_coolant_props():
    from pygsts.fluid import fluid_state

    state = fluid_state(PropyleneGlycol(0.2), 20.0)
    assert all(getattr(state, a) > 0 for a in ("rho", "mu", "cp", "k", "Pr", "rhoCp"))


def test_a_pygfunction_fluid_is_refused_with_a_hint():
    class PygfunctionLikeFluid:  # pygfunction's Fluid holds numbers and its scp fluid in .fluid
        rho, mu, cp, k, fluid = 1000.0, 1e-3, 4180.0, 0.6, PropyleneGlycol(0.2)

    bhe, _fluid, m_flow = _inputs()
    with pytest.raises(TypeError, match=r"pass its SecondaryCoolantProps fluid, fluid\.fluid"):
        _sts(bhe, PygfunctionLikeFluid(), m_flow, np.array([-10.0]))


def test_fluid_temperature_is_required():
    with pytest.raises(TypeError, match="fluid_temperature_c"):
        sts_g_function(*_inputs())


@pytest.mark.parametrize(
    "solver",
    [xu_spitler.Laplace(np.array([-14.0, -12.0])), xu_spitler.FiniteVolume(final_time_s=3600.0)],
    ids=["laplace", "finite_volume"],
)
def test_utube_solvers_run(solver):
    lntts, g = sts_g_function(*_inputs(), fluid_temperature_c=20.0, solver=solver)
    assert g.shape == lntts.shape and g.size and np.all(np.isfinite(g))


@pytest.mark.parametrize("solver", ["laplace", "finite_volume", "crank_nicolson"])
def test_a_solver_is_one_of_xu_spitlers_not_a_name(solver):
    with pytest.raises(TypeError, match=r"solver must be xu_spitler\.Laplace\(\.\.\.\) or xu_spitler\.FiniteVolume"):
        sts_g_function(*_inputs(), fluid_temperature_c=20.0, solver=solver)


def test_default_is_xu_spitler_laplace_with_multipole_resistances():
    bhe, fluid, m_flow = _inputs()
    lntts, g = sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=20.0)
    expected = sts_g_function(
        bhe, fluid, m_flow, fluid_temperature_c=20.0, solver=xu_spitler.Laplace(), resistance="multipole"
    )
    np.testing.assert_array_equal(lntts, expected[0])
    np.testing.assert_array_equal(g, expected[1])


@pytest.mark.parametrize("option", ["tolerance", "lntts", "time_step"])
def test_unknown_option_rejected(option):
    """Times belong to the solver: ``lntts`` and ``time_step`` are not options of the call."""
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{option}'"):
        sts_g_function(*_inputs(), fluid_temperature_c=20.0, **{option: 1.0})


def test_coaxial_accepted_by_xu_spitler():
    bhe, fluid, m_flow = _inputs(_coaxial())
    g = _sts(
        bhe,
        fluid,
        m_flow,
        np.array([-14.0, -12.0]),  # below the borehole time t_b, where Xu & Spitler applies
    )
    assert np.all(np.isfinite(g))


@pytest.mark.parametrize("borehole", ["bhtypes", "pygfunction-like"])
def test_a_borehole_is_refused_with_a_hint(borehole):
    class PygfunctionLikeBorehole:  # pygfunction's Borehole(H, D, r_b, x, y)
        H, D, r_b, x, y = 100.0, 2.0, 0.075, 0.0, 0.0

    bhe, fluid, m_flow = _inputs()
    wrong = bhe.borehole if borehole == "bhtypes" else PygfunctionLikeBorehole()
    with pytest.raises(TypeError, match=r"pass bhtypes\.BoreholeHeatExchanger\(borehole, pipe, grout, soil\)"):
        _sts(wrong, fluid, m_flow, np.array([-10.0]))


def test_runs_without_pygfunction():
    """pygfunction is not a dependency: both solvers run with it made unimportable."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys
        sys.modules["pygfunction"] = None
        import numpy as np
        from bhtypes import Borehole, Coaxial, DoubleUTube, Grout, SingleUTube, Soil, Tube
        from scp.water import Water
        import pygsts
        from bhtypes import BoreholeHeatExchanger
        parts = (Borehole(100.0, 0.15), Grout(1.5, 3.9e6), Soil(2.0, 2.5e6))
        tube = Tube(0.0274, 0.0334, 0.42, 1.5e6)
        pipes = (SingleUTube(tube, 0.032), DoubleUTube(tube, 0.0266, flow="series"),
                 Coaxial(Tube(0.044, 0.05, 0.4, 1.5e6), Tube(0.097, 0.11, 0.4, 1.5e6)))
        solvers = (pygsts.xu_spitler.Laplace(np.array([-14.0, -12.0])), pygsts.xu_spitler.FiniteVolume(final_time_s=3600.0))
        for pipe in pipes:
            for solver in solvers:
                bhe = BoreholeHeatExchanger(parts[0], pipe, parts[1], parts[2])
                _, g = pygsts.sts_g_function(bhe, Water(), 0.5, fluid_temperature_c=20.0, solver=solver)
                assert np.all(np.isfinite(g))
        assert not any(name.split(".")[0] == "pygfunction" for name, mod in sys.modules.items() if mod is not None)
        """
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_laplace_default_grid_is_claesson_javed_from_one_minute_to_the_short_time_range():
    from pygsts.gfunction import claesson_javed_times, t_s

    bhe, fluid, m_flow = _inputs()
    lntts, g = sts_g_function(bhe, fluid, m_flow, fluid_temperature_c=20.0)
    alpha = bhe.soil.thermal_diffusivity_m2_per_s
    t = t_s(bhe.borehole.length_m, alpha) * np.exp(lntts)
    end = sts_end_time(bhe)
    # Claesson & Javed (2012): 1-minute cells, doubling every 5 cells, up to the end of the range
    widths = np.diff(np.concatenate(([0.0], t)))
    np.testing.assert_allclose(widths, 60.0 * 2.0 ** (np.ceil(np.arange(1, t.size + 1) / 5) - 1), rtol=1e-9)
    assert t[-1] <= end < claesson_javed_times(60.0, 10 * end)[t.size]  # every grid point up to the end
    np.testing.assert_array_equal(g, _sts(bhe, fluid, m_flow, lntts))


def test_default_grid_starts_pygfunction_claesson_javed_grid():
    pytest.importorskip("pygfunction")
    from pygfunction.utilities import time_ClaessonJaved

    from pygsts.gfunction import claesson_javed_times

    for t_max in (1e5, 7.65e5, 1.4e6):
        t = claesson_javed_times(60.0, t_max)
        np.testing.assert_array_equal(t, time_ClaessonJaved(60.0, 1e10)[: t.size])


def test_sts_end_time_is_the_methods_range_and_needs_no_flow():
    from pygsts.methods.xu_spitler import integration_end

    bhe, fluid, m_flow = _inputs()
    end = sts_end_time(bhe)
    assert end == integration_end(bhe.borehole.radius_m, bhe.soil.thermal_diffusivity_m2_per_s)
    assert end == XuSpitler(bhe, fluid, m_flow, fluid_temperature_c=20.0).end_time == XuSpitler.range_end(bhe)


def test_sts_end_time_bounds_what_sts_g_function_accepts():
    from pygsts.gfunction import t_s

    bhe, fluid, m_flow = _inputs()
    at_end = np.log(sts_end_time(bhe) / t_s(bhe.borehole.length_m, bhe.soil.thermal_diffusivity_m2_per_s))
    _sts(bhe, fluid, m_flow, np.array([at_end]))
    with pytest.raises(ValueError, match=r"Cut the times at pygsts\.sts_end_time\(bhe\)"):
        _sts(bhe, fluid, m_flow, np.array([at_end + 0.01]))


def test_sts_end_time_refuses_a_borehole_with_a_hint():
    bhe, _fluid, _m_flow = _inputs()
    with pytest.raises(TypeError, match=r"pass bhtypes\.BoreholeHeatExchanger"):
        sts_end_time(bhe.borehole)
