"""Stitching an STS branch onto an LTS branch (Yavuzturk & Spitler lineage).

The branches are computed here as a simulator would: the LTS once from pygfunction, the STS
from pygsts for each flow rate, on one Claesson & Javed grid from one minute: the STS on the
grid up to the end of its range (its default grid), the LTS on the grid past one hour
(pygfunction is not stable at shorter times).  The two cross once the borehole interior has settled, at a time set by the grout,
pipe and fluid; the stitch switches there with no correction to the (accurate) LTS branch.
"""

import warnings

import numpy as np
import pygfunction as gt
import pytest
from _geometry import u_tube
from bhtypes import Borehole, BoreholeHeatExchanger, Grout, Soil
from pygfunction.utilities import time_ClaessonJaved
from scp.water import Water

from pygsts import StitchWarning, stitch, sts_g_function, xu_spitler
from pygsts.methods.xu_spitler import XuSpitler, _radial_laplace

H, R_B, BURIED_DEPTH = 100.0, 0.075, 2.0
BOREHOLE = Borehole(H, 2 * R_B)
FLUID, GROUT, SOIL = Water(), Grout(1.5, 3.9e6), Soil(2.0, 2.5e6)
T_FLUID = 20.0  # degC
PIPE = u_tube(0.0137, 0.0167, 0.42, 1.5e6, [(-0.03, 0.0), (0.03, 0.0)], "single")
BHE = BoreholeHeatExchanger(BOREHOLE, PIPE, GROUT, SOIL)
ALPHA = SOIL.thermal_diffusivity_m2_per_s
T_S = H**2 / (9.0 * ALPHA)
# the load-aggregation grid, from one minute; the LTS on its points past one hour
FULL_GRID = np.log(time_ClaessonJaved(60.0, T_S * np.exp(3.0)) / T_S)
GRID = FULL_GRID[T_S * np.exp(FULL_GRID) > 3600.0]
LNTTS_200H = np.log(200 * 3600.0 / T_S)


def lts(lntts, field=None):
    """pygfunction's g-function: of ``field``, or of the single borehole."""
    field = field or [gt.boreholes.Borehole(H, BURIED_DEPTH, R_B, 0.0, 0.0)]
    return gt.gfunction.gFunction(field, ALPHA, time=T_S * np.exp(lntts), options={"disp": False}).gFunc


LTS = (GRID, lts(GRID))


def sts(m_flow, solver=None, grout=GROUT):
    """The STS branch on the solver's default times."""
    bhe = BoreholeHeatExchanger(BOREHOLE, PIPE, grout, SOIL)
    return sts_g_function(bhe, FLUID, m_flow, fluid_temperature_c=T_FLUID, solver=solver)


@pytest.mark.parametrize("solver", [xu_spitler.Laplace(), xu_spitler.FiniteVolume()], ids=["laplace", "finite_volume"])
def test_branches_cross_once_and_the_stitch_switches_there(solver):
    r = stitch(sts(0.5, solver), LTS)
    assert r.crossed is True
    assert r.mismatch < 1e-4  # the branches genuinely cross there: no correction needed
    # the crossover with this grout is near Fo = alpha t / r_b^2 ~ 50-200
    assert 30 < T_S * np.exp(r.transition) * ALPHA / R_B**2 < 200


def test_default_sts_grid_is_the_start_of_the_load_aggregation_grid():
    lntts, _ = sts(0.5)
    np.testing.assert_array_equal(lntts, FULL_GRID[: lntts.size])


def test_result_is_on_the_load_aggregation_grid():
    np.testing.assert_array_equal(stitch(sts(0.5), LTS).lntts, FULL_GRID)


def test_lts_branch_is_unmodified():
    r = stitch(sts(0.5), LTS)
    above = r.lntts >= r.transition
    np.testing.assert_array_equal(r.g[above], np.interp(r.lntts[above], *LTS))


def test_stitched_g_is_monotone():
    r = stitch(sts(0.5), LTS)
    assert np.all(np.diff(r.g) > -1e-6)
    assert r.g[-1] > r.g[0]


def test_result_is_callable_g():
    r = stitch(sts(0.5), LTS)
    np.testing.assert_allclose(r(r.lntts), r.g)
    mid = 0.5 * (r.lntts[10] + r.lntts[11])
    assert min(r.g[10], r.g[11]) <= r(mid) <= max(r.g[10], r.g[11])
    assert r(r.lntts[0] - 5.0) == r.g[0]
    assert r(r.lntts[-1] + 5.0) == r.g[-1]


def test_one_lts_restitched_per_flow():
    """The LTS is computed once; only the STS changes with flow, and only short times move."""
    ra, rb = stitch(sts(0.5), LTS), stitch(sts(0.2), LTS)
    short = ra.lntts < min(ra.transition, rb.transition) - 0.5
    long = ra.lntts > max(ra.transition, rb.transition) + 0.5
    assert np.max(np.abs(ra.g[short] - rb.g[short])) > 1e-3
    np.testing.assert_array_equal(ra.g[long], rb.g[long])


def test_field_lts_onto_one_boreholes_sts():
    """A field's LTS stitches onto one borehole's STS: same short times, the neighbours at long times."""
    field = gt.borefield.Borefield.rectangle_field(2, 2, 6.0, 6.0, H, BURIED_DEPTH, R_B)
    single = stitch(sts(0.5), LTS)
    r = stitch(sts(0.5), (GRID, lts(GRID, field)))
    early = r.lntts < min(single.transition, r.transition)
    np.testing.assert_array_equal(r.g[early], single.g[early])
    assert r.g[-1] > single.g[-1] + 1.0


def test_xu_spitler_crosses_past_200_hours():
    """With this grout the crossover (Fo ~ 110) is beyond Yavuzturk & Spitler's 200 h; the STS
    range, to the later of 200 h and Fo = 200, reaches it."""
    lntts, _ = branch = sts(0.5)
    r = stitch(branch, LTS)
    assert LNTTS_200H < r.transition < lntts[-1]


def test_borehole_interior_delays_the_crossover():
    """A grout storing more heat and conducting less than the soil crosses the LTS later."""
    soil_like = stitch(sts(0.5, grout=Grout(2.0, 2.5e6)), LTS)
    real = stitch(sts(0.5), LTS)  # 1.5 W/m.K, 3.9 MJ/m3.K
    assert soil_like.transition < real.transition


def test_xu_spitler_refuses_times_beyond_its_range():
    """Xu & Spitler runs to max(200 h, Fo = 200) and refuses to extrapolate past it."""
    end = np.log(200 * R_B**2 / ALPHA / T_S)  # Fo = 200 is later than 200 h here
    args = (BHE, FLUID, 0.5)
    sts_g_function(*args, fluid_temperature_c=T_FLUID, solver=xu_spitler.Laplace(np.array([end])))
    with pytest.raises(ValueError, match="Fo = alpha t/r_b\\^2 = 200"):
        sts_g_function(*args, fluid_temperature_c=T_FLUID, solver=xu_spitler.Laplace(np.array([end + 0.1])))


def _short_xu_spitler():
    """Xu & Spitler's branch cut at 200 h, before the crossover (Fo ~ 110 here)."""
    lntts, g = XuSpitler(BHE, FLUID, 0.5, fluid_temperature_c=T_FLUID, solver=xu_spitler.FiniteVolume()).g_function()
    short = lntts <= LNTTS_200H
    return lntts[short], g[short]


def _late_lts():
    """An LTS that starts past the crossover (near ln(t/t_s) = -7.5)."""
    late = GRID >= -5.0
    return GRID[late], LTS[1][late]


def _long_sts():
    """An STS branch past Xu & Spitler's range: its Laplace solution, which the public API refuses there.

    It ends at ln(t/t_s) = -4: later, the model's far field (held at 10 m) bends it back below
    the line source.
    """
    lntts = GRID[GRID <= -4.0]
    inputs = XuSpitler(BHE, FLUID, 0.5, fluid_temperature_c=T_FLUID).fv_inputs()
    return lntts, _radial_laplace(inputs, T_S * np.exp(lntts))


def test_crossing_is_recorded():
    assert stitch(sts(0.5), LTS).crossed is True
    assert stitch(sts(0.5), LTS, handoff="lts_start").crossed is None  # a fixed handoff


def test_crossover_falls_back_to_closest_approach():
    """An STS branch that ends before the crossover: the stitch switches at the closest
    approach, issues a StitchWarning giving the seam gap, and records it on the result."""
    lntts, _ = branch = _short_xu_spitler()
    with pytest.warns(StitchWarning, match=r"do not cross.*seam gap of [0-9.e-]+ in g; switching there"):
        r = stitch(branch, LTS)
    assert r.crossed is False
    assert r.transition == pytest.approx(lntts[-1])
    assert 0 < r.mismatch < 0.01


@pytest.mark.parametrize("case", ["lts_starts_past_the_crossover", "inconsistent_time_scales"])
def test_large_gaps_warn_by_default(case):
    """Nothing raises by default, however large the gap: an LTS starting at ln(t/t_s) = -5,
    past the crossover, meets an STS already ~0.03 away; an STS branch on the axis of a
    different t_s (a 67 m borehole's) never comes within 0.01.  The caller sees
    crossed=False and the gap."""
    lntts, g = _long_sts()
    if case == "lts_starts_past_the_crossover":
        branches = ((lntts, g), _late_lts())
    else:
        branches = ((lntts + np.log(2.25), g), LTS)
    with pytest.warns(StitchWarning, match="do not cross"):
        r = stitch(*branches)
    assert r.crossed is False and r.mismatch > 0.01


def test_max_mismatch_raises_when_asked():
    with pytest.raises(ValueError, match=r"seam gap of 0\.0[0-9]+.*more than max_mismatch=0\.01"):
        stitch(_long_sts(), _late_lts(), max_mismatch=1e-2)
    with pytest.warns(StitchWarning):  # a gap within max_mismatch still warns
        stitch(_short_xu_spitler(), LTS, max_mismatch=1e-2)


def test_stitch_warning_can_be_escalated():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StitchWarning)
        with pytest.raises(StitchWarning):
            stitch(_short_xu_spitler(), LTS)


def test_max_mismatch_validated():
    with pytest.raises(ValueError, match="max_mismatch must be non-negative"):
        stitch(sts(0.5), LTS, max_mismatch=-1.0)
