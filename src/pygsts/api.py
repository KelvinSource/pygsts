"""The public API: everything ``pygsts`` exports is defined or re-exported here.

1. Compute an STS g-function: :func:`sts_g_function`.
2. Stitch it onto an LTS g-function: :func:`stitch` (defined in :mod:`pygsts.gfunction`).

Borehole resistances: :func:`resistance_model` (defined in :mod:`pygsts.resistance`).
"""

from __future__ import annotations

import numpy as np

from ._inputs import check_heat_exchanger
from .gfunction import FullScaleGFunction, StitchWarning, claesson_javed_times, stitch, t_s
from .methods.xu_spitler import TIME_STEP, XuSpitler, integration_end
from .resistance import ResistanceModel, ResistanceWarning, effective_borehole_resistance, resistance_model

__all__ = [
    "FullScaleGFunction",
    "ResistanceModel",
    "ResistanceWarning",
    "StitchWarning",
    "effective_borehole_resistance",
    "resistance_model",
    "stitch",
    "sts_g_function",
]


def sts_g_function(
    bhe,
    fluid,
    m_flow,
    *,
    fluid_temperature_c,
    lntts=None,
    solver="laplace",
    resistance="multipole",
    fluid_factor=1.0,
    time_step=TIME_STEP,
):
    """Short-time-step g-function ``g(ln(t/t_s))``, by Xu & Spitler's (2006) model.

    A 1-D radial model of the borehole on an equivalent pipe -- fluid, convection layer, tube,
    grout, soil -- with the thermal mass of the fluid, pipe and grout, calibrated to the
    effective borehole resistance ``R_b*`` (see :mod:`pygsts.methods.xu_spitler`).  It covers
    times from 1 minute to the later of 200 h and ``Fo = alpha t/r_b^2 = 200``, and refuses times
    outside that range.

    Parameters
    ----------
    bhe : bhtypes ``BoreholeHeatExchanger``
        The borehole, its pipe (``SingleUTube``, ``DoubleUTube`` or ``Coaxial``) and grout, and
        the soil.
    fluid : SecondaryCoolantProps fluid
        e.g. ``scp.water.Water()`` or ``scp.propylene_glycol.PropyleneGlycol(0.25)``.
    m_flow : float
        Borehole mass flow rate [kg/s].
    fluid_temperature_c : float
        Fluid temperature [degC] at which its properties are evaluated.
    lntts : array_like, optional
        Non-dimensional log-times ``ln(t / t_s)``, ``t_s = H^2/(9 alpha_soil)``, at which to
        evaluate ``g``.  Default: Claesson & Javed's (2012) geometrically expanding grid, from
        1 minute to the end of the range: the start of a load-aggregation grid with 1-minute
        steps (pygfunction's ``ClaessonJaved(60, t_max)``).
    solver : {'laplace', 'finite_volume'}
        ``'laplace'`` (default): the model solved exactly in the Laplace domain, about 2 ms.
        ``'finite_volume'``: the paper's 1-minute finite volumes, which converge to it.
    resistance : {'multipole', 'bhresist'} or ResistanceModel
        Source of the borehole and convective resistances: pygsts' multipole method (default),
        the optional ``bhresist`` package, or a model a simulation already holds.
    fluid_factor : float
        Multiplier on the fluid's heat capacity, for fluid outside the borehole (Xu & Spitler
        2006); 1 (default) is the borehole's own fluid.
    time_step : float
        Step [s] of the finite-volume solver, and the start of the range and of the default
        grid, for both solvers.  Default: the paper's 60 s (Xu 2007); GHEDesigner uses 120 s.

    Returns
    -------
    ndarray, or (ndarray, ndarray)
        g at the given ``lntts``; without ``lntts``, the ``(lntts, g)`` branch on the default
        grid, ready to pass to :func:`stitch`.

    Raises
    ------
    TypeError
        If the inputs are not a BHTypes heat exchanger and a SecondaryCoolantProps fluid.
    ValueError
        If ``solver`` or ``resistance`` is unknown, or ``lntts`` is outside the range.
    """
    sts = XuSpitler(
        check_heat_exchanger(bhe),
        fluid,
        m_flow,
        fluid_temperature_c=fluid_temperature_c,
        resistance=resistance,
        fluid_factor=fluid_factor,
        solver=solver,
        time_step=time_step,
    )
    if lntts is not None:
        return sts.g_function(lntts)
    lntts = _default_lntts(bhe, time_step)
    return lntts, sts.g_function(lntts)


def _default_lntts(bhe, time_step=TIME_STEP):
    """The default STS grid: Claesson & Javed times from ``time_step`` to the end of the short-time range."""
    alpha = bhe.soil.thermal_diffusivity_m2_per_s
    t = claesson_javed_times(time_step, integration_end(bhe.borehole.radius_m, alpha))
    return np.log(t / t_s(bhe.borehole.length_m, alpha))
