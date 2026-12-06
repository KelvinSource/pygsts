"""The public API: everything ``pygsts`` exports is defined or re-exported here.

1. Compute an STS g-function: :func:`sts_g_function`, with a solver from :class:`XuSpitler`
   (``XuSpitler.Laplace`` or ``XuSpitler.FiniteVolume``).
2. Stitch it onto an LTS g-function: :func:`stitch` (defined in :mod:`pygsts.gfunction`).

Borehole resistances: :func:`resistance_model` (defined in :mod:`pygsts.resistance`).
"""

from __future__ import annotations

from ._inputs import check_heat_exchanger
from .gfunction import FullScaleGFunction, StitchWarning, stitch
from .methods.xu_spitler import XuSpitler
from .resistance import ResistanceModel, ResistanceWarning, effective_borehole_resistance, resistance_model

__all__ = [
    "FullScaleGFunction",
    "ResistanceModel",
    "ResistanceWarning",
    "StitchWarning",
    "XuSpitler",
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
    solver=None,
    resistance="multipole",
    fluid_factor=1.0,
):
    """Short-time-step g-function ``(lntts, g)``, by Xu & Spitler's (2006) model.

    A 1-D radial model of the borehole on an equivalent pipe -- fluid, convection layer, tube,
    grout, soil -- with the thermal mass of the fluid, pipe and grout, calibrated to the
    effective borehole resistance ``R_b*`` (see :mod:`pygsts.methods.xu_spitler`).  It covers
    times up to the later of 200 h and ``Fo = alpha t/r_b^2 = 200``, and refuses times past it.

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
    solver : XuSpitler.Laplace or XuSpitler.FiniteVolume, optional
        How the model is solved, and on which times:

        - ``XuSpitler.Laplace(lntts=None)`` (default): exactly, in the Laplace domain, at the
          log-times ``lntts = ln(t/t_s)``, ``t_s = H^2/(9 alpha_soil)``; by default Claesson &
          Javed's (2012) grid from 60 s to the end of the range, the start of a
          load-aggregation grid with 1-minute steps (pygfunction's ``ClaessonJaved(60, t_max)``).
          About 2 ms.
        - ``XuSpitler.FiniteVolume(time_step_s=60.0, final_time_s=None)``: the paper's finite
          volumes, at the end of every step up to the last not past ``final_time_s``
          (default: the end of the range).  They converge to the Laplace solution as the step
          shrinks.
    resistance : {'multipole', 'bhresist'} or ResistanceModel
        Source of the borehole and convective resistances: pygsts' multipole method (default),
        the optional ``bhresist`` package, or a model a simulation already holds.
    fluid_factor : float
        Multiplier on the fluid's heat capacity, for fluid outside the borehole (Xu & Spitler
        2006); 1 (default) is the borehole's own fluid.

    Returns
    -------
    (ndarray, ndarray)
        ``(lntts, g)``: the solver's log-times and ``g`` at them, ready to pass to
        :func:`stitch`.

    Raises
    ------
    TypeError
        If the inputs are not a BHTypes heat exchanger and a SecondaryCoolantProps fluid, or
        ``solver`` is not one of Xu & Spitler's solvers.
    ValueError
        If ``resistance`` is unknown, or the solver's times are past the end of the range.
    """
    return XuSpitler(
        check_heat_exchanger(bhe),
        fluid,
        m_flow,
        fluid_temperature_c=fluid_temperature_c,
        solver=solver,
        resistance=resistance,
        fluid_factor=fluid_factor,
    ).g_function()
