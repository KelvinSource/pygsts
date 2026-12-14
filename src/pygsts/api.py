"""The public API: everything ``pygsts`` exports is defined or re-exported here.

1. Compute an STS g-function: :func:`sts_g_function`, with a method from :mod:`xu_spitler`
   (``xu_spitler.Laplace`` or ``xu_spitler.FiniteVolume``), on times up to :func:`sts_end_time`.
2. Stitch it onto an LTS g-function: :func:`stitch` (defined in :mod:`pygsts.gfunction`).

Borehole resistances: :func:`resistance_model` (defined in :mod:`pygsts.resistance`).
"""

from __future__ import annotations

from ._inputs import check_heat_exchanger
from .gfunction import FullScaleGFunction, StitchWarning, stitch
from .methods import xu_spitler
from .methods.xu_spitler import XuSpitler
from .resistance import ResistanceModel, ResistanceWarning, effective_borehole_resistance, resistance_model

__all__ = [
    "FullScaleGFunction",
    "ResistanceModel",
    "ResistanceWarning",
    "StitchWarning",
    "effective_borehole_resistance",
    "resistance_model",
    "stitch",
    "sts_end_time",
    "sts_g_function",
    "xu_spitler",
]


def sts_g_function(
    bhe,
    fluid,
    m_flow,
    *,
    fluid_temperature_c,
    method=None,
    resistance="multipole",
    fluid_factor=1.0,
    response="fluid",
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
    method : xu_spitler.Laplace or xu_spitler.FiniteVolume, optional
        The STS method -- the model, how it is solved, and on which times.  Xu & Spitler's model,
        the one method so far, is solved one of two ways:

        - ``xu_spitler.Laplace(lntts=None)`` (default): exactly, in the Laplace domain, at the
          log-times ``lntts = ln(t/t_s)``, ``t_s = H^2/(9 alpha_soil)``; by default Claesson &
          Javed's (2012) grid from 60 s to the end of the range, the start of a
          load-aggregation grid with 1-minute steps (pygfunction's ``ClaessonJaved(60, t_max)``).
          About 2 ms.
        - ``xu_spitler.FiniteVolume(time_step_s=60.0, final_time_s=None)``: the paper's finite
          volumes, at the end of every step up to the last not past ``final_time_s``
          (default: the end of the range).  They converge to the Laplace solution as the step
          shrinks.
    resistance : {'multipole', 'bhresist'} or ResistanceModel
        Source of the borehole and convective resistances: pygsts' multipole method (default),
        the optional ``bhresist`` package, or a model a simulation already holds.
    fluid_factor : float
        Multiplier on the fluid's heat capacity, for fluid outside the borehole (Xu & Spitler
        2006); 1 (default) is the borehole's own fluid.
    response : {'fluid', 'borehole_wall'} or tuple of them
        Which temperature the g-function follows:

        - ``"fluid"`` (default): the mean fluid temperature less the steady ``R_b*`` drop,
          ``g = 2 pi k_s [(T_f - T_0)/q - R_b*]`` (Yavuzturk & Spitler 1999), so that
          ``T_f = T_0 + q g/(2 pi k_s) + q R_b*`` at every time.  It is negative at short times,
          tending to ``-2 pi k_s R_b*`` (Brussieux & Bernier 2018).
        - ``"borehole_wall"``: the borehole-wall temperature,
          ``g = 2 pi k_s (T_b - T_0)/q`` (Mitchell 2019, Sec. 3.3.5).  It starts at 0 and meets
          the fluid response by the end of the range.
        - a tuple of them, e.g. ``("fluid", "borehole_wall")``: one ``g`` per name, in that
          order, solved together -- one finite-volume march, or one pass over the Laplace
          solution's shells -- rather than once per call.

    Returns
    -------
    (ndarray, ndarray) or (ndarray, ndarray, ...)
        ``(lntts, g)``: the method's log-times and ``g`` at them, ready to pass to
        :func:`stitch`.  For a tuple of responses, ``(lntts, g_1, g_2, ...)`` in its order.

    Raises
    ------
    TypeError
        If the inputs are not a BHTypes heat exchanger and a SecondaryCoolantProps fluid, or
        ``method`` is not one of pygsts' STS methods.
    ValueError
        If ``resistance`` or ``response`` is unknown, or the method's times are past the end of the range
        (:func:`sts_end_time`).
    """
    return XuSpitler(
        check_heat_exchanger(bhe),
        fluid,
        m_flow,
        fluid_temperature_c=fluid_temperature_c,
        method=method,
        resistance=resistance,
        fluid_factor=fluid_factor,
        response=response,
    ).g_function()


def sts_end_time(bhe):
    """The end of the STS g-function's range [s]: the latest time :func:`sts_g_function` computes.

    Every STS method covers a limited range; :func:`sts_g_function` refuses times past it.  A
    simulator sharing one time grid between the STS and LTS g-functions cuts the grid here
    before passing it to the STS solver.  The range depends only on the heat exchanger, not on
    the fluid or flow.  For Xu & Spitler's model it is the later of 200 h (Yavuzturk & Spitler
    1999) and ``Fo = alpha t/r_b^2 = 200``.

    Parameters
    ----------
    bhe : bhtypes ``BoreholeHeatExchanger``
        The borehole, its pipe and grout, and the soil.

    Returns
    -------
    float
        The end of the range [s].
    """
    return XuSpitler.range_end(check_heat_exchanger(bhe))
