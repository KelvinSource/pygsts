"""pygsts -- short-time-step g-functions for geothermal boreholes.

It does two things:

1. Compute a short-time-step (STS) g-function for a borehole heat exchanger:
   :func:`sts_g_function`; choose how it is solved with ``xu_spitler.Laplace`` (default) or
   ``xu_spitler.FiniteVolume``.  It covers times up to :func:`sts_end_time`.
2. Stitch it onto a long-time (LTS) g-function, e.g. pygfunction's for a bore field:
   :func:`stitch`; the result is a :class:`FullScaleGFunction`, and a doubtful join issues a :class:`StitchWarning`.

Its resistance models (:func:`resistance_model`, :func:`effective_borehole_resistance`) give
the borehole resistances behind the STS, and ``R_b*`` at any flow rate for simulations.

Inputs are a BHTypes ``BoreholeHeatExchanger`` and a SecondaryCoolantProps fluid (e.g.
``scp.water.Water()``); import them from those packages.

Everything here comes from :mod:`pygsts.api`.
"""

from .api import (
    FullScaleGFunction,
    ResistanceModel,
    ResistanceWarning,
    StitchWarning,
    effective_borehole_resistance,
    resistance_model,
    stitch,
    sts_end_time,
    sts_g_function,
    xu_spitler,
)

__all__ = [  # noqa: RUF022 -- grouped by task, not sorted
    # 1. compute the STS, and its method's solvers
    "sts_g_function",
    "sts_end_time",
    "xu_spitler",
    # 2. stitch it onto an LTS
    "stitch",
    "FullScaleGFunction",
    "StitchWarning",
    # borehole resistances
    "resistance_model",
    "effective_borehole_resistance",
    "ResistanceModel",
    "ResistanceWarning",
]
