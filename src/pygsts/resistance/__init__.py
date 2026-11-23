"""Borehole thermal resistances behind one interface: pygsts' own multipole method, or bhresist.

Build a model once per borehole geometry with :func:`resistance_model`, then query it at
any flow and fluid temperature::

    model = resistance_model(bhe, fluid, source="bhresist")
    R_b = model.effective(m_flow, T)    # effective borehole resistance R_b* [m.K/W]
    R_c = model.convective(m_flow, T)   # convection-layer resistance for Xu & Spitler [m.K/W]

===============  ==========================================  =============================
``source``       Backend                                     Geometries
===============  ==========================================  =============================
``"multipole"``  :class:`~.multipole.MultipoleResistance`    all U-tubes and coaxial
``"bhresist"``   :class:`~.bhresist.BhresistResistance`      single and parallel double
                                                             U-tubes, coaxial (optional
                                                             ``pygsts[bhresist]``)
===============  ==========================================  =============================

``"multipole"`` is the default. A ``"bhresist"`` request for a geometry bhresist does not
model (series double U-tubes) falls back to multipole with a :class:`ResistanceWarning`; the
returned model's ``source`` says which backend is in use.

Any object with ``effective`` and ``convective`` methods can be passed to Xu & Spitler as
``resistance``.
"""

from __future__ import annotations

import warnings
from typing import Protocol, runtime_checkable

from .._inputs import check_heat_exchanger
from . import bhresist
from .bhresist import BhresistResistance
from .multipole import MultipoleResistance, effective_borehole_resistance

__all__ = [
    "SOURCES",
    "BhresistResistance",
    "MultipoleResistance",
    "ResistanceModel",
    "ResistanceWarning",
    "effective_borehole_resistance",
    "resistance_model",
    "supports",
]

SOURCES = ("multipole", "bhresist")


class ResistanceWarning(UserWarning):
    """A requested resistance source cannot model the geometry, so multipole is used instead."""


@runtime_checkable
class ResistanceModel(Protocol):
    """Resistances of one borehole geometry, evaluated at a flow and fluid temperature."""

    source: str

    def effective(self, m_flow: float, temperature: float) -> float:
        """Effective borehole resistance ``R_b*`` [m.K/W] for borehole flow ``m_flow`` [kg/s] at ``temperature`` [degC]."""
        ...

    def convective(self, m_flow: float, temperature: float) -> float:
        """Fluid-side convective resistance [m.K/W] used for Xu & Spitler's convection layer."""
        ...


def supports(pipe, source: str) -> bool:
    """Whether ``source`` can model ``pipe``."""
    if source not in SOURCES:
        raise ValueError(f"resistance source must be one of {SOURCES}, got {source!r}")
    return source == "multipole" or bhresist.supports(pipe)


def resistance_model(bhe, fluid, source: str = "multipole") -> ResistanceModel:
    """Build the resistance model for one borehole heat exchanger.

    Parameters
    ----------
    bhe : bhtypes ``BoreholeHeatExchanger``
    fluid : SecondaryCoolantProps fluid
        The circulating fluid; each call passes the temperature to evaluate it at.
    source : {'multipole', 'bhresist'}
        ``'bhresist'`` for a geometry bhresist does not model (series double U-tubes) uses
        multipole instead and issues a :class:`ResistanceWarning`; the returned model's
        ``source`` says which backend is in use.

    Raises
    ------
    ValueError
        If ``source`` is unknown.
    ImportError
        If ``source='bhresist'`` and the optional bhresist package is not installed.
    """
    bhe = check_heat_exchanger(bhe)
    if not supports(bhe.pipe, source):
        warnings.warn(
            f"bhresist is implemented for {bhresist.SUPPORTED}, not series double U-tubes; "
            "using pygsts' multipole resistances instead",
            ResistanceWarning,
            stacklevel=2,
        )
        source = "multipole"
    backend = BhresistResistance if source == "bhresist" else MultipoleResistance
    return backend(bhe, fluid)
