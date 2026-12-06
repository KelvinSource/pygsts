"""The common STS interface: every method produces a g-function ``g(ln(t/t_s))`` from the
same inputs (``STSMethod``), on the times its solver chooses or is given, and declares the end
of the range it covers.  Xu & Spitler is the one method today."""

from __future__ import annotations

from abc import ABC, abstractmethod

from . import gfunction
from ._inputs import check_heat_exchanger
from .fluid import fluid_state


class STSMethod(ABC):
    """Base for every STS method: same inputs, one ``g_function`` interface, a declared range."""

    #: geometry types this method accepts (bhtypes pipe classes),
    #: set by each subclass.
    SUPPORTED_GEOMETRIES: tuple = ()

    def __init__(self, bhe, fluid, m_flow, *, fluid_temperature_c):
        self.bhe = check_heat_exchanger(bhe)
        if self.SUPPORTED_GEOMETRIES and not isinstance(bhe.pipe, self.SUPPORTED_GEOMETRIES):
            supported = tuple(g.__name__ for g in self.SUPPORTED_GEOMETRIES)
            raise TypeError(
                f"{type(self).__name__} does not support {type(bhe.pipe).__name__} geometry (supports {supported})."
            )
        # the parts, for the methods' own use
        self.borehole, self.pipe, self.grout, self.soil = bhe.borehole, bhe.pipe, bhe.grout, bhe.soil
        self.fluid = fluid_state(fluid, fluid_temperature_c)  # properties at the fluid temperature
        self.m_flow = m_flow

    @property
    def t_s(self) -> float:
        return gfunction.t_s(self.borehole.length_m, self.soil.thermal_diffusivity_m2_per_s)

    @classmethod
    @abstractmethod
    def range_end(cls, bhe) -> float:
        """The end of the method's range for ``bhe`` [s]: the latest time it computes ``g`` at.

        It depends only on the heat exchanger, not on the fluid or flow, so a simulator can cut
        its time grid before choosing a flow (:func:`pygsts.sts_end_time`).
        """

    @property
    def end_time(self) -> float:
        """The end of this method's range [s] (:meth:`range_end`)."""
        return type(self).range_end(self.bhe)

    @abstractmethod
    def g_function(self):
        """Short-time-step g-function ``(lntts, g)``, on the solver's log-times ``ln(t/t_s)``."""
