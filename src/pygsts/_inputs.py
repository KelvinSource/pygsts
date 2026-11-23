"""Internal adapters between the input types and the models.

Inputs are a BHTypes ``BoreholeHeatExchanger`` and a SecondaryCoolantProps fluid (BHTypes leaves fluids out; see
:mod:`pygsts.fluid`).  pygsts re-exports none of them; this module holds what the models share
in checking them.
"""

from __future__ import annotations

from bhtypes import Borehole, BoreholeHeatExchanger, DoubleUTube, SingleUTube

UTube = SingleUTube | DoubleUTube


def check_heat_exchanger(bhe) -> BoreholeHeatExchanger:
    """``bhe`` if it is a BHTypes ``BoreholeHeatExchanger``; a ``TypeError`` that says what to pass otherwise."""
    if not isinstance(bhe, BoreholeHeatExchanger):
        if isinstance(bhe, Borehole) or (hasattr(bhe, "H") and hasattr(bhe, "r_b")):
            hint = " (a borehole? pass bhtypes.BoreholeHeatExchanger(borehole, pipe, grout, soil))"
        else:
            hint = ""
        raise TypeError(f"bhe must be a bhtypes BoreholeHeatExchanger, got {type(bhe).__name__}{hint}")
    return bhe
