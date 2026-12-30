"""bhresist backend: borehole resistances from ``bhresist``.

:class:`BhresistResistance` covers single U-tubes, parallel double U-tubes and coaxial
exchangers. It builds the ``bhresist`` borehole once (:attr:`BhresistResistance.bhr`) and
returns the two resistances the Xu & Spitler core needs, at any flow and temperature:

- ``R_b*`` -- the effective borehole resistance, ``calc_bh_resist(m_flow, T)``, for a
  uniform borehole-wall temperature (Hellström 1991, Eq. 8.87).
- ``R_conv`` -- the convective resistance between the ground-coupled fluid and its pipe wall,
  for the core's convection layer.  Xu & Spitler (2006, Eq. 5) define it as what the films add
  to the local borehole resistance, ``R_BH - R_TG``; ``bhresist`` does not give ``R_b``
  without the films, so it is approximated by the films in parallel (exact for the line-source
  multipole order ``J = 0``, and for the coaxial annulus):

  ========================  =========================================================
  single U-tube             ``calc_fluid_resist / 2`` -- one leg's film, two legs in
                            parallel
  double U-tube (parallel)  ``calc_fluid_resist / 4`` -- one leg's film at half the
                            flow, four legs in parallel
  coaxial                   ``calc_fluid_pipe_resist - calc_pipe_cond_resist`` -- the
                            film on the inside of the outer pipe only (the inner annulus
                            surface faces the center pipe, not the ground)
  ========================  =========================================================

``bhresist`` models double U-tubes in parallel only, so series double U-tubes are rejected
rather than silently computed as parallel. ``bhresist`` is an optional dependency:
``pip install pygsts[bhresist]``.
"""

from __future__ import annotations

from bhtypes import Coaxial, DoubleUTube, SingleUTube

from ..fluid import scp_fluid

BOUNDARY_CONDITION = "UNIFORM_BOREHOLE_WALL_TEMP"  # Hellström (1991), Eq. 8.87
SUPPORTED = "single U-tubes, parallel double U-tubes and coaxial exchangers"


def _bhr_borehole():
    try:
        from bhr.borehole import Borehole
    except ImportError as error:
        raise ImportError(
            "the 'bhresist' resistance source needs the optional bhresist package, which could not be "
            f"imported ({error}). Install it with: pip install 'pygsts[bhresist]' (pygsts is tested "
            "against bhresist 0.4.0), or use the default source='multipole', which needs no extra package."
        ) from error
    return Borehole()


def _u_tube_args(pipe: SingleUTube | DoubleUTube) -> dict:
    args = {
        "pipe_outer_diameter": pipe.tube.outer_diameter_m,
        "pipe_dimension_ratio": pipe.tube.dimension_ratio,
        "shank_space": pipe.leg_offset_m,  # bhresist: borehole axis to leg center
        "pipe_conductivity": pipe.tube.thermal_conductivity_w_per_m_k,
    }
    if isinstance(pipe, DoubleUTube):
        args["pipe_inlet_arrangement"] = pipe.inlets.upper()
    return args


def _pipe_args(pipe) -> dict:
    """bhresist's names for the pipe's dimensions and conductivities."""
    if isinstance(pipe, Coaxial):
        return {
            "outer_pipe_outer_diameter": pipe.outer.outer_diameter_m,
            "outer_pipe_dimension_ratio": pipe.outer.dimension_ratio,
            "outer_pipe_conductivity": pipe.outer.thermal_conductivity_w_per_m_k,
            "inner_pipe_outer_diameter": pipe.center.outer_diameter_m,
            "inner_pipe_dimension_ratio": pipe.center.dimension_ratio,
            "inner_pipe_conductivity": pipe.center.thermal_conductivity_w_per_m_k,
        }
    return _u_tube_args(pipe)


def bhresist_args(bhe) -> dict:
    """Keyword arguments for bhresist's ``Borehole.init_*_borehole``, all but the fluid and boundary condition."""
    return {
        **_pipe_args(bhe.pipe),
        "length": bhe.borehole.length_m,
        "borehole_diameter": bhe.borehole.diameter_m,
        "grout_conductivity": bhe.grout.thermal_conductivity_w_per_m_k,
        "soil_conductivity": bhe.soil.thermal_conductivity_w_per_m_k,
    }


def init_method(pipe) -> str:
    """Name of the bhresist ``Borehole`` method that takes :func:`bhresist_args`."""
    if isinstance(pipe, Coaxial):
        return "init_coaxial_borehole"
    if isinstance(pipe, DoubleUTube):
        return "init_double_u_borehole"
    return "init_single_u_borehole"


def supports(pipe) -> bool:
    """Whether ``resistance='bhresist'`` is available for this pipe geometry."""
    if isinstance(pipe, DoubleUTube):
        return pipe.flow == "parallel"
    return isinstance(pipe, SingleUTube | Coaxial)


def _configure(bhe, fluid):
    """A ``bhresist`` borehole for the heat exchanger ``bhe``."""
    pipe = bhe.pipe
    if isinstance(pipe, DoubleUTube) and pipe.flow == "series":
        raise ValueError(
            "bhresist models double U-tubes in parallel only; use resistance='multipole' for series double U-tubes"
        )
    if not supports(pipe):
        raise ValueError(f"bhresist resistances are implemented for {SUPPORTED} only")
    bhr = _bhr_borehole()
    getattr(bhr, init_method(pipe))(**bhresist_args(bhe), boundary_condition=BOUNDARY_CONDITION, fluid=scp_fluid(fluid))
    return bhr


class BhresistResistance:
    """bhresist resistances for one borehole, at any flow and fluid temperature.

    Parameters
    ----------
    bhe : bhtypes ``BoreholeHeatExchanger``
        With a ``SingleUTube``, a ``DoubleUTube`` (``flow='parallel'``) or a ``Coaxial`` pipe.
    fluid : SecondaryCoolantProps fluid
        Passed to ``bhresist``, which evaluates its properties at the temperature given to
        each call.
    """

    source = "bhresist"

    def __init__(self, bhe, fluid):
        self.pipe = bhe.pipe
        self.bhr = _configure(bhe, fluid)

    def effective(self, m_flow: float, temperature: float) -> float:
        return self.bhr.calc_bh_resist(m_flow, temperature)

    def convective(self, m_flow: float, temperature: float) -> float:
        if isinstance(self.pipe, Coaxial):
            return self.bhr.calc_fluid_pipe_resist(m_flow, temperature) - self.bhr.calc_pipe_cond_resist()
        legs = 2.0 if isinstance(self.pipe, SingleUTube) else 4.0
        return self.bhr.calc_fluid_resist(m_flow, temperature) / legs
