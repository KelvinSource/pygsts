"""Build bhtypes geometries from the radius/position descriptions these tests were written with."""

from math import atan2, hypot, isclose, pi

from bhtypes import Coaxial, DoubleUTube, SingleUTube, Tube

#: Undisturbed ground temperature for tests that do not use one (STS g-functions do not).
T_GROUND = 10.0


def u_tube(r_in, r_out, k, rho_cp, positions, config="single"):
    """A U-tube with legs at ``positions`` (all at one radius from the axis), as bhtypes.

    ``config``: 'single', 'double_parallel' or 'double_series'. For a double U-tube, the
    first two positions are the inlets (pygfunction's convention): 90 degrees apart means
    adjacent inlets, 180 degrees diagonal.
    """
    offset = hypot(*positions[0])
    assert all(isclose(hypot(*xy), offset, rel_tol=1e-9) for xy in positions), positions
    tube, shank = Tube(2 * r_in, 2 * r_out, k, rho_cp), 2 * (offset - r_out)
    if config == "single":
        return SingleUTube(tube, shank)
    (x0, y0), (x1, y1) = positions[0], positions[1]
    angle = abs((atan2(y1, x1) - atan2(y0, x0) + pi) % (2 * pi) - pi)
    inlets = "adjacent" if isclose(angle, pi / 2, abs_tol=1e-9) else "diagonal"
    return DoubleUTube(tube, shank, inlets=inlets, flow=config.removeprefix("double_"))


def coaxial(r_in_center, r_out_center, r_in_outer, r_out_outer, k_center, k_outer, rho_cp_center, rho_cp_outer):
    """A coaxial exchanger from its four radii, as bhtypes (center pipe inlet)."""
    return Coaxial(
        Tube(2 * r_in_center, 2 * r_out_center, k_center, rho_cp_center),
        Tube(2 * r_in_outer, 2 * r_out_outer, k_outer, rho_cp_outer),
    )
