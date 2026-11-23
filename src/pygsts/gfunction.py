"""g-functions on Eskilson's ``ln(t/t_s)`` axis: the convention every method follows, and the
stitch that joins a short-time (STS) branch to a long-time (LTS) one.

**Convention.**  ``t_s = H^2/(9 alpha)`` (Eskilson 1987), and the STS g-function is
``g = 2 pi k_s (dT_fluid/q' - R_b*)`` (Xu & Spitler 2006; :func:`package`).

**Time grid.**  A simulator builds one Claesson & Javed (2012) load-aggregation grid from
one minute (pygfunction's ``ClaessonJaved(60, t_max)``; :func:`claesson_javed_times`), and
computes each branch on part of it:

- the STS on the grid up to the end of the short-time range: the default grid of
  :func:`pygsts.sts_g_function`;
- the LTS on the grid past one hour (pygfunction's g-function is not stable at shorter times).

:func:`stitch` then gives ``g`` on the whole grid, ready for the load aggregation.

**Stitching** (:func:`stitch`).  Joins the short-time (borehole-internal) g-function from pygsts to the long-time
(finite-line-source, finite-length) g-function, e.g. pygfunction's.

**Lineage / attribution.**  Stitching a short-time-step g-function onto a
line-source long-time g-function is the approach of Yavuzturk & Spitler (1999),
Claesson & Javed (2011), and Li et al. (2014).  It is *not* the method of Laferriere
et al. (2018), who keep the borehole out of the g-function (a pure FLS g coupled to a
borehole-interior resistance-capacitance network).

**How the join works.**  Both branches are the borehole-wall temperature response
``2 pi k_s dT_wall/q'``.  The FLS long-time g-function is the accurate reference once the
borehole interior has reached steady state, so it is **left unchanged**.  When that happens
depends on the grout, pipe and fluid as well as the soil: typically around
``Fo = alpha t/r_b^2 ~ 50-200``, well after Eskilson's (1987) borehole time
``t_b = 5 r_b^2/alpha``, the line source's lower limit.  The stitch therefore finds where the
branches actually *cross* and switches there: STS below it, LTS above it -- **no correction
to either branch**.  Because the two curves are
equal at the crossover, the join is continuous.

**Fixed vs adaptive handoff.**  Yavuzturk & Spitler (1999) handed off at a *fixed*
time (~200 h): they combined their STS with Eskilson's (1987) LTS g-functions in a
pre-computed table-lookup form (as in EED), which could not be evaluated on demand, so
the handoff was pinned to the table's short-time edge and the combined curve was read
by linear interpolation.  pygsts instead computes the LTS on demand (pygfunction /
Cimmino), so it can place the handoff *adaptively* at the actual STS<->LTS crossover for the specific geometry -- giving a
zero seam gap rather than accepting the small mismatch a fixed handoff leaves.

**The caller computes the branches.**  :func:`stitch` is the pure join: given an STS
branch and an LTS branch, each an ``(lntts, g)`` pair, it switches from one to the other.
The two change on different time scales -- the STS with the mass flow rate, the LTS only
with the field and the ground -- so a simulator computes the LTS once (e.g. pygfunction's
g-function of the field), recomputes the STS when the flow changes
(:func:`pygsts.sts_g_function`), and re-``stitch``-es, a cheap array operation.  Use the
same ``t_s`` for both branches.

**Variable flow rate (important).**  Re-``stitch``-ing on each flow change and feeding
the combined g to the load aggregation is Cimmino's (2024) *non-stationary combination*
-- a documented approximation acceptable for a single borehole (the flow dependence is
confined to the short-memory borehole interior).  The more accurate and cheaper path
keeps the flow-independent LTS fixed in the aggregation and updates only the effective
borehole resistance ``R_b*(m)`` at the current step (``T_fluid = T_wall + q' R_b*(m)``);
use :func:`pygsts.effective_borehole_resistance` for that.

**Bore fields.**  The LTS branch may be a whole field's g-function, stitched onto the STS
branch of one borehole.  This relies on the boreholes not interacting before the handoff, the
basis of the short-time-step g-function (Yavuzturk & Spitler 1999): boreholes ``B`` apart
start to interact on the time scale ``B^2/alpha``, long after the crossover for typical
spacings.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


def t_s(H, alpha_soil):
    """Eskilson time scale ``H^2 / (9 alpha)`` [s]."""
    return H**2 / (9.0 * alpha_soil)


def package(dT_fluid, R_b_star, k_soil):
    """Assemble the g-function in the Xu & Spitler convention::

    g = 2 pi k_soil ( dT_fluid / q' - R_b* )
    """
    return 2.0 * np.pi * k_soil * (dT_fluid - R_b_star)


def claesson_javed_times(dt, t_max, cells_per_level=5):
    """Claesson & Javed's (2012) geometrically expanding time grid [s], up to ``t_max``.

    Cells of width ``dt``, doubling every ``cells_per_level`` cells; the times are the cell
    ends, those not past ``t_max``.  The same construction as pygfunction's
    ``time_ClaessonJaved``, so a grid with a larger ``t_max`` starts with these points.
    """
    widths = []
    t, i = 0.0, 0
    while True:
        i += 1
        width = 2.0 ** (np.ceil(i / cells_per_level) - 1) * dt
        if t + width > t_max:
            return np.cumsum(widths)
        t += width
        widths.append(width)


class StitchWarning(UserWarning):
    """The STS and LTS branches did not cross; :func:`stitch` joined them where they come closest.

    The result is still returned (``crossed=False``, with the seam gap in ``mismatch``).  A
    caller that wants a hard stop can escalate it::

        warnings.simplefilter("error", pygsts.StitchWarning)
    """


@dataclass
class FullScaleGFunction:
    """Stitched short- + long-time g-function.

    Attributes
    ----------
    lntts : ndarray
        Non-dimensional log-times ``ln(t / t_s)`` of the combined g (the union of the
        STS and LTS branch grids).
    g : ndarray
        The stitched full-time-scale g-function (STS below the crossover, the
        unmodified LTS above it).
    transition : float
        ``lntts`` of the STS<->LTS crossover, where the branches are equal and the
        curve switches from STS to LTS.
    mismatch : float
        ``|g_sts - g_lts|`` at the crossover -- the seam gap (near zero when the two
        branches cross cleanly; a validation of the join).
    crossed : bool or None
        ``handoff="crossover"``: whether the branches crossed.  ``False`` means the join is
        at their closest approach, with a seam gap of ``mismatch`` (a :class:`StitchWarning`
        was issued).  ``None`` for ``handoff="lts_start"``, a fixed handoff.
    """

    lntts: np.ndarray
    g: np.ndarray
    transition: float
    mismatch: float
    crossed: bool | None = None

    def __call__(self, lntts):
        """Evaluate the stitched g at ``lntts`` (scalar or array) -- the object *is*
        the composite g-function.

        Linear interpolation on ``(self.lntts, self.g)`` (``np.interp``, a stateless
        call clamped to the endpoint values outside the grid).  So a load-aggregation
        / convolution simulator can compute the composite g once per mass flow rate,
        cache the object, and call it directly each step::

            g = stitch(sts, lts)                    # g is callable
            delta_T = (dq / H / two_pi_k) @ g(np.log(tau / t_s))
        """
        return np.interp(lntts, self.lntts, self.g)


HANDOFFS = ("crossover", "lts_start")


def _stitch_at_lts_start(lntts_sts, g_sts, lntts_lts, g_lts):
    """Fixed handoff at the LTS start: every STS point up to and including the first LTS
    time, then every LTS point -- the two branch grids concatenated, with no
    interpolation onto a common grid."""
    start = float(lntts_lts.min())
    keep = lntts_sts <= start
    lntts = np.concatenate((lntts_sts[keep], lntts_lts))
    g = np.concatenate((g_sts[keep], g_lts))
    mismatch = abs(float(np.interp(start, lntts_sts, g_sts) - np.interp(start, lntts_lts, g_lts)))
    return FullScaleGFunction(lntts=lntts, g=g, transition=start, mismatch=mismatch)


def stitch(sts, lts, *, handoff="crossover", max_mismatch=None):
    """Stitch a short-time branch onto a long-time branch.

    With ``handoff="crossover"`` (default), finds where the STS and LTS branches cross
    and switches: STS below the crossover, the **unmodified** LTS above it.  The LTS
    (FLS) is the accurate long-time reference and is never shifted; the two branches
    are equal at the crossover, so the join is continuous.  If they do not cross in the
    region where both are defined (an STS branch that ends too early, an LTS that starts too
    late, or inconsistent branches), it switches at their closest approach and issues a
    :class:`StitchWarning` giving the seam gap; the result has ``crossed=False`` and the gap
    in ``mismatch``, so a caller can check it without catching warnings.  It does not raise
    unless asked to (``max_mismatch``): a doubtful join is reported, not fatal.

    With ``handoff="lts_start"``, hands off at the first LTS time instead, the fixed
    handoff of Yavuzturk & Spitler (1999): STS points up to the start of
    the LTS grid, then the LTS points, with no interpolation onto a common grid.

    Parameters
    ----------
    sts, lts : (ndarray, ndarray)
        The short-time and long-time branches as ``(lntts, g)`` pairs, each sorted by
        ``lntts``, on the same ``t_s``: typically parts of one load-aggregation grid (see
        :mod:`pygsts.gfunction`).  The LTS is flow-independent; recompute only ``sts`` when the mass
        flow rate changes and re-``stitch`` (a cheap array operation).
    handoff : {'crossover', 'lts_start'}
        Where to switch from STS to LTS (see above).
    max_mismatch : float or None
        ``handoff="crossover"`` only, opt-in: when the branches do not cross, raise
        ``ValueError`` if the seam gap ``|g_sts - g_lts|`` exceeds it (``1e-2`` is about 1%
        of g near the handoff).  Default ``None``: never raise, warn.

    Returns
    -------
    FullScaleGFunction
    """
    if handoff not in HANDOFFS:
        raise ValueError(f"handoff must be one of {HANDOFFS}, got {handoff!r}")
    lntts_sts, g_sts = np.asarray(sts[0], float), np.asarray(sts[1], float)
    lntts_lts, g_lts = np.asarray(lts[0], float), np.asarray(lts[1], float)
    if max_mismatch is not None and not max_mismatch >= 0:
        raise ValueError(f"max_mismatch must be non-negative or None, got {max_mismatch!r}")
    if handoff == "lts_start":
        return _stitch_at_lts_start(lntts_sts, g_sts, lntts_lts, g_lts)

    # region where both branches are defined
    common_lo = max(lntts_sts.min(), lntts_lts.min())
    common_hi = min(lntts_sts.max(), lntts_lts.max())
    lntts = np.union1d(lntts_sts, lntts_lts)
    search = lntts[(lntts >= common_lo) & (lntts <= common_hi)]
    if search.size < 2:
        raise ValueError("branches share < 2 grid points in the crossover search region; extend the STS/LTS ranges")

    # crossover: the (interpolated) zero of d = g_sts - g_lts.  d rises monotonically
    # from negative (STS below the line source while the borehole interior settles) through
    # zero to positive, so there is a single clean crossing, at a time set by the grout, pipe
    # and fluid.
    d = np.interp(search, lntts_sts, g_sts) - np.interp(search, lntts_lts, g_lts)
    sign_change = np.where(np.diff(np.signbit(d)))[0]
    if sign_change.size:
        k = int(sign_change[0])
        transition = float(search[k] - d[k] * (search[k + 1] - search[k]) / (d[k + 1] - d[k]))
    else:
        closest = int(np.argmin(np.abs(d)))
        transition, gap = float(search[closest]), abs(float(d[closest]))
        where = (
            f"STS and LTS do not cross in the search region "
            f"(ln(t/t_s) {search[0]:.3f} to {search[-1]:.3f}); their closest approach is at "
            f"ln(t/t_s) = {transition:.3f}, with a seam gap of {gap:.3g} in g"
        )
        hint = (
            "Check that both branches use the same t_s, that the STS branch reaches past the "
            "crossover (around Fo = alpha t/r_b^2 ~ 50-200), and that the LTS starts below it."
        )
        if max_mismatch is not None and gap > max_mismatch:
            raise ValueError(f"{where}, more than max_mismatch={max_mismatch:g}. {hint}")
        warnings.warn(f"{where}; switching there. {hint}", StitchWarning, stacklevel=2)
    return _switch(lntts_sts, g_sts, lntts_lts, g_lts, transition, crossed=bool(sign_change.size))


def _switch(lntts_sts, g_sts, lntts_lts, g_lts, transition, crossed):
    """STS below ``transition``, the unmodified LTS from it, on the union of both grids."""
    lntts = np.union1d(lntts_sts, lntts_lts)
    lntts = lntts[(lntts <= lntts_sts.max()) | (lntts >= transition)]
    mismatch = abs(float(np.interp(transition, lntts_sts, g_sts) - np.interp(transition, lntts_lts, g_lts)))

    # switch: STS below the transition, LTS above -- the LTS is NOT modified.
    g = np.where(
        lntts < transition,
        np.interp(lntts, lntts_sts, g_sts),
        np.interp(lntts, lntts_lts, g_lts),
    )

    return FullScaleGFunction(lntts=lntts, g=g, transition=transition, mismatch=mismatch, crossed=crossed)
