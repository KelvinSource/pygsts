"""Numerical Laplace inversion.

Used by Xu & Spitler's Laplace-domain solver: given a transfer function ``F(s)``, recover the
time-domain response.  :func:`rational` is the default; :func:`talbot` is an independent check.

References
----------
Abate, J. and Valko, P. P. (2004). Multi-precision Laplace transform inversion. International
Journal for Numerical Methods in Engineering 60(5): 979-993.

Nakatsukasa, Y., Sete, O. and Trefethen, L. N. (2018). The AAA algorithm for rational
approximation. SIAM Journal on Scientific Computing 40(3): A1494-A1522.
"""

from __future__ import annotations

import numpy as np


def talbot(F, t, M=24):
    """Fixed-Talbot (Abate & Valko 2004) deformed-contour inversion of ``F`` at
    time ``t``.  Robust and accurate for the ``sqrt(s)`` branch-cut transfer
    functions here; one contour (``M`` evaluations of ``F``) per time.
    """
    r = 2.0 * M / (5.0 * t)
    acc = 0.5 * (F(r) * np.exp(r * t)).real  # theta = 0 node (real s)
    for k in range(1, M):
        theta = k * np.pi / M
        cot = 1.0 / np.tan(theta)
        s = r * theta * (cot + 1j)
        sigma = theta + (theta * cot - 1.0) * cot
        acc += (np.exp(t * s) * F(s) * (1.0 + 1j * sigma)).real
    return (r / M) * acc


def rational(H, ts, n_samples=60):
    """AAA rational-approximation inversion of the step response of ``H(s)``.

    Given a transfer function ``H(s)`` regular at ``s = 0`` (e.g. the fluid impedance of Xu &
    Spitler's Laplace solver), fit it once with an AAA (Nakatsukasa et al. 2018) barycentric
    rational approximant over the frequency band mapping to ``ts``, then invert the
    step response ``H(s)/s`` analytically::

        L^-1{H(s)/s}(t) = H(0) + sum_k (r_k / p_k) exp(p_k t)

    with ``(p_k, r_k)`` the stable (left-half-plane) poles/residues of the
    approximant.  Fitting ``H`` rather than ``H/s`` avoids the ``s = 0`` pole; the
    steady value ``H(0)`` is the approximant's, consistent with its poles.  (Not the exact
    ``H(0)``: that includes modes slower than the fitted band, which have not developed by
    ``max(ts)``.)

    ``H`` is called once on the whole ``s``-sample array, so a batched evaluator is
    used directly and the number of cross-section solves is fixed at ``n_samples``,
    independent of the number of output times ``ts`` (fast, free densification).
    Accurate for smooth branch-cut transforms; degrades where an advective
    (fluid-transit) delay is present, which a finite pole set cannot represent.
    Needs scipy>=1.15.

    Parameters
    ----------
    H : callable
        Transfer function ``H(s)``; must accept a complex ndarray of ``s``.
    ts : array_like
        Times (s) at which to return the step response.
    n_samples : int
        Number of ``s``-samples for the AAA fit.

    Returns
    -------
    ndarray
        The step response ``L^-1{H(s)/s}`` at ``ts``.
    """
    try:  # scipy >= 1.15
        from scipy.interpolate import AAA
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("rational inversion needs scipy>=1.15 (scipy.interpolate.AAA)") from exc
    ts = np.asarray(ts, dtype=float)
    # Sample the frequency band mapping to the output times (~1/t), with margin; a
    # tight band keeps the fit robust in n_samples (a wide band wastes poles on the
    # near-constant far field and destabilises the barycentric fit).
    s_samp = np.geomspace(0.3 / ts.max(), 3.0 / ts.min(), n_samples).astype(complex)
    approx = AAA(s_samp, H(s_samp), max_terms=50)  # max_terms guards Froissart doublets
    approx.clean_up()  # drop Froissart doublets
    poles, residues = approx.poles(), approx.residues()
    stable = poles.real < 0.0  # physical poles are strictly LHP
    poles, residues = poles[stable], residues[stable]
    steady = complex(approx(0.0 + 0.0j)).real  # H(0) from the approximant
    rp = residues / poles
    return steady + np.real((rp[None, :] * np.exp(np.outer(ts, poles))).sum(axis=1))
