"""The multipole method: steady-state resistances of pipes in a grouted borehole.

Claesson, J. and Hellström, G. (2011), "Multipole method to calculate borehole thermal
resistances in a borehole heat exchanger", HVAC&R Research 17(6): 895-911; Hellström, G.
(1991), *Ground heat storage*, Sec. 8.4.3 (after Bennet, Claesson and Hellström 1987).

``N`` pipes with centers ``z_n`` (complex, borehole axis at the origin), outer radii
``r_pn`` and dimensionless fluid-to-grout resistances ``beta_n = 2 pi lambda_b R_pn``
(Eq. 2) sit in a borehole of radius ``r_b`` filled with grout of conductivity ``lambda_b``,
in ground of conductivity ``lambda``.  :func:`resistance_matrix` returns the matrix
``R_hat`` of Eq. 47, ``T_fm - T_b,av = sum_n R_hat[m, n] q_n``, with multipoles up to order
``J`` (``J = 0``: line sources only).  The thermal network follows from its inverse
(Eqs. 48-51), the borehole resistance from Eq. 54.
"""

from __future__ import annotations

from math import comb, pi

import numpy as np

#: Multipole order: Claesson & Hellström (2011, Table 1) reach the exact resistances to three
#: decimals with J = 3.
DEFAULT_ORDER = 3


def _r_hat_0(z, r_p, beta, r_b, k_b, sigma):
    """Eq. 33: the resistances without multipoles (J = 0)."""
    n = z.size
    r_hat = np.empty((n, n))
    for m in range(n):
        for k in range(n):
            if m == k:
                r_hat[m, k] = np.log(r_b / r_p[m]) + beta[m] + sigma * np.log(r_b**2 / (r_b**2 - abs(z[m]) ** 2))
            else:
                r_hat[m, k] = np.log(r_b / abs(z[m] - z[k])) + sigma * np.log(
                    r_b**2 / abs(r_b**2 - np.conj(z[m]) * z[k])
                )
    return r_hat / (2.0 * pi * k_b)


def _f_tilde_coefficients(z, r_p, r_b, k_b, sigma, order):
    """The coefficients of Eq. 34, which depend only on the geometry: ``F = A q + B P + C conj(P)``.

    Returns ``A[m, k, i]``, ``B[m, k, i, j]`` and ``C[m, k, i, j]`` (``k``, ``j`` = 1 ... J, stored
    from 0), so :func:`_f_tilde` is a few tensor contractions per iteration instead of the full
    sum.  The terms are exactly Eq. 34's.
    """
    n = z.size
    zc = np.conj(z)
    A = np.zeros((n, order, n), dtype=complex)
    B = np.zeros((n, order, n, order), dtype=complex)
    C = np.zeros((n, order, n, order), dtype=complex)
    for m in range(n):
        for k in range(1, order + 1):
            for i in range(n):
                image = r_b**2 - z[m] * zc[i]
                a = sigma * r_p[m] ** k * zc[i] ** k / image**k
                if i != m:
                    a += r_p[m] ** k / (z[i] - z[m]) ** k
                A[m, k - 1, i] = a / (2.0 * pi * k_b) / k
                for j in range(1, order + 1):
                    if i != m:
                        B[m, k - 1, i, j - 1] = (
                            comb(j + k - 1, j - 1) * r_p[i] ** j * (-r_p[m]) ** k / (z[m] - z[i]) ** (j + k)
                        )
                    C[m, k - 1, i, j - 1] = sigma * sum(
                        comb(j, jp)
                        * comb(j + k - jp - 1, j - 1)
                        * r_p[i] ** j
                        * r_p[m] ** k
                        * z[m] ** (j - jp)
                        * zc[i] ** (k - jp)
                        / image ** (k + j - jp)
                        for jp in range(min(j, k) + 1)
                    )
    return A, B, C


def _f_tilde(q, P, coefficients):
    """Eq. 34: the Fourier coefficients ``F_m,k[q, P]`` at each pipe, ``k = 1 ... J``."""
    A, B, C = coefficients
    return np.einsum("mki,i->mk", A, q) + np.einsum("mkij,ij->mk", B, P) + np.einsum("mkij,ij->mk", C, np.conj(P))


def _multipoles(q, beta, coefficients, order, tol, max_iter):
    """Eqs. 36-38: the multipole strengths ``P_m,k`` for heat flows ``q``, by iteration."""
    n = q.size
    k = np.arange(1, order + 1)
    factor = -(1.0 - k[None, :] * beta[:, None]) / (1.0 + k[None, :] * beta[:, None])
    P = np.zeros((n, order), dtype=complex)  # Eq. 37
    first_change = None
    for _ in range(max_iter):
        P_next = factor * np.conj(_f_tilde(q, P, coefficients))
        change = np.max(np.abs(P_next - P))
        P = P_next
        if first_change is None:
            first_change = change
        if change <= tol * first_change:
            return P
    raise RuntimeError(f"multipole iteration did not converge in {max_iter} iterations")


def _fluid_temperatures(q, P, z, r_p, r_b, sigma, r_hat_0, order):
    """Eq. 32 with ``T_b,av = 0``."""
    n = z.size
    zc = np.conj(z)
    T = r_hat_0 @ q
    for m in range(n):
        total = 0.0 + 0.0j
        for i in range(n):
            for j in range(1, order + 1):
                if i != m:
                    total += P[i, j - 1] * r_p[i] ** j / (z[m] - z[i]) ** j
                total += sigma * P[i, j - 1] * r_p[i] ** j * zc[m] ** j / (r_b**2 - zc[m] * z[i]) ** j
        T[m] += total.real
    return T


def resistance_matrix(
    z,
    r_p,
    beta,
    r_b: float,
    k_b: float,
    k_s: float,
    order: int = DEFAULT_ORDER,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> np.ndarray:
    """The resistance matrix ``R_hat`` [m.K/W] of Eq. 47, multipoles up to ``order``.

    Column ``n`` is the basic solution with unit heat flow from pipe ``n`` (Eq. 46).
    ``tol`` is the iteration's relative convergence criterion (Eq. 38: ``10^-6``).
    """
    z = np.asarray(z, dtype=complex)
    r_p = np.broadcast_to(np.asarray(r_p, dtype=float), z.shape)
    beta = np.broadcast_to(np.asarray(beta, dtype=float), z.shape)
    _check_geometry(z, r_p, r_b)
    sigma = (k_b - k_s) / (k_b + k_s)  # Eq. 25
    r_hat_0 = _r_hat_0(z, r_p, beta, r_b, k_b, sigma)
    if order == 0:
        return r_hat_0
    coefficients = _f_tilde_coefficients(z, r_p, r_b, k_b, sigma, order)
    columns = []
    for n in range(z.size):
        q = np.zeros(z.size)
        q[n] = 1.0
        P = _multipoles(q, beta, coefficients, order, tol, max_iter)
        columns.append(_fluid_temperatures(q, P, z, r_p, r_b, sigma, r_hat_0, order))
    return np.column_stack(columns)


def _check_geometry(z, r_p, r_b):
    """Eq. 5: the pipes lie inside the borehole and do not overlap."""
    if np.any(np.abs(z) > r_b - r_p + 1e-12):
        raise ValueError("a pipe extends outside the borehole")
    for m in range(z.size):
        for n in range(m + 1, z.size):
            if abs(z[m] - z[n]) < r_p[m] + r_p[n] - 1e-12:
                raise ValueError(f"pipes {m} and {n} overlap")


def borehole_resistance(r_hat: np.ndarray) -> float:
    """Eq. 54: ``R_b = 1 / sum_m K_mb`` with ``K_mb = sum_n R_hat^-1[m, n]`` (all fluids at one temperature)."""
    return 1.0 / float(np.sum(np.linalg.inv(r_hat)))
