"""The statements of the paper as functions.

X_t = A X_{t-1} + e_t is a stationary vector autoregression with same-day covariance G and long-run covariance
S = (I-A)^-1 Omega (I-A)^-T. Its predictability is rho = ||G^-1/2 A G^1/2||, the largest canonical correlation
between X_{t-1} and X_t.
"""
import numpy as np


def roots(G):
    """Symmetric square root of a positive definite matrix, and its inverse."""
    w, V = np.linalg.eigh(G)
    return V * np.sqrt(w) @ V.T, V / np.sqrt(w) @ V.T


def predictability(X):
    """Largest canonical correlation between X[t-1] and X[t]. Second moments about zero: demean X first."""
    past, now = np.linalg.qr(X[:-1])[0], np.linalg.qr(X[1:])[0]
    return float(np.linalg.norm(past.T @ now, 2))


def model_predictability(G, A):
    h, hi = roots(G)
    return float(np.linalg.norm(hi @ A @ h, 2))


def interval(rho):
    """Theorem 1: the long-run covariance lies between these two multiples of the same-day one."""
    return (1 - rho) / (1 + rho), (1 + rho) / (1 - rho)


def matched_var(G, S):
    """The reversible VAR(1), x' = A x + noise with covariance Omega, whose covariance is G and whose long-run
    covariance is S. G and S may be any positive definite matrices (Theorem 1)."""
    h, hi = roots(G)
    P, I = hi @ S @ hi, np.eye(len(G))
    B = np.linalg.solve(P + I, P - I)
    B = (B + B.T) / 2
    A = h @ B @ hi
    omega = h @ (I - B @ B) @ h
    return A, (omega + omega.T) / 2


def least_predictability(G, S):
    """The smallest predictability of any VAR(1) with same-day covariance G and long-run covariance S."""
    _, hi = roots(G)
    p = np.linalg.eigvalsh(hi @ S @ hi)
    return float(np.max(np.abs(p - 1) / (p + 1)))


def correlation_limits(r, rho):
    """Lowest and highest long-run correlation of two series with same-day correlation r."""
    z, step = np.arctanh(r), 2 * np.arctanh(rho)
    return np.tanh(z - step), np.tanh(z + step)


def horizon_limits(rho, h, grid=4001):
    """Minimum and maximum of Re F_h(z) = 1 + 2 sum_{k<h} (1 - k/h) Re z^k over |z| = rho (Theorem 2)."""
    z = rho * np.exp(1j * np.linspace(0, np.pi, grid))
    total, power = np.ones(grid), np.ones(grid, dtype=complex)
    for k in range(1, h):
        power = power * z
        total += 2 * (1 - k / h) * power.real
    return float(total.min()), float(total.max())


def horizon_covariance(G, A, days):
    """Covariance of h-day sums divided by h, for h = 1..days."""
    lag, total, tilt, out = G.copy(), G.copy(), np.zeros_like(G), []
    for h in range(1, days + 1):
        out.append((h * total - tilt) / h)               # sum over |l| < h of (1 - |l|/h) Gamma(l)
        lag = A @ lag
        total, tilt = total + lag + lag.T, tilt + h * (lag + lag.T)
    return np.array(out)


def share_bound(K, rho, same_day=0.0):
    """Upper bound on the cross-layer share of the long-run covariance, for K layers whose largest same-day canonical
    correlation between two layers is `same_day` (Corollary 3)."""
    q = correlation_limits(same_day, rho)[1]
    return (K - 1) * q**2 / (1 + (K - 1) * q**2)


def hedge_gap_bound(rho, ratio):
    """|long-run hedge ratio - same-day ratio| at most this; `ratio` is sigma_u / sigma_b (Corollary 4)."""
    return ratio * 2 * rho / (1 - rho**2)
