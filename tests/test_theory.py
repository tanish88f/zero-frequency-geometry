"""Numerical tests of the paper's statements on random models, including the attaining examples."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from theory import (correlation_limits, hedge_gap_bound, horizon_covariance, horizon_limits, interval,  # noqa: E402
                    least_predictability, matched_var, model_predictability, predictability, roots, share_bound)

TOL = 1e-9


def spd(rng, n, floor=0.05):
    M = rng.standard_normal((n, n))
    return M @ M.T + floor * np.eye(n)


def model(rng, n, rho):
    """A random VAR(1) (A not symmetric) with same-day covariance G and predictability rho."""
    G = spd(rng, n)
    K = rng.standard_normal((n, n))
    K *= rho / np.linalg.norm(K, 2)
    h, hi = roots(G)
    A = h @ K @ hi
    R = np.linalg.inv(np.eye(n) - A)
    return G, A, R @ (G - A @ G @ A.T) @ R.T


def whitened(G, S):
    _, hi = roots(G)
    return np.linalg.eigvalsh(hi @ S @ hi)


@pytest.mark.parametrize("seed", range(30))
def test_theorem_1_bounds_hold_for_any_model(seed):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.01, 0.99)
    G, A, S = model(rng, int(rng.integers(1, 7)), rho)
    assert model_predictability(G, A) == pytest.approx(rho)
    p, (a, b) = whitened(G, S), interval(rho)
    assert p.min() >= a * (1 - TOL) and p.max() <= b * (1 + TOL)


@pytest.mark.parametrize("seed", range(20))
def test_theorem_1_converse_and_smallest_predictability(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    G, S = spd(rng, n), spd(rng, n)
    A, omega = matched_var(G, S)
    assert np.linalg.eigvalsh(omega).min() > 0
    g = np.linalg.solve(np.eye(n * n) - np.kron(A, A), omega.ravel()).reshape(n, n)   # solved, not assumed
    assert g == pytest.approx(G, rel=1e-6, abs=1e-6)
    R = np.linalg.inv(np.eye(n) - A)
    assert R @ omega @ R.T == pytest.approx(S, rel=1e-6, abs=1e-6)
    assert A @ G == pytest.approx((A @ G).T, rel=1e-6, abs=1e-6)                      # reversible
    best = least_predictability(G, S)
    assert model_predictability(G, A) == pytest.approx(best)
    a, b = interval(best)
    assert min(whitened(G, S).min() - a, b - whitened(G, S).max()) == pytest.approx(0, abs=1e-6)


def test_predictability_estimate_approaches_the_model_value():
    rng = np.random.default_rng(1)
    G, A, _ = model(rng, 3, 0.6)
    e = rng.standard_normal((200000, 3)) @ np.linalg.cholesky(G - A @ G @ A.T).T
    x = np.zeros_like(e)
    for t in range(1, len(x)):
        x[t] = A @ x[t - 1] + e[t]
    assert predictability(x[100:]) == pytest.approx(0.6, abs=0.01)


@pytest.mark.parametrize("r, rho", [(0.3, 0.1), (0.3, 0.5), (-0.6, 0.4), (0.0, 0.7)])
def test_corollary_2_correlations(r, rho):
    G = np.array([[1, r], [r, 1]])
    u = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    k = interval(rho)[1]
    reached = []
    for p in ((1 / k, k), (k, 1 / k)):
        h, _ = roots(G)
        S = h @ (u * p) @ u.T @ h
        reached.append(S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]))
    assert reached == pytest.approx(correlation_limits(r, rho))
    low, high = correlation_limits(r, rho)
    rng = np.random.default_rng(2)
    for _ in range(3000):                                  # models with more series, general A
        G3, _, S3 = model(rng, 3, rho)
        d, c = np.sqrt(np.diag(G3))[:2], np.sqrt(np.diag(S3))[:2]
        rg, rs = G3[0, 1] / d.prod(), S3[0, 1] / c.prod()
        lo, hi = correlation_limits(rg, rho)
        assert lo - TOL <= rs <= hi + TOL
    assert low < r < high


def test_corollary_3_share():
    rng = np.random.default_rng(3)
    sizes = [3, 2, 2]
    layer = np.repeat(range(3), sizes)
    cross = layer[:, None] != layer[None, :]
    for _ in range(2000):
        rho = rng.uniform(0.01, 0.95)
        G, _, S = model(rng, 7, rho)
        r0 = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                _, hi = roots(G[np.ix_(layer == i, layer == i)])
                _, hj = roots(G[np.ix_(layer == j, layer == j)])
                r0 = max(r0, np.linalg.norm(hi @ G[np.ix_(layer == i, layer == j)] @ hj, 2))
        assert (S**2)[cross].sum() / (S**2).sum() <= share_bound(3, rho, min(r0, 1 - 1e-12)) + TOL
    rho = 0.5                                              # attained: two equal layers, no same-day link
    c, d = (1 + rho**2) / (1 - rho**2), 2 * rho / (1 - rho**2)
    assert d**2 / (c**2 + d**2) == pytest.approx(share_bound(2, rho))
    S = np.block([[c * np.eye(2), d * np.eye(2)], [d * np.eye(2), c * np.eye(2)]])
    assert least_predictability(np.eye(4), S) == pytest.approx(rho)


def test_corollary_4_hedge_ratio():
    rng = np.random.default_rng(4)
    for _ in range(3000):
        rho = rng.uniform(0.01, 0.95)
        G, _, S = model(rng, int(rng.integers(2, 5)), rho)
        ratio = np.sqrt(G[0, 0] - G[0, 1]**2 / G[1, 1]) / np.sqrt(G[1, 1])
        assert abs(S[0, 1] / S[1, 1] - G[0, 1] / G[1, 1]) <= hedge_gap_bound(rho, ratio) * (1 + TOL)
    rho = 0.4                                              # attained by a reversible model
    k = interval(rho)[1]
    s = 2 / (k + 1 / k)
    c = np.sqrt((k - s) * (s - 1 / k))
    G = np.eye(2)
    S = np.array([[k + 1 / k - s, c], [c, s]])
    assert least_predictability(G, S) == pytest.approx(rho)
    assert abs(S[0, 1] / S[1, 1]) == pytest.approx(hedge_gap_bound(rho, 1.0))


@pytest.mark.parametrize("h, rho", [(2, 0.5), (3, 0.9), (5, 0.6), (20, 0.3), (60, 0.8)])
def test_theorem_2_every_horizon(h, rho):
    m, M = horizon_limits(rho, h)
    rng = np.random.default_rng(h)
    for _ in range(300):
        G, A, _ = model(rng, int(rng.integers(1, 5)), rho)
        p = whitened(G, horizon_covariance(G, A, h)[-1])
        assert p.min() >= m * (1 - 1e-6) and p.max() <= M * (1 + 1e-9)
    one = np.eye(1)
    assert horizon_covariance(one, rho * one, h)[-1][0, 0] == pytest.approx(M)
    z = rho * np.exp(1j * np.linspace(0, np.pi, 4001))
    k = np.arange(1, h)
    f = 1 + 2 * ((1 - k / h) * np.real(z[:, None] ** k)).sum(axis=1)
    t = np.angle(z[f.argmin()])
    R = rho * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    assert horizon_covariance(np.eye(2), R, h)[-1] == pytest.approx(m * np.eye(2), rel=1e-6, abs=1e-9)


def test_lower_horizon_constant_is_off_the_real_axis():
    m, _ = horizon_limits(0.9, 3)
    assert m == pytest.approx(0.12667, abs=1e-5)
    assert 1 + 4 / 3 * -0.9 + 2 / 3 * 0.81 == pytest.approx(0.34)


@pytest.mark.parametrize("seed", range(10))
def test_proposition_1_blocks(seed):
    rng = np.random.default_rng(seed)
    n, p = 2, int(rng.integers(2, 4))
    while True:                                            # a stable VAR(p) in companion form
        F = rng.standard_normal((n, n * p)) / (n * p)
        C = np.vstack([F, np.eye(n * (p - 1), n * p)])
        if np.abs(np.linalg.eigvals(C)).max() < 0.95:
            break
    Q = np.zeros((n * p, n * p))
    Q[:n, :n] = spd(rng, n, 0.2)
    V = np.linalg.solve(np.eye((n * p) ** 2) - np.kron(C, C), Q.ravel()).reshape(n * p, n * p)
    lags = [V[:n, :n]]
    term = V
    for _ in range(2 * p + 8):
        term = C @ term
        lags.append(term[:n, :n])
    total = np.linalg.inv(np.eye(n) - F.reshape(n, p, n).sum(axis=1))
    S = total @ Q[:n, :n] @ total.T
    for m in range(p, p + 3):
        gam = lambda h: lags[h] if h >= 0 else lags[-h].T
        now = np.block([[gam(i - j) for j in range(m)] for i in range(m)])
        next_ = np.block([[gam(m + i - j) for j in range(m)] for i in range(m)])
        _, wi = roots((now + now.T) / 2)
        rho_m = np.linalg.norm(wi @ next_ @ wi, 2)
        assert rho_m < 1
        Sigma = sum(gam(i - j) for i in range(m) for j in range(m)) / m
        q = whitened((Sigma + Sigma.T) / 2, S)
        a, b = interval(rho_m)
        assert q.min() >= a * (1 - 1e-8) and q.max() <= b * (1 + 1e-8)


def test_first_order_is_needed():
    """X_t = X_{t-2}/2 + noise: yesterday predicts nothing, the long-run variance is three times the daily one."""
    phi = 0.5
    daily, long_run = 1 / (1 - phi**2), 1 / (1 - phi) ** 2
    assert long_run / daily == pytest.approx(3)
    assert interval(0.0) == (1.0, 1.0)
