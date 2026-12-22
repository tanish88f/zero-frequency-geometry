"""Cross-layer long-run covariance: the estimator, the sign-flip test and the matching construction.

Daily changes are grouped into layers (equities, credit, rates, volatility). Each 252-day window is reduced
to a few principal components per layer, a ridge VAR(1) is fitted, and the long-run covariance
S = (I-A)^-1 Omega (I-A)^-T is compared with the same-day covariance G. `off_mass` is the share of squared
entries that lies between layers.
"""
import numpy as np

LAYERS = {"E": 4, "C": 3, "R": 3, "V": 2}   # principal components kept in each layer
WINDOW, RIDGE, MARGIN = 252, 0.01, 0.02


def off_mask(sizes):
    lab = np.repeat(np.arange(len(sizes)), sizes)
    return lab[:, None] != lab[None, :]


def off_mass(M, mask):
    M2 = np.asarray(M) ** 2
    return (M2 * mask).sum((-2, -1)) / M2.sum((-2, -1))


def factors(win, layer_columns, sizes, centre=True):
    """Standardised principal components, layer by layer. `win` has shape (windows, days, series)."""
    out = []
    for cols, k in zip(layer_columns, sizes):
        Z = win[:, :, cols]
        if centre:
            Z = Z - Z.mean(1, keepdims=True)
        Z = Z / np.sqrt((Z ** 2).mean(1, keepdims=True))
        _, V = np.linalg.eigh(Z.transpose(0, 2, 1) @ Z)
        F = Z @ V[:, :, -k:]
        out.append(F / np.sqrt((F ** 2).mean(1, keepdims=True)))
    return np.concatenate(out, 2)


def covariances(F, ridge=RIDGE, centre=True):
    """Same-day covariance G, long-run covariance S and the largest eigenvalue modulus of A, per window."""
    n, W, N = F.shape
    past, now = F[:, :-1], F[:, 1:]
    XX = past.transpose(0, 2, 1) @ past
    XX = XX + (ridge * np.trace(XX, axis1=1, axis2=2) / N)[:, None, None] * np.eye(N)
    A = np.linalg.solve(XX, past.transpose(0, 2, 1) @ now).transpose(0, 2, 1)
    e = now - past @ A.transpose(0, 2, 1)
    e = e - e.mean(1, keepdims=True) * centre
    omega = e.transpose(0, 2, 1) @ e / (W - 2)
    rho = np.abs(np.linalg.eigvals(A)).max(1)
    A = A * np.minimum(1, (1 - MARGIN) / rho)[:, None, None]
    R = np.linalg.inv(np.eye(N) - A)
    F0 = F - F.mean(1, keepdims=True) * centre
    return F0.transpose(0, 2, 1) @ F0 / (W - 1), R @ omega @ R.transpose(0, 2, 1), rho


def windows(X, ends, W=WINDOW):
    return np.stack([X[t - W:t] for t in ends])


def statistics(F, mask, ridge=RIDGE):
    """The registered statistics for each window."""
    G, S, rho = covariances(F, ridge)
    d = np.sqrt(np.einsum("nii->ni", G))
    iu = np.triu_indices(F.shape[2], 1)
    w = np.linalg.eigvalsh(G)
    return {"off_S": off_mass(S, mask), "off_G": off_mass(G, mask),
            "avg_corr": np.abs(G / d[:, :, None] / d[:, None, :])[:, iu[0], iu[1]].mean(1),
            "pc1": w[:, -1] / w.sum(1), "rho": rho}


def excess(F, mask, ridge=RIDGE):
    """Long-run minus same-day cross-layer share, for each window. Second moments are taken
    about zero, so that flipping the sign of a day cannot change the same-day term."""
    G, S, _ = covariances(F, ridge, centre=False)
    return off_mass(S, mask) - off_mass(G, mask)


def sign_flip_test(F, mask, draws=999, seed=0, ridge=RIDGE):
    """Flip the sign of whole days at random. Every day's outer product is unchanged, so the same-day second
    moments, the principal components and the volatility pattern stay as they are; serial correlation goes.
    Returns the excess per window, the flipped excesses (draws, windows) and the one-sided p-value of the mean."""
    rng = np.random.default_rng(seed)
    obs = excess(F, mask, ridge)
    null = np.array([excess(F * rng.choice([-1.0, 1.0], size=F.shape[:2] + (1,)), mask, ridge) for _ in range(draws)])
    p = (1 + (null.mean(1) >= obs.mean()).sum()) / (draws + 1)
    return obs, null, p


def matched_var(G, S):
    """A stationary VAR(1), x' = A x + noise with covariance Omega, whose covariance is G and whose long-run
    covariance is S. G and S may be any positive definite matrices (Theorem 1)."""
    w, V = np.linalg.eigh(G)
    h, hi = V * np.sqrt(w) @ V.T, V / np.sqrt(w) @ V.T
    P, I = hi @ S @ hi, np.eye(len(G))
    B = np.linalg.solve(P + I, P - I)
    B = (B + B.T) / 2
    A = h @ B @ hi
    omega = h @ (I - B @ B) @ h
    return A, (omega + omega.T) / 2
