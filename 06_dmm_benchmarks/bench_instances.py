"""
Reproducible hard benchmark instances for the DMM (week 6). Every instance is a QUBO
(upper-triangular Q, constant c) so all solvers share one energy; the DMM runs on its exact
weighted MAX-2-SAT encoding (week-3 qubo.to_max2sat, verified by exhaustive tests).

Families (the seed fixes each instance, so anyone can regenerate them):
  sg3d_L    3D Edwards-Anderson spin glass, +-1 couplings, periodic L x L x L lattice
            (the benchmark used for DMMs by Sheldon, Traversa & Di Ventra, PRE 2019)
  sk_n      Sherrington-Kirkpatrick: dense Gaussian couplings on n spins
  max2sat_n random weighted MAX-2-SAT, n variables, 8n clauses, weights 1..10 (over-constrained)
"""
import numpy as np


def ising_to_qubo(J, h=None):
    """E(s) = sum_{u<v} J_uv s_u s_v + sum h_u s_u, s = 2x - 1  ->  x^T Q x + c (Q upper triangular)."""
    n = J.shape[0]
    J = np.triu(J, 1)
    h = np.zeros(n) if h is None else h
    Q = 4 * J
    lin = 2 * h - 2 * (J.sum(1) + J.sum(0))
    Q[np.diag_indices(n)] = lin
    c = J.sum() - h.sum()
    return Q, float(c)


def sg3d(L, seed):
    rng = np.random.default_rng(seed)
    n = L ** 3
    idx = np.arange(n).reshape(L, L, L)
    J = np.zeros((n, n))
    for ax in range(3):
        nb = np.roll(idx, -1, axis=ax)
        a, b = idx.ravel(), nb.ravel()
        w = rng.choice([-1.0, 1.0], size=n)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        J[lo, hi] += w
    return ising_to_qubo(J)


def sk(n, seed):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.normal(size=(n, n)), 1) / np.sqrt(n)
    return ising_to_qubo(J)


def max2sat(n, seed, ratio=8):
    """Violated-weight QUBO of random 2-clauses (x_a or x_b with random signs)."""
    rng = np.random.default_rng(seed)
    m = ratio * n
    Q = np.zeros((n, n))
    c = 0.0
    for _ in range(m):
        a, b = rng.choice(n, 2, replace=False)
        sa, sb = rng.choice([1, -1], 2)
        w = float(rng.integers(1, 11))
        # violated iff literal a false and literal b false: (1-la)(1-lb), la = x or 1-x
        # write la = pa + qa*x with (pa, qa) = (0, 1) for x, (1, -1) for not-x
        pa, qa = (0.0, 1.0) if sa > 0 else (1.0, -1.0)
        pb, qb = (0.0, 1.0) if sb > 0 else (1.0, -1.0)
        # (1-pa-qa xa)(1-pb-qb xb)
        A, B = 1 - pa, 1 - pb
        c += w * A * B
        Q[a, a] += w * (-qa * B)
        Q[b, b] += w * (-qb * A)
        i, j = min(a, b), max(a, b)
        Q[i, j] += w * qa * qb
    return Q, c


FAMILIES = {
    "sg3d_6": lambda s: sg3d(6, s), "sg3d_8": lambda s: sg3d(8, s), "sg3d_10": lambda s: sg3d(10, s),
    "sk_128": lambda s: sk(128, s), "sk_256": lambda s: sk(256, s),
    "max2sat_200": lambda s: max2sat(200, s), "max2sat_400": lambda s: max2sat(400, s),
}
