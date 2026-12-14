"""Greedy swap search: the cheap baseline that any QUBO solver must beat (week-5 finding)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "03_selection_qubo"))
from solvers import _sym  # noqa: E402


def swap_descent(Q, c, x, max_pass=10000):
    """From a start mask, repeatedly apply the best single swap (one selected variable off, one
    unselected on) while it lowers the QUBO energy. Keeps the number of selected variables."""
    W, d = _sym(Q)
    x = np.asarray(x, float).copy()
    g = W @ x
    for _ in range(max_pass):
        f = d + g
        on, off = np.flatnonzero(x > 0), np.flatnonzero(x == 0)
        if len(on) == 0 or len(off) == 0:
            break
        S = -f[on][:, None] + f[off][None, :] - W[np.ix_(on, off)]
        k = np.unravel_index(np.argmin(S), S.shape)
        if S[k] >= -1e-12:
            break
        u, v = on[k[0]], off[k[1]]
        x[u], x[v] = 0.0, 1.0
        g += W[:, v] - W[:, u]
    return x.astype(np.int8)
