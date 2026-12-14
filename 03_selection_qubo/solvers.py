"""
Solvers for the channel-selection QUBO, all returning a binary vector x over the 2N variables
(u = 2*i + k, k = 0 for 4 bits, 1 for 8 bits).

  exact      brute force (n <= 22 variables; used in the unit tests)
  sa         simulated annealing, single flips
  tabu       1-flip tabu search
  dmm        digital memcomputing machine on the weighted MAX-2-SAT encoding: the golden model
             of the planned SOLC/DMM hardware (Bearden, Pei & Di Ventra 2020, clause model,
             extended with clause weights)
  topk, random, mrmr   selection baselines that do not use the QUBO (all channels at 8 bits)
"""
import time

import numpy as np

from qubo import energy, sat_violated_weight, to_ising, to_max2sat


def _sym(Q):
    W = np.triu(Q, 1)
    return W + W.T, np.diag(Q).copy()


# ----------------------------------------------------------------------------- exact
def solve_exact(Q, c, chunk=1 << 16):
    n = Q.shape[0]
    if n > 22:
        raise ValueError("exact solver is for n <= 22")
    best_e, best_x = np.inf, None
    for start in range(0, 1 << n, chunk):
        ids = np.arange(start, min(start + chunk, 1 << n))
        X = ((ids[:, None] >> np.arange(n)) & 1).astype(np.float64)
        e = energy(Q, c, X)
        k = int(np.argmin(e))
        if e[k] < best_e:
            best_e, best_x = float(e[k]), X[k].astype(np.int8)
    return best_x


# ----------------------------------------------------------------------------- simulated annealing
def solve_sa(Q, c, sweeps=2000, restarts=4, seed=0, t0=None, t1=None, swap_prob=0.5):
    """Simulated annealing on the QUBO with two move types: single flips, and swaps (one
    selected variable off, one unselected on). Swaps keep the cardinality, so SA can move
    between K-hot states without paying the l4 penalty twice; the energy is always the full
    QUBO energy. Ends with a T = 0 single-flip descent."""
    rng = np.random.default_rng(seed)
    W, d = _sym(Q)
    n = len(d)
    xr = rng.integers(0, 2, (32, n)).astype(np.float64)
    dr = np.abs((1 - 2 * xr) * (d + xr @ W))
    t0 = t0 or 0.25 * float(np.median(dr))
    t1 = t1 or 1e-3 * t0
    best_e, best_x = np.inf, None
    for _ in range(restarts):
        x = rng.integers(0, 2, n).astype(np.float64)
        g = W @ x
        e = energy(Q, c, x)
        temps = t0 * (t1 / t0) ** (np.arange(sweeps) / max(1, sweeps - 1))
        for T in temps:
            r = np.log(rng.random(n))
            mv = rng.random(n) < swap_prob
            us = rng.integers(0, n, n)
            for k in range(n):
                if mv[k]:
                    on = np.flatnonzero(x)
                    if len(on) == 0 or len(on) == n:
                        continue
                    u = on[rng.integers(len(on))]
                    off = rng.integers(n - len(on))
                    v = np.flatnonzero(x == 0)[off]
                    delta = -(d[u] + g[u]) + (d[v] + g[v] - W[u, v])
                    if delta <= 0 or r[k] < -delta / T:
                        x[u], x[v] = 0.0, 1.0
                        g += W[:, v] - W[:, u]
                        e += delta
                else:
                    u = us[k]
                    delta = (1 - 2 * x[u]) * (d[u] + g[u])
                    if delta <= 0 or r[k] < -delta / T:
                        sgn = 1 - 2 * x[u]
                        x[u] += sgn
                        g += sgn * W[:, u]
                        e += delta
                if e < best_e - 1e-12:
                    best_e, best_x = e, x.copy()
        x = descent(Q, c, x)
        e = energy(Q, c, x)
        if e < best_e - 1e-12:
            best_e, best_x = e, x.astype(np.float64)
    return best_x.astype(np.int8)


def descent(Q, c, x):
    """Steepest single-flip descent to a local minimum (used to quench SA at T = 0)."""
    W, d = _sym(Q)
    x = np.asarray(x, np.float64).copy()
    g = W @ x
    while True:
        delta = (1 - 2 * x) * (d + g)
        u = int(np.argmin(delta))
        if delta[u] >= -1e-12:
            return x.astype(np.int8)
        s = 1 - 2 * x[u]
        x[u] += s
        g += s * W[:, u]


# ----------------------------------------------------------------------------- tabu
def solve_tabu(Q, c, iters=None, tenure=None, restarts=4, seed=0):
    rng = np.random.default_rng(seed)
    W, d = _sym(Q)
    n = len(d)
    iters = iters or 50 * n
    tenure = tenure or max(5, n // 20)
    best_e, best_x = np.inf, None
    for _ in range(restarts):
        x = rng.integers(0, 2, n).astype(np.float64)
        g = W @ x
        e = energy(Q, c, x)
        run_best = e
        tabu_until = np.zeros(n, int)
        for it in range(iters):
            delta = (1 - 2 * x) * (d + g)
            allowed = (tabu_until <= it) | (e + delta < run_best - 1e-12)   # aspiration
            delta_m = np.where(allowed, delta, np.inf)
            u = int(np.argmin(delta_m))
            if not np.isfinite(delta_m[u]):
                continue
            s = 1 - 2 * x[u]
            x[u] += s
            g += s * W[:, u]
            e += delta[u]
            tabu_until[u] = it + tenure
            if e < run_best - 1e-12:
                run_best = e
            if e < best_e - 1e-12:
                best_e, best_x = e, x.copy()
    return best_x.astype(np.int8)


# ----------------------------------------------------------------------------- DMM
DMM_DEFAULTS = dict(alpha=5.0, beta=20.0, gamma=0.25, delta=0.0, eps=1e-3, zeta=0.1,
                    dt_min=2.0 ** -7, dt_max=1.0, dv_max=0.15, steps=20000, restarts=4,
                    check_every=10, stall=500)


def khot_readout(v, K):
    """Pick the K channels with the highest voltage; for each, the bit-width with the higher
    voltage. In hardware this is a top-K sorter on the voltages."""
    V = v.reshape(-1, 2)
    ch = np.argsort(-V.max(1), kind="stable")[:K]
    x = np.zeros(len(v))
    x[2 * ch + V[ch].argmax(1)] = 1
    return x


def solve_dmm(Q, c, seed=0, params=None, sat=None, K=None, log=None):
    """Clause-based DMM on weighted MAX-2-SAT (plan, Algorithm 1).

    Q, c   the full QUBO; every candidate is scored on it (plan: score on the full-precision Q).
    sat    the clauses the dynamics run on. Default: the MAX-2-SAT encoding of Q itself
           (the plan's formulation, method "dmm_plain").
    K      if given, read the state out as the top-K channels by voltage (method "dmm"),
           instead of x = [v > 0].

    Starting parameters are the 3-SAT values of Bearden et al. (2020) except delta = 0,
    which worked better on these instances: alpha 5, beta 20, gamma 1/4, epsilon 1e-3,
    zeta 0.1. They must be retuned (plan, Gate 1). Forward Euler with an adaptive step:
    dt is chosen so that no voltage moves more than dv_max per step, within [dt_min, dt_max].
    """
    p = dict(DMM_DEFAULTS, **(params or {}))
    rng = np.random.default_rng(seed)
    if sat is None:
        sat = to_max2sat(*to_ising(Q, c))
    var, q, w, _ = sat
    n = Q.shape[0]
    M = len(w)
    wh = w / w.max()
    qf = q.astype(np.float64)
    used = q != 0
    unit = ~used[:, 1]
    xl_max = 1e4 * M
    W, d = _sym(Q)
    best_e, best_x = np.inf, None
    for r in range(p["restarts"]):
        v = rng.uniform(-1, 1, n)
        xs = np.full(M, 0.5)
        xl = np.ones(M)
        run_best, stall = np.inf, 0
        for t in range(p["steps"]):
            tl = np.where(used, 1.0 - qf * v[var], np.inf)            # (M, 2)
            Cm = 0.5 * tl.min(1)
            other = np.where(unit[:, None], 1.0, tl[:, ::-1])          # min over the other literal
            G = 0.5 * qf * other
            is_min = used & (0.5 * tl <= Cm[:, None] + 1e-15)
            Rm = np.where(is_min, 0.5 * (qf - v[var]), 0.0)
            coef = wh[:, None] * (xl[:, None] * xs[:, None] * G
                                  + (1 + p["zeta"] * xl[:, None]) * (1 - xs[:, None]) * Rm)
            dv = np.bincount(var[used], weights=coef[used], minlength=n)
            mx = np.abs(dv).max()
            dt = np.clip(p["dv_max"] / mx if mx > 0 else p["dt_max"], p["dt_min"], p["dt_max"])
            v = np.clip(v + dt * dv, -1, 1)
            xs = np.clip(xs + dt * p["beta"] * (xs + p["eps"]) * (Cm - p["gamma"]), 0, 1)
            xl = np.clip(xl + dt * p["alpha"] * wh * (Cm - p["delta"]), 1, xl_max)
            if t % p["check_every"] == 0:
                x = khot_readout(v, K) if K else (v > 0).astype(np.float64)
                e = float(x @ (d + 0.5 * (W @ x))) + c
                if e < run_best - 1e-12:
                    run_best, stall = e, 0
                else:
                    stall += 1
                if e < best_e - 1e-12:
                    best_e, best_x = e, x.copy()
                if stall > p["stall"]:
                    break
        if log is not None:
            log.append(dict(restart=r, steps=t + 1, best=run_best))
    return best_x.astype(np.int8)


# ----------------------------------------------------------------------------- repair and baselines
def repair(Q, c, x):
    """Plan: if both precisions are set for a channel, keep the one with the higher gain
    (the one whose removal of the other gives the lower energy)."""
    x = x.astype(np.int8).copy()
    for i in range(len(x) // 2):
        if x[2 * i] and x[2 * i + 1]:
            a, b = x.copy(), x.copy()
            a[2 * i + 1] = 0
            b[2 * i] = 0
            x = a if energy(Q, c, a) <= energy(Q, c, b) else b
    return x


def mask_from_channels(chans, N, bit_index=1):
    x = np.zeros(2 * N, np.int8)
    x[2 * np.asarray(chans, int) + bit_index] = 1
    return x


def select_topk(R, K):
    return mask_from_channels(np.argsort(-R[:, 1])[:K], R.shape[0])


def select_random(N, K, seed):
    return mask_from_channels(np.random.default_rng(seed).choice(N, K, replace=False), N)


def select_mrmr(R, Dfull, K):
    """Greedy mRMR (difference form) on 8-bit relevance and unthresholded |corr|."""
    rel = R[:, 1]
    S = [int(np.argmax(rel))]
    while len(S) < K:
        red = Dfull[:, S].mean(1)
        score = rel - red
        score[S] = -np.inf
        S.append(int(np.argmax(score)))
    return mask_from_channels(S, R.shape[0])


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t


__all__ = ["khot_readout", "descent", "solve_exact", "solve_sa", "solve_tabu", "solve_dmm", "repair", "select_topk", "select_random",
           "select_mrmr", "mask_from_channels", "timed", "DMM_DEFAULTS", "sat_violated_weight"]
