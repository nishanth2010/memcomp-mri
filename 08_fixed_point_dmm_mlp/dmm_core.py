"""
DMM core for weeks 10 and 11: the week-3 clause dynamics (Bearden et al. 2020 with clause
weights), with
  - restarts that share one total step budget,
  - optional "kicks": after a stall, re-randomise a share of the voltages and reset the memories,
  - optional fixed-point emulation of the RTL state formats (plan: v Q2.14, x_s Q1.15, x_l Q10.6,
    16-bit clause weights, dt a power of two), with truncation as in hardware,
  - an optional trace of the internal state, to see what freezes when the search stalls.
"""
import numpy as np

import _paths  # noqa: F401
from solvers import _sym

FORMATS = {   # fractional bits; xl_int = integer bits of x_l (its cap is 2^xl_int)
    "float": None,
    "fx16": dict(v=14, xs=15, xl_int=10, xl_frac=6, w=16),
    "fx12": dict(v=10, xs=11, xl_int=10, xl_frac=2, w=12),
    "fx8": dict(v=6, xs=7, xl_int=8, xl_frac=0, w=8),
}


def _trunc(x, frac):
    s = 2.0 ** frac
    return np.floor(x * s) / s


def dmm_run(Q, c, sat, p, steps, seed, restarts=1, check_every=10, kick=None, fx=None, log_every=0,
            checkpoints=(), uniform_weights=False):
    """Returns dict(best=energy, x=best assignment, trace=[...], at={step: best so far})."""
    eps, dt_min, dt_max = p.get("eps", 1e-3), p.get("dt_min", 2.0 ** -7), p.get("dt_max", 1.0)
    rng = np.random.default_rng(seed)
    var, q, w, _ = sat
    n, M = Q.shape[0], len(w)
    wh = np.ones(M) if uniform_weights else w / w.max()
    if fx:
        L = 2 ** fx["w"] - 1
        wh = np.maximum(np.round(wh * L), 1) / L
        xl_cap = 2.0 ** fx["xl_int"] - 2.0 ** -fx["xl_frac"]
    else:
        xl_cap = 1e4 * M
    qf = q.astype(np.float64)
    used = q != 0
    unit = ~used[:, 1]
    W, d = _sym(Q)
    best, best_x, trace, at = np.inf, None, [], {}
    cps = set(checkpoints)
    per = max(1, steps // restarts)
    t_all = 0
    for r in range(restarts):
        v = rng.uniform(-1, 1, n)
        if fx:
            v = _trunc(v, fx["v"])
        xs, xl = np.full(M, 0.5), np.ones(M)
        run_best, stall, prev_sign = np.inf, 0, v > 0
        for t in range(per):
            t_all += 1
            tl = np.where(used, 1.0 - qf * v[var], np.inf)
            Cm = 0.5 * tl.min(1)
            G = 0.5 * qf * np.where(unit[:, None], 1.0, tl[:, ::-1])
            Rm = np.where(used & (0.5 * tl <= Cm[:, None] + 1e-15), 0.5 * (qf - v[var]), 0.0)
            coef = wh[:, None] * (xl[:, None] * xs[:, None] * G + (1 + p["zeta"] * xl[:, None]) * (1 - xs[:, None]) * Rm)
            dv = np.bincount(var[used], weights=coef[used], minlength=n)
            mx = np.abs(dv).max()
            dt = np.clip(p["dv_max"] / mx if mx > 0 else dt_max, dt_min, dt_max)
            if fx:
                dt = 2.0 ** np.floor(np.log2(dt))          # a shift in hardware
            v = np.clip(v + dt * dv, -1, 1)
            xs = np.clip(xs + dt * p["beta"] * (xs + eps) * (Cm - p["gamma"]), 0, 1)
            xl = np.clip(xl + dt * p["alpha"] * wh * (Cm - p["delta"]), 1, xl_cap)
            if fx:
                v, xs, xl = _trunc(v, fx["v"]), _trunc(xs, fx["xs"]), np.maximum(_trunc(xl, fx["xl_frac"]), 1.0)
            if t % check_every == 0:
                x = (v > 0).astype(np.float64)
                e = float(x @ (d + 0.5 * (W @ x))) + c
                if e < run_best - 1e-12:
                    run_best, stall = e, 0
                else:
                    stall += 1
                if e < best - 1e-12:
                    best, best_x = e, x.copy()
                if kick and stall >= kick["stall_checks"]:
                    k = rng.random(n) < kick["frac"]
                    v[k] = rng.uniform(-1, 1, k.sum())
                    if kick.get("reset_memory", True):
                        xs[:], xl[:] = 0.5, 1.0
                    stall = 0
            if log_every and t % log_every == 0:
                x = v > 0
                lit_true = np.where(used, qf * v[var] > 0, False).any(1)
                trace.append(dict(restart=r, step=t_all, energy=float(x @ (d + 0.5 * (W @ x))) + c, best=best,
                                  unsat_w=float(wh[~lit_true].sum() / wh.sum()), xs_mean=float(xs.mean()),
                                  xs_low=float((xs < 0.01).mean()), xs_high=float((xs > 0.99).mean()),
                                  xl_median=float(np.median(xl)), xl_max=float(xl.max()),
                                  xl_at_cap=float((xl >= 0.99 * xl_cap).mean()), dt=float(dt),
                                  v_saturated=float((np.abs(v) >= 0.999).mean()),
                                  flips=int((x != prev_sign).sum())))
                prev_sign = x
            if t_all in cps:
                at[t_all] = best
    return dict(best=best, x=best_x, trace=trace, at=at)


WEEK4_P = dict(alpha=2.15, beta=43.8, gamma=0.24, delta=0.0, zeta=0.67, dv_max=0.05)


def bench_setup(bench="dmm_benchmark"):
    """Week-6 tuned parameters per family and reference energies (best of any solver in week 6)."""
    import json
    import os

    import pandas as pd
    tp = os.path.join(bench, "tuned_params.json")
    tuned = json.load(open(tp)) if os.path.exists(tp) else {}
    rp = os.path.join(bench, "results.csv")
    refs = pd.read_csv(rp).groupby(["family", "seed"]).energy.min().to_dict() if os.path.exists(rp) else {}

    def params_for(fam):
        base = fam.rsplit("_", 1)[0]
        return tuned.get(fam) or next((v for k, v in tuned.items() if k.startswith(base)), WEEK4_P)
    return tuned, refs, params_for


def reference(fam, seed, Q, c, refs):
    from qubo import energy
    from solvers import solve_sa, solve_tabu
    r = refs.get((fam, seed))
    if r is None:
        r = min(energy(Q, c, solve_sa(Q, c, sweeps=4000, restarts=4, seed=seed + 1)),
                energy(Q, c, solve_tabu(Q, c, restarts=8, iters=200 * Q.shape[0], seed=seed + 1)))
    return float(r)
