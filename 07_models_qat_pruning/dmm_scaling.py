#!/usr/bin/env python3
"""
Week 7 (CPU): DMM step-scaling study. Does the DMM keep improving with more steps (a budget
problem) or plateau (a formulation problem)?

For each benchmark family (week 6) and test seed, one long DMM run with the week-6 tuned
parameters records the best energy found so far at checkpoints (default 5k, 20k, 80k, 320k, 1.28M
steps). The gap is measured against the best energy any solver found in week 6
(dmm_benchmark/results.csv); missing references are computed with long SA and tabu runs.

Usage: python 07_models_qat_pruning/dmm_scaling.py --jobs 4
Writes dmm_scaling/scaling.csv and dmm_scaling/report.md
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from bench_instances import FAMILIES
from qubo import energy, to_ising, to_max2sat
from solvers import _sym, solve_sa, solve_tabu

COST = dict(sk_256=40, sk_128=10, sg3d_10=4, max2sat_400=4, sg3d_8=2, max2sat_200=2, sg3d_6=1)
WEEK4_P = dict(alpha=2.15, beta=43.8, gamma=0.24, delta=0.0, zeta=0.67, dv_max=0.05)


def dmm_checkpoints(Q, c, sat, p, checkpoints, seed, eps=1e-3, dt_min=2 ** -7, dt_max=1.0, check_every=10):
    """Same dynamics as week3 solvers.solve_dmm (one restart, x = [v > 0]); returns best energy at each checkpoint."""
    rng = np.random.default_rng(seed)
    var, q, w, _ = sat
    n, M = Q.shape[0], len(w)
    wh = w / w.max()
    qf = q.astype(np.float64)
    used = q != 0
    unit = ~used[:, 1]
    W, d = _sym(Q)
    v = rng.uniform(-1, 1, n)
    xs, xl = np.full(M, 0.5), np.ones(M)
    best, out, cps = np.inf, {}, sorted(checkpoints)
    for t in range(1, cps[-1] + 1):
        tl = np.where(used, 1.0 - qf * v[var], np.inf)
        Cm = 0.5 * tl.min(1)
        G = 0.5 * qf * np.where(unit[:, None], 1.0, tl[:, ::-1])
        Rm = np.where(used & (0.5 * tl <= Cm[:, None] + 1e-15), 0.5 * (qf - v[var]), 0.0)
        coef = wh[:, None] * (xl[:, None] * xs[:, None] * G + (1 + p["zeta"] * xl[:, None]) * (1 - xs[:, None]) * Rm)
        dv = np.bincount(var[used], weights=coef[used], minlength=n)
        mx = np.abs(dv).max()
        dt = np.clip(p["dv_max"] / mx if mx > 0 else dt_max, dt_min, dt_max)
        v = np.clip(v + dt * dv, -1, 1)
        xs = np.clip(xs + dt * p["beta"] * (xs + eps) * (Cm - p["gamma"]), 0, 1)
        xl = np.clip(xl + dt * p["alpha"] * wh * (Cm - p["delta"]), 1, 1e4 * M)
        if t % check_every == 0:
            x = (v > 0).astype(np.float64)
            best = min(best, float(x @ (d + 0.5 * (W @ x))) + c)
        if t in cps:
            out[t] = best
    return out


def one(args):
    fam, seed, p, cps, ref = args
    Q, c = FAMILIES[fam](seed)
    if ref is None:
        ref = min(energy(Q, c, solve_sa(Q, c, sweeps=4000, restarts=4, seed=seed + 1)),
                  energy(Q, c, solve_tabu(Q, c, restarts=8, iters=200 * Q.shape[0], seed=seed + 1)))
    t = time.perf_counter()
    res = dmm_checkpoints(Q, c, to_max2sat(*to_ising(Q, c)), p, cps, seed)
    secs = time.perf_counter() - t
    return [dict(family=fam, seed=seed, steps=k, energy=e, ref=ref, gap=(e - ref) / abs(ref), total_seconds=secs)
            for k, e in res.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[5000, 20000, 80000, 320000, 1280000])
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--out", default="dmm_scaling")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tuned_path = os.path.join(a.bench, "tuned_params.json")
    tuned = json.load(open(tuned_path)) if os.path.exists(tuned_path) else {}
    print(f"Tuned parameters: {'from ' + tuned_path if tuned else 'NOT FOUND, using week-4 parameters'}")
    refs = {}
    rp = os.path.join(a.bench, "results.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)
        refs = r.groupby(["family", "seed"]).energy.min().to_dict()
    jobs = []
    for fam in a.families:
        base = fam.rsplit("_", 1)[0]
        p = tuned.get(fam) or next((v for k, v in tuned.items() if k.startswith(base)), WEEK4_P)
        for s in range(a.seeds):
            jobs.append((fam, s, p, a.checkpoints, refs.get((fam, s))))
    # slowest first (cost per step ~ number of clauses), so the long SK runs do not end up alone at the end
    jobs.sort(key=lambda j: -COST.get(j[0], 1))
    print(f"{len(jobs)} runs of {a.checkpoints[-1]} steps on {a.jobs} processes", flush=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, jobs):
            rows += r
            print(f"  {r[0]['family']} seed {r[0]['seed']}: " + "  ".join(
                f"{x['steps'] / 1000:g}k {100 * x['gap']:.2f}%" for x in r), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "scaling.csv"), index=False)
    df = pd.DataFrame(rows)
    fam_order = [f for f in a.families if f in set(df.family)]
    df["family"] = pd.Categorical(df.family, fam_order, ordered=True)
    t = df.groupby(["family", "steps"], observed=True).gap.agg(["median", lambda g: (g <= 0.01).mean()]).reset_index()
    L = ["# DMM step scaling", "", "Median gap to the best energy any solver found (share within 1%).", "",
         "| Family | " + " | ".join(f"{k / 1000:g}k steps" for k in sorted(df.steps.unique())) + " |",
         "|---|" + "---|" * df.steps.nunique()]
    for fam, g in t.groupby("family", sort=True, observed=True):
        L.append(f"| {fam} | " + " | ".join(f"{100 * m:.2f}% ({s:.0%})" for m, s in zip(g["median"], g["<lambda_0>"])) + " |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
