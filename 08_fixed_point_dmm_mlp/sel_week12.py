#!/usr/bin/env python3
"""
Week 12 (CPU): the remaining selection experiments of the plan.

E8  metaheuristic baselines on the same mixed-precision QUBOs as tabu, SA and greedy:
    a genetic algorithm (GA: population 60, 300 generations, tournament 3, uniform crossover,
    bit-flip mutation 1/n, 2 elites) and binary particle swarm (PSO: 40 particles, 300 iterations,
    sigmoid transfer, w 0.7, c1 = c2 = 1.5, v_max 6). Both start at the expected density K/n. Plain NumPy, no new packages.
Ablations (plan): remove redundancy (l2 = 0), remove cost (l3 = 0), single precision (B = {3}),
    no sparsification (tau = 0), each against the full QUBO (B = {1,2,3}, l3 = 0.3, tau = 0.3).
All on the week-4 hold-out models, K = 4, 8, 16, scored on the test fold as in weeks 4-5.

Usage: python 08_fixed_point_dmm_mlp/sel_week12.py --jobs 3
Writes sel_week12/<arch>/seed<s>/outer<f>/results.csv (+ preds.npz), sel_week12/report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from mp_select import Fold, decode, fold_paths, repair_b, score, solve
from qubo import energy
from solvers import solve_sa

ABLATIONS = {
    "full": dict(bits=(1, 2, 3), kw=dict()),
    "no_redundancy": dict(bits=(1, 2, 3), kw=dict(l2=0.0)),
    "no_cost": dict(bits=(1, 2, 3), kw=dict(l3=0.0)),
    "single_precision_3bit": dict(bits=(3,), kw=dict()),
    "no_sparsification": dict(bits=(1, 2, 3), kw=dict(tau=0.0)),
}


def energies(Q, c, X):
    return np.einsum("ri,ij,rj->r", X, Q, X) + c


def one_per_channel(X, nb, rng):
    """Keep at most one bit-width per channel (a random one) in every row."""
    R, n = X.shape
    V = X.reshape(R, n // nb, nb)
    many = V.sum(2) > 1
    if many.any():
        r, i = np.nonzero(many)
        for a, b in zip(r, i):
            on = np.flatnonzero(V[a, b])
            V[a, b] = 0
            V[a, b, rng.choice(on)] = 1
    return V.reshape(R, n)


def solve_ga(Q, c, nb, K, seed=0, pop=60, gens=300, elite=2):
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    X = one_per_channel((rng.random((pop, n)) < K / n).astype(np.float64), nb, rng)
    E = energies(Q, c, X)
    for _ in range(gens):
        order = np.argsort(E)
        new = [X[order[k]] for k in range(elite)]
        while len(new) < pop:
            p = [X[min(rng.choice(pop, 3, replace=False), key=lambda k: E[k])] for _ in range(2)]
            child = np.where(rng.random(n) < 0.5, p[0], p[1])
            flip = rng.random(n) < 1.0 / n
            child[flip] = 1 - child[flip]
            new.append(child)
        X = one_per_channel(np.array(new), nb, rng)
        E = energies(Q, c, X)
    return X[np.argmin(E)].astype(np.int8)


def solve_pso(Q, c, nb, K, seed=0, swarm=40, iters=300, w=0.7, c1=1.5, c2=1.5, vmax=6.0):
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    X = one_per_channel((rng.random((swarm, n)) < K / n).astype(np.float64), nb, rng)
    V = np.log(K / (n - K)) + rng.normal(0, 0.5, (swarm, n))      # start at the expected density K/n
    E = energies(Q, c, X)
    P, PE = X.copy(), E.copy()
    g = P[np.argmin(PE)].copy()
    for _ in range(iters):
        V = np.clip(w * V + c1 * rng.random((swarm, n)) * (P - X) + c2 * rng.random((swarm, n)) * (g - X), -vmax, vmax)
        X = one_per_channel((rng.random((swarm, n)) < 1 / (1 + np.exp(-V))).astype(np.float64), nb, rng)
        E = energies(Q, c, X)
        better = E < PE
        P[better], PE[better] = X[better], E[better]
        g = P[np.argmin(PE)].copy()
    return g.astype(np.int8)


def run_model(args):
    arch, s, f, path, a = args
    od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}")
    if os.path.exists(os.path.join(od, "results.csv")):
        return f"{arch} seed {s} outer {f}: done, skipped"
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    fold = Fold(path, arch, a.pool)
    rows, preds = [], {}
    for K in a.K:
        for abl, spec in ABLATIONS.items():
            bits, nb = spec["bits"], len(spec["bits"])
            kw = dict(dict(tau=a.tau, l3=a.l3), **spec["kw"])
            Q, c, C = fold.qubo(bits, K, **kw)
            Qf, cf, _ = fold.qubo((1, 2, 3), K, tau=a.tau, l3=a.l3)    # every mask is also scored on the full QUBO
            methods = ["tabu", "greedy", "sa", "ga", "pso"] if abl == "full" else ["tabu"]
            for m in methods:
                t = time.perf_counter()
                if m in ("tabu", "greedy"):
                    x = solve(Q, c, nb, m, K, R=fold.R(bits), seed=f)
                elif m == "sa":
                    x = repair_b(Q, c, solve_sa(Q, c, seed=f), nb)
                elif m == "ga":
                    x = repair_b(Q, c, solve_ga(Q, c, nb, K, seed=f), nb)
                else:
                    x = repair_b(Q, c, solve_pso(Q, c, nb, K, seed=f), nb)
                secs = time.perf_counter() - t
                ch, b, sel, kidx = decode(x, nb, bits, fold.pool)
                r = dict(arch=arch, seed=s, outer_fold=f, K=K, config=abl, method=m, energy=energy(Q, c, x),
                         time_s=secs, channels=len(ch), mean_bits=float(np.mean(b)) if len(b) else np.nan,
                         hw_cost=float(C[sel, kidx].sum()) if len(sel) else 0.0,
                         mask=" ".join(f"{c_}:{b_}" for c_, b_ in zip(ch, b)))
                xf = np.zeros(Qf.shape[0], np.int8)
                pos = {p_: j for j, p_ in enumerate(fold.pool)}
                for c_, b_ in zip(ch, b):
                    xf[3 * pos[c_] + (1, 2, 3).index(b_)] = 1
                r["energy_full_qubo"] = energy(Qf, cf, xf)
                if len(ch):
                    mtr, p = score(fold, ch, b)
                    r.update(mtr)
                    r["pred_key"] = f"r{len(rows)}"
                    preds[r["pred_key"]] = p
                rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(od, "results.csv"), index=False)
    np.savez_compressed(os.path.join(od, "preds.npz"), y=fold.te["y"], group_id=fold.te["group_id"],
                        index=fold.te["index"], **preds)
    return f"{arch} seed {s} outer {f}: {len(rows)} rows ({time.time() - t0:.0f}s)"


def report(out):
    parts = [pd.read_csv(os.path.join(r, "results.csv")) for r, _, fs in os.walk(out) if "results.csv" in fs]
    if not parts:
        return
    df = pd.concat(parts)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    L = ["# Week 12: metaheuristic baselines (E8) and QUBO ablations", ""]
    full = df[df.config == "full"].copy()
    best = full.groupby(["arch", "seed", "outer_fold", "K"]).energy.transform("min")
    full["gap"] = (full.energy - best) / best.abs()
    L += ["## E8: solvers on the full QUBO (B = {1,2,3}, l3 = 0.3)", "",
          "Mean over models. Gap = energy above the best of the five solvers on that QUBO.", "",
          "| Arch | K | Solver | Median gap | Best found | Test macro-F1 | Time (s) |", "|---|---|---|---|---|---|---|"]
    for (arch, K, m), h in full.groupby(["arch", "K", "method"]):
        L.append(f"| {arch} | {K} | {m} | {100 * h.gap.median():.2f}% | {(h.gap <= 1e-9).mean():.0%} | "
                 f"{h.test_macro_f1.mean():.3f} | {h.time_s.mean():.1f} |")
    ab = df[df.method == "tabu"]
    L += ["", "## Ablations (tabu)", "", "Cell: test macro-F1 / hardware cost / mean bits.", "",
          "| Arch | K | " + " | ".join(ABLATIONS) + " |", "|---|---|" + "---|" * len(ABLATIONS)]
    for (arch, K), h in ab.groupby(["arch", "K"]):
        cells = []
        for k in ABLATIONS:
            t = h[h.config == k]
            cells.append(f"{t.test_macro_f1.mean():.3f} / {t.hw_cost.mean():.2f} / {t.mean_bits.mean():.1f}" if len(t) else "-")
        L.append(f"| {arch} | {K} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--archs", nargs="+", default=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--out", default="sel_week12")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    jobs = [(arch, s, f, p, a) for arch, s, f, p in fold_paths(a.runs, a.archs, a.seeds)]
    print(f"{len(jobs)} models on {a.jobs} processes", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(run_model, jobs):
            print("  " + msg, flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
