#!/usr/bin/env python3
"""
Week 6: benchmark the DMM golden model on standard hard problems (plan framing 2).

Subcommands (run in this order; run_week6_all.sh does all of them):
  ksat   reference check: the unweighted clause DMM must solve satisfiable random 3-SAT
         (ratio 4.0, n = 100 .. 2000), as in Bearden, Pei & Di Ventra (2020)
  tune   random search of DMM parameters per family on TRAINING instances (seeds 100-102)
  run    TEST instances (seeds 0-9): DMM (tuned) vs SA, tabu and greedy multi-start descent;
         reference energy = best found by any solver, including long SA and tabu runs
  report tables: energy gap per family and size, share within 1% (Gate 1), time to reach
         the reference within 1%

Every solver is scored on the same QUBO energy; the DMM runs on its exact MAX-2-SAT encoding.
Times are Python wall-clock times on one core: compare solvers relative to each other, not
as hardware numbers.
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "03_selection_qubo"))
sys.path.insert(0, HERE)
from bench_instances import FAMILIES  # noqa: E402
from dmm_ksat import dmm_ksat, random_3sat  # noqa: E402
from qubo import energy, to_ising, to_max2sat  # noqa: E402
from solvers import descent, solve_dmm, solve_sa, solve_tabu  # noqa: E402

TRAIN_SEEDS = [100, 101, 102]
DEFAULT_P = dict(alpha=5.0, beta=20.0, gamma=0.25, delta=0.05, zeta=0.1, dv_max=0.15)


def greedy(Q, c, n_starts, seed):
    rng = np.random.default_rng(seed)
    best, bx = np.inf, None
    for _ in range(n_starts):
        x = descent(Q, c, rng.integers(0, 2, Q.shape[0]))
        e = energy(Q, c, x)
        if e < best:
            best, bx = e, x
    return bx


def timed(fn):
    t = time.perf_counter()
    x = fn()
    return x, time.perf_counter() - t


# ----------------------------------------------------------------------------- ksat
def cmd_ksat(a):
    rows = []
    for n in a.ksat_n:
        for s in range(a.ksat_seeds):
            var, q = random_3sat(n, 4.0, s)
            t = time.perf_counter()
            steps, nviol = dmm_ksat(var, q, n, seed=s, steps=a.ksat_steps)
            rows.append(dict(n=n, seed=s, solved=nviol == 0, steps=steps, seconds=time.perf_counter() - t))
            print(f"  3-SAT n={n} seed {s}: {'solved' if nviol == 0 else f'{nviol} clauses left'} in {steps} steps "
                  f"({rows[-1]['seconds']:.1f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "ksat_check.csv"), index=False)


# ----------------------------------------------------------------------------- tune
def _tune_one(args):
    fam, k, p, steps = args
    gaps = []
    for s in TRAIN_SEEDS:
        Q, c = FAMILIES[fam](s)
        ref = json.load(open(args_ref_path(fam)))[str(s)]
        sat = to_max2sat(*to_ising(Q, c))
        x = solve_dmm(Q, c, seed=k, sat=sat, params=dict(p, steps=steps, restarts=1, stall=10 ** 9))
        gaps.append((energy(Q, c, x) - ref) / abs(ref))
    return dict(family=fam, trial=k, **p, mean_gap=float(np.mean(gaps)))


OUT = "dmm_benchmark"


def args_ref_path(fam):
    return os.path.join(OUT, "tune", f"ref_{fam}.json")


def sample(rng, k):
    if k == 0:
        return dict(DEFAULT_P)
    if k == 1:
        return dict(alpha=2.15, beta=43.8, gamma=0.24, delta=0.0, zeta=0.67, dv_max=0.05)   # week-4 tuned
    return dict(alpha=float(np.exp(rng.uniform(np.log(0.3), np.log(20)))),
                beta=float(np.exp(rng.uniform(np.log(5), np.log(80)))),
                gamma=float(rng.uniform(0.05, 0.45)), delta=float(rng.choice([0.0, 0.01, 0.05, 0.1])),
                zeta=float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))),
                dv_max=float(rng.choice([0.02, 0.05, 0.1, 0.2, 0.5])))


def cmd_tune(a):
    os.makedirs(os.path.join(a.out, "tune"), exist_ok=True)
    best_all = {}
    for fam in a.tune_families:
        rp = args_ref_path(fam)
        if not os.path.exists(rp):
            ref = {}
            for s in TRAIN_SEEDS:
                Q, c = FAMILIES[fam](s)
                xs = [solve_sa(Q, c, sweeps=a.ref_sweeps, restarts=4, seed=s), solve_tabu(Q, c, restarts=4, seed=s)]
                ref[str(s)] = float(min(energy(Q, c, x) for x in xs))
            json.dump(ref, open(rp, "w"))
        rng = np.random.default_rng(0)
        jobs = [(fam, k, sample(rng, k), a.tune_steps) for k in range(a.trials)]
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_tune_one, jobs))
        df = pd.DataFrame(rows).sort_values("mean_gap")
        df.to_csv(os.path.join(a.out, "tune", f"trials_{fam}.csv"), index=False)
        b = df.iloc[0]
        best_all[fam] = {k: float(b[k]) for k in DEFAULT_P}
        d0 = df[df.trial == 0].mean_gap.iloc[0]
        print(f"  {fam}: default gap {100 * d0:.2f}%, best trial {int(b.trial)} gap {100 * b.mean_gap:.2f}%", flush=True)
    path = os.path.join(a.out, "tuned_params.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(best_all)
    json.dump(old, open(path, "w"), indent=2)


# ----------------------------------------------------------------------------- run
def _run_one(args):
    fam, seed, params, a_steps, a_restarts, ref_sweeps = args
    Q, c = FAMILIES[fam](seed)
    n = Q.shape[0]
    sat = to_max2sat(*to_ising(Q, c))
    res = []
    for name, fn in [
        ("sa", lambda: solve_sa(Q, c, sweeps=1000, restarts=2, seed=seed)),
        ("tabu", lambda: solve_tabu(Q, c, restarts=2, iters=100 * n, seed=seed)),
        ("greedy", lambda: greedy(Q, c, 50, seed)),
        ("dmm_default", lambda: solve_dmm(Q, c, seed=seed, sat=sat, params=dict(DEFAULT_P, steps=a_steps,
                                                                                 restarts=a_restarts, stall=10 ** 9))),
        ("dmm_tuned", lambda: solve_dmm(Q, c, seed=seed, sat=sat, params=dict(params, steps=a_steps,
                                                                               restarts=a_restarts, stall=10 ** 9))),
        ("sa_long", lambda: solve_sa(Q, c, sweeps=ref_sweeps, restarts=4, seed=seed + 1)),
        ("tabu_long", lambda: solve_tabu(Q, c, restarts=8, iters=200 * n, seed=seed + 1)),
    ]:
        x, secs = timed(fn)
        res.append(dict(family=fam, n=n, seed=seed, solver=name, energy=energy(Q, c, x), seconds=secs,
                        clauses=len(sat[2])))
    return res


def cmd_run(a):
    tuned = json.load(open(os.path.join(a.out, "tuned_params.json"))) if os.path.exists(
        os.path.join(a.out, "tuned_params.json")) else {}
    jobs = []
    for fam in a.families:
        base = fam.rsplit("_", 1)[0]
        p = tuned.get(fam) or next((v for k, v in tuned.items() if k.startswith(base)), DEFAULT_P)
        for s in range(a.test_seeds):
            jobs.append((fam, s, p, a.steps, a.restarts, a.ref_sweeps))
    rows = []
    path = os.path.join(a.out, "results.csv")
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_run_one, jobs):
            rows += r
            print(f"  {r[0]['family']} seed {r[0]['seed']}: " + "  ".join(
                f"{x['solver']} {x['energy']:.1f}" for x in r), flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)


# ----------------------------------------------------------------------------- report
def cmd_report(a):
    df = pd.read_csv(os.path.join(a.out, "results.csv"))
    ref = df.groupby(["family", "seed"]).energy.min().rename("ref")
    df = df.join(ref, on=["family", "seed"])
    df["gap"] = (df.energy - df.ref) / df.ref.abs()
    main = df[~df.solver.str.endswith("_long")]
    L = ["# DMM benchmark on hard instances", "",
         "Gap = (energy - best found by any solver) / |best|. Within 1% = Gate 1 criterion. "
         "Times: Python, one core per instance.", ""]
    if os.path.exists(os.path.join(a.out, "ksat_check.csv")):
        k = pd.read_csv(os.path.join(a.out, "ksat_check.csv"))
        L += ["## Reference check: random 3-SAT, ratio 4.0 (satisfiable regime)", "",
              "| n | solved | median steps |", "|---|---|---|"]
        for n, g in k.groupby("n"):
            L.append(f"| {n} | {int(g.solved.sum())}/{len(g)} | {int(g.steps.median())} |")
        L.append("")
    L += ["## Energy gap (median over test instances) and share within 1%", "",
          "| Family | n | " + " | ".join(sorted(main.solver.unique())) + " |",
          "|---|---|" + "---|" * main.solver.nunique()]
    for fam, g in main.groupby("family", sort=False):
        cells = []
        for s in sorted(main.solver.unique()):
            h = g[g.solver == s]
            cells.append(f"{100 * h.gap.median():.2f}% ({(h.gap <= 0.01).mean():.0%}, {h.seconds.mean():.0f}s)")
        L.append(f"| {fam} | {int(g.n.iloc[0])} | " + " | ".join(cells) + " |")
    L += ["", "Cells: median gap (share of instances within 1%, mean seconds).", ""]
    dm = main[main.solver == "dmm_tuned"]
    L.append(f"**Gate 1 on the benchmark (tuned DMM within 1% on 95% of instances):** "
             f"{(dm.gap <= 0.01).mean():.0%} of {len(dm)} instances.")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["ksat", "tune", "run", "report"])
    ap.add_argument("--out", default="dmm_benchmark")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--tune-families", nargs="+", default=["sg3d_6", "sk_128", "max2sat_200"])
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-steps", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--test-seeds", type=int, default=10)
    ap.add_argument("--ref-sweeps", type=int, default=4000)
    ap.add_argument("--ksat-n", type=int, nargs="+", default=[100, 300, 1000, 2000])
    ap.add_argument("--ksat-seeds", type=int, default=5)
    ap.add_argument("--ksat-steps", type=int, default=200000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    dict(ksat=cmd_ksat, tune=cmd_tune, run=cmd_run, report=cmd_report)[a.cmd](a)


if __name__ == "__main__":
    main()
