#!/usr/bin/env python3
"""
Week 4, step 3: tune the DMM golden model towards Gate 1 (within 1% of the best energy).

It loads the QUBO instances that run_selection.py saved (qubo_terms.npz: R, D, C), rebuilds the
QUBO for each K, computes a reference energy with long tabu runs, then tries random DMM
parameter settings on all instances and ranks them by mean energy gap.

Searched: gamma, delta, alpha, beta, zeta, dv_max (step control), and clause_l4 = the share of
the cardinality weight l4 kept inside the clauses (0 = week-3 default; the top-K readout
enforces K either way).

Usage
  python 04_selection_holdout/dmm_tune.py --sel selection_holdout --K 4 8 16 --trials 40
  python 04_selection_holdout/dmm_tune.py ... --jobs 8         (parallel processes; default half the cores)
Writes dmm_tuning/trials.csv and dmm_tuning/best_params.json. Use the result with
  python 04_selection_holdout/run_selection.py ... --dmm-params dmm_tuning/best_params.json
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
from qubo import build_qubo, energy, to_ising, to_max2sat  # noqa: E402
from solvers import repair, solve_dmm, solve_tabu  # noqa: E402

INST = []


def load_instances(sel, Ks, lam, max_inst):
    out = []
    for p in sorted(glob.glob(os.path.join(sel, "*", "seed*", "outer*", "qubo_terms.npz"))):
        t = np.load(p)
        for K in Ks:
            if K < len(t["R"]):
                out.append(dict(name=f"{p.split(os.sep)[-4]}/{p.split(os.sep)[-3]}/{p.split(os.sep)[-2]}/K{K}",
                                R=t["R"], D=t["D"], C=t["C"], K=K))
    return out[:max_inst] if max_inst else out


def prepare(inst, lam):
    Q, c = build_qubo(inst["R"], inst["D"], inst["C"], inst["K"], **lam)
    best = np.inf
    for s in range(3):
        x = repair(Q, c, solve_tabu(Q, c, restarts=4, iters=200 * Q.shape[0], seed=s))
        best = min(best, energy(Q, c, x))
    return dict(inst, Q=Q, c=c, ref=best)


def run_trial(args):
    k, params, clause_l4, lam = args
    gaps = []
    t0 = time.time()
    for inst in INST:
        Qd, _ = build_qubo(inst["R"], inst["D"], inst["C"], inst["K"], **dict(lam, l4=lam["l4"] * clause_l4))
        sat = to_max2sat(*to_ising(Qd, 0.0))
        x = repair(inst["Q"], inst["c"], solve_dmm(inst["Q"], inst["c"], seed=k, K=inst["K"], sat=sat, params=params))
        gaps.append((energy(inst["Q"], inst["c"], x) - inst["ref"]) / abs(inst["ref"]))
    g = np.array(gaps)
    return dict(trial=k, clause_l4=clause_l4, **{p: params[p] for p in params}, mean_gap=g.mean(),
                max_gap=g.max(), within_1pct=(g <= 0.01).mean(), seconds=time.time() - t0)


def init_worker(insts):
    global INST
    INST = insts


def sample(rng, k):
    if k == 0:  # week-3 defaults as the first trial
        return dict(alpha=5.0, beta=20.0, gamma=0.25, delta=0.0, zeta=0.1, dv_max=0.15), 0.0
    return dict(alpha=float(np.exp(rng.uniform(np.log(0.5), np.log(20)))),
                beta=float(np.exp(rng.uniform(np.log(5), np.log(60)))),
                gamma=float(rng.uniform(0.05, 0.45)),
                delta=float(rng.choice([0.0, 0.01, 0.05])),
                zeta=float(np.exp(rng.uniform(np.log(0.01), np.log(1.0)))),
                dv_max=float(rng.choice([0.05, 0.1, 0.2, 0.4]))), float(rng.choice([0.0, 0.02, 0.1, 0.3]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default="selection_holdout")
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--max-instances", type=int, default=12)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--l1", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--l3", type=float, default=0.1)
    ap.add_argument("--l4", type=float, default=2.0)
    ap.add_argument("--P", type=float, default=5.0)
    ap.add_argument("--out", default="dmm_tuning")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lam = dict(l1=a.l1, l2=a.l2, l3=a.l3, l4=a.l4, P=a.P)
    os.makedirs(a.out, exist_ok=True)

    raw = load_instances(a.sel, a.K, lam, a.max_instances)
    if not raw:
        sys.exit(f"No qubo_terms.npz found under {a.sel}/; run run_selection.py first.")
    print(f"{len(raw)} instances; computing tabu reference energies ...")
    insts = [prepare(r, lam) for r in raw]
    for i in insts:
        print(f"  {i['name']}: reference energy {i['ref']:.4f}")

    rng = np.random.default_rng(a.seed)
    jobs = []
    for k in range(a.trials):
        p, cl4 = sample(rng, k)
        p.update(steps=a.steps, restarts=a.restarts)
        jobs.append((k, p, cl4, lam))
    rows = []
    with ProcessPoolExecutor(a.jobs, initializer=init_worker, initargs=(insts,)) as ex:
        for r in ex.map(run_trial, jobs):
            rows.append(r)
            print(f"  trial {r['trial']:3d}: mean gap {100 * r['mean_gap']:6.2f}%  within 1%: "
                  f"{100 * r['within_1pct']:3.0f}%  ({r['seconds']:.0f}s)", flush=True)
            pd.DataFrame(rows).sort_values("mean_gap").to_csv(os.path.join(a.out, "trials.csv"), index=False)
    df = pd.DataFrame(rows).sort_values("mean_gap")
    best = df.iloc[0]
    keys = ["alpha", "beta", "gamma", "delta", "zeta", "dv_max"]
    bp = {k: float(best[k]) for k in keys}
    bp["clause_l4"] = float(best["clause_l4"])
    json.dump(bp, open(os.path.join(a.out, "best_params.json"), "w"), indent=2)
    print(f"\nWeek-3 defaults: mean gap {100 * df.loc[df.trial == 0, 'mean_gap'].iloc[0]:.2f}%")
    print(f"Best trial {int(best['trial'])}: mean gap {100 * best['mean_gap']:.2f}%, "
          f"within 1% on {100 * best['within_1pct']:.0f}% of instances")
    print("Best parameters:", json.dumps(bp))
    print(f"Saved {a.out}/trials.csv and {a.out}/best_params.json")


if __name__ == "__main__":
    main()
