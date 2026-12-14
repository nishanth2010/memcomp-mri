#!/usr/bin/env python3
"""
Week 10 (CPU): why does the DMM stop improving? (Week 7: the best energy is fixed from 5k-80k steps on.)

Part 1, trace: one long run per instance, logging the internal state every --log-every steps:
  weighted share of unsatisfied clauses, x_s (mean, share near 0 / near 1), x_l (median, max,
  share at its cap), dt, share of saturated voltages |v| = 1, and the number of sign flips of v.
  If flips drop to 0 while clauses stay unsatisfied, the dynamics are frozen.
Part 2, controls with the SAME total step budget (default 320k):
  r1       one run (week 7)
  r16      16 restarts of 20k steps
  r64      64 restarts of 5k steps
  kick     one run; after 5k steps without improvement, 10% of the voltages are re-randomised
           and the memories reset
  no_ltm   ablation: long-term memory off (alpha = 0, x_l stays 1)
  uniform  ablation: all clause weights 1 (the dynamics ignore the QUBO weights)

Usage: python 08_fixed_point_dmm_mlp/dmm_diag.py --jobs 6
Writes dmm_diag/trace.csv, dmm_diag/controls.csv, dmm_diag/report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import _paths  # noqa: F401
from bench_instances import FAMILIES
from dmm_core import bench_setup, dmm_run, reference
from qubo import to_ising, to_max2sat

VARIANTS = {
    "r1": dict(restarts=1),
    "r16": dict(restarts=16),
    "r64": dict(restarts=64),
    "kick": dict(restarts=1, kick=dict(stall_checks=500, frac=0.1)),
    "no_ltm": dict(restarts=1, p=dict(alpha=0.0)),
    "uniform": dict(restarts=1, uniform_weights=True),
}
COST = dict(sk_256=40, sk_128=10, sg3d_10=4, max2sat_400=4, sg3d_8=2, max2sat_200=2, sg3d_6=1)


def run_trace(args):
    fam, seed, p, steps, every, ref = args
    Q, c = FAMILIES[fam](seed)
    out = dmm_run(Q, c, to_max2sat(*to_ising(Q, c)), p, steps, seed, log_every=every)
    for r in out["trace"]:
        r.update(family=fam, seed=seed, gap_best=(r["best"] - ref) / abs(ref), gap_now=(r["energy"] - ref) / abs(ref))
    return out["trace"]


def run_control(args):
    fam, seed, p, steps, var, ref = args
    Q, c = FAMILIES[fam](seed)
    v = VARIANTS[var]
    pp = dict(p, **v.get("p", {}))
    t = time.perf_counter()
    out = dmm_run(Q, c, to_max2sat(*to_ising(Q, c)), pp, steps, seed, restarts=v["restarts"], kick=v.get("kick"),
                  uniform_weights=v.get("uniform_weights", False))
    return dict(family=fam, seed=seed, variant=var, energy=out["best"], ref=ref, gap=(out["best"] - ref) / abs(ref),
                seconds=time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-families", nargs="+", default=["sg3d_8", "sk_128", "max2sat_200"])
    ap.add_argument("--trace-seeds", type=int, default=3)
    ap.add_argument("--trace-steps", type=int, default=80000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--families", nargs="+", default=["sg3d_6", "sg3d_8", "sg3d_10", "sk_128", "max2sat_200", "max2sat_400"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=320000)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--out", default="dmm_diag")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tuned, refs, params_for = bench_setup(a.bench)
    print(f"Tuned parameters: {'week 6' if tuned else 'NOT FOUND, week-4 parameters'}", flush=True)
    ref_cache = {}

    def ref(fam, s):
        if (fam, s) not in ref_cache:
            Q, c = FAMILIES[fam](s)
            ref_cache[(fam, s)] = reference(fam, s, Q, c, refs)
        return ref_cache[(fam, s)]

    with ProcessPoolExecutor(a.jobs) as ex:
        # part 1
        jobs = [(f, s, params_for(f), a.trace_steps, a.log_every, ref(f, s)) for f in a.trace_families for s in range(a.trace_seeds)]
        rows = []
        for r in ex.map(run_trace, jobs):
            rows += r
            last = r[-1]
            print(f"  trace {last['family']} seed {last['seed']}: gap {100 * last['gap_best']:.2f}%, flips at end {last['flips']}, "
                  f"unsat {100 * last['unsat_w']:.1f}%, x_l at cap {100 * last['xl_at_cap']:.0f}%, dt {last['dt']:.4f}", flush=True)
        tr = pd.DataFrame(rows)
        tr.to_csv(os.path.join(a.out, "trace.csv"), index=False)
        # part 2
        jobs = [(f, s, params_for(f), a.steps, v, ref(f, s)) for f in a.families for s in range(a.seeds) for v in a.variants]
        jobs.sort(key=lambda j: -COST.get(j[0], 1))
        rows = []
        for r in ex.map(run_control, jobs):
            rows.append(r)
            print(f"  control {r['family']} seed {r['seed']} {r['variant']}: gap {100 * r['gap']:.2f}% ({r['seconds']:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "controls.csv"), index=False)
    ct = pd.DataFrame(rows)

    L = ["# Week 10: DMM diagnostic", "", "## State at the end of the trace runs (mean over seeds)", "",
         "Frozen = no voltage sign flips in the last 20% of the run while clauses are still unsatisfied.", "",
         "| Family | Gap | Unsat weight | Flips (last log) | Frozen | x_s mean | x_s near 0 | x_l median | x_l at cap | dt | Saturated v |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, g in tr.groupby("family", sort=False):
        ends, frozen = [], []
        for _, h in g.groupby("seed"):
            ends.append(h.iloc[-1])
            tail = h[h.step >= 0.8 * h.step.max()]
            frozen.append(bool(tail.flips.sum() == 0 and tail.unsat_w.min() > 0))
        e = pd.DataFrame(ends)
        L.append(f"| {fam} | {100 * e.gap_best.mean():.2f}% | {100 * e.unsat_w.mean():.2f}% | {e.flips.mean():.1f} | "
                 f"{sum(frozen)}/{len(frozen)} | {e.xs_mean.mean():.3f} | {100 * e.xs_low.mean():.0f}% | {e.xl_median.mean():.3g} | "
                 f"{100 * e.xl_at_cap.mean():.0f}% | {e.dt.mean():.4f} | {100 * e.v_saturated.mean():.0f}% |")
    L += ["", f"## Controls, same total budget ({a.steps} steps): median gap (share within 1%)", "",
          "| Family | " + " | ".join(a.variants) + " |", "|---|" + "---|" * len(a.variants)]
    for fam in a.families:
        g = ct[ct.family == fam]
        cells = []
        for v in a.variants:
            h = g[g.variant == v].gap
            cells.append(f"{100 * h.median():.2f}% ({(h <= 0.01).mean():.0%})" if len(h) else "-")
        L.append(f"| {fam} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
