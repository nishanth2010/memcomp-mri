#!/usr/bin/env python3
"""
Weeks 13-15 (CPU): the final DMM round before Gate 1, done without touching the test set for choices.

Week 10 showed: many restarts or kicks fix most of the spin-glass gap, switching the long-term
memory (LTM) off solves SK, nothing fixed weighted MAX-2-SAT. Here six variants, all at the same
budget (--steps, default 320k), are compared:
  r1, r64, kick  (1 run / 64 restarts / 1 run with kicks after 5k stalled steps)  x  LTM on / off
1. On the week-6 TRAINING instances (seeds 100-102), each family picks its variant (lowest median gap).
2. On the TEST instances (seeds 0-9) every variant is run (for transparency), and Gate 1 is scored with
   the variant chosen in step 1.
3. The chosen variant is also run on the integer hardware model (dmm_int.py, the RTL's golden model)
   with x_l fraction bits 22 (the RTL default) and 6 (the plan's Q10.6). Kick maps to r64 there
   (restarts are driven by the host).

Usage: python 09_rtl_reference_cores/dmm_final.py --jobs 10
Writes dmm_final/results.csv, dmm_final/choice.json, dmm_final/report.md
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import _paths  # noqa: F401
import dmm_int as DI
from bench_instances import FAMILIES
from dmm_core import bench_setup, dmm_run, reference
from qubo import to_ising, to_max2sat

VARIANTS = {
    "r1": dict(restarts=1), "r1_noLTM": dict(restarts=1, ltm=False),
    "r64": dict(restarts=64), "r64_noLTM": dict(restarts=64, ltm=False),
    "kick": dict(restarts=1, kick=True), "kick_noLTM": dict(restarts=1, kick=True, ltm=False),
}
COST = dict(sk_256=40, sk_128=10, sg3d_10=4, max2sat_400=4, sg3d_8=2, max2sat_200=2, sg3d_6=1)
TRAIN_SEEDS = [100, 101, 102]


def one(job):
    fam, seed, var, model, p, steps, ref, split = job
    Q, c = FAMILIES[fam](seed)
    sat = to_max2sat(*to_ising(Q, c))
    v = VARIANTS[var]
    pp = dict(p, alpha=0.0) if not v.get("ltm", True) else dict(p)
    t = time.perf_counter()
    if model == "float":
        e = dmm_run(Q, c, sat, pp, steps, seed, restarts=v["restarts"],
                    kick=dict(stall_checks=500, frac=0.1) if v.get("kick") else None)["best"]
    else:
        xf = 22 if model == "int_xf22" else 6
        restarts = 64 if v.get("kick") else v["restarts"]
        e, _ = DI.solve(Q, c, sat, pp, steps, seed, restarts=restarts, xf=xf)
    return dict(family=fam, seed=seed, split=split, variant=var, model=model, energy=float(e), ref=ref,
                gap=(e - ref) / abs(ref), seconds=time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=["sg3d_6", "sg3d_8", "sg3d_10", "sk_128", "max2sat_200", "max2sat_400"])
    ap.add_argument("--test-seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=320000)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--out", default="dmm_final")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _, refs, params_for = bench_setup(a.bench)
    path = os.path.join(a.out, "results.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set() if done.empty else set(zip(done.family, done.seed, done.variant, done.model))
    rows = done.to_dict("records")

    def ref_for(fam, s):
        rp = os.path.join(a.bench, "tune", f"ref_{fam}.json")
        if s in TRAIN_SEEDS and os.path.exists(rp):
            r = json.load(open(rp)).get(str(s))
            if r is not None:
                return float(r)
        Q, c = FAMILIES[fam](s)
        return reference(fam, s, Q, c, refs)

    def run(jobs, label):
        jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in have]
        jobs.sort(key=lambda j: -COST.get(j[0], 1))
        print(f"{label}: {len(jobs)} runs on {a.jobs} processes", flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            for r in ex.map(one, jobs):
                rows.append(r)
                have.add((r["family"], r["seed"], r["variant"], r["model"]))
                print(f"  {r['split']} {r['family']} seed {r['seed']} {r['variant']} {r['model']}: gap {100 * r['gap']:.2f}% "
                      f"({r['seconds']:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)

    # 1. training instances -> choice per family
    run([(f, s, v, "float", params_for(f), a.steps, ref_for(f, s), "train")
         for f in a.families for s in TRAIN_SEEDS for v in a.variants], "Training instances")
    df = pd.DataFrame(rows)
    tr = df[(df.split == "train") & (df.model == "float")]
    choice = {f: str(tr[tr.family == f].groupby("variant").gap.median().idxmin()) for f in a.families}
    json.dump(choice, open(os.path.join(a.out, "choice.json"), "w"), indent=2)
    print("Chosen on training instances:", choice, flush=True)
    # 2. + 3. test instances
    test = [(f, s, v, "float", params_for(f), a.steps, ref_for(f, s), "test")
            for f in a.families for s in range(a.test_seeds) for v in a.variants]
    test += [(f, s, choice[f], m, params_for(f), a.steps, ref_for(f, s), "test")
             for f in a.families for s in range(a.test_seeds) for m in ("int_xf22", "int_xf6")]
    run(test, "Test instances")
    df = pd.DataFrame(rows)
    te = df[df.split == "test"]

    def cell(g):
        return f"{100 * g.median():.2f}% ({(g <= 0.01).mean():.0%})" if len(g) else "-"

    L = ["# Final DMM round (Gate 1)", "", f"Budget {a.steps} steps per instance. Median gap to the best known energy "
         "(share of instances within 1%). Variant chosen per family on the training instances (seeds 100-102).", "",
         "| Family | Chosen | Test, chosen (float) | Test, chosen (RTL model, x_l Q10.22) | Test, chosen (x_l Q10.6) | Best variant on test (optimistic) |",
         "|---|---|---|---|---|---|"]
    gate = []
    for f in a.families:
        g = te[te.family == f]
        ch = g[(g.variant == choice[f]) & (g.model == "float")].gap
        gate.append(ch)
        fl = g[g.model == "float"].groupby("variant").gap.median()
        L.append(f"| {f} | {choice[f]} | {cell(ch)} | {cell(g[(g.variant == choice[f]) & (g.model == 'int_xf22')].gap)} | "
                 f"{cell(g[(g.variant == choice[f]) & (g.model == 'int_xf6')].gap)} | {fl.idxmin()} {100 * fl.min():.2f}% |")
    allg = pd.concat(gate)
    hw = te[(te.model == "int_xf22") & te.apply(lambda r: r.variant == choice[r.family], axis=1)].gap
    L += ["", f"**Gate 1 (within 1% on 95% of test instances), chosen variants:** float {(allg <= 0.01).mean():.0%} of "
          f"{len(allg)} instances; RTL model {(hw <= 0.01).mean():.0%} of {len(hw)}.", "",
          "## All variants on the test instances (float)", "", "| Family | " + " | ".join(a.variants) + " |",
          "|---|" + "---|" * len(a.variants)]
    for f in a.families:
        g = te[(te.family == f) & (te.model == "float")]
        L.append(f"| {f} | " + " | ".join(cell(g[g.variant == v].gap) for v in a.variants) + " |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
