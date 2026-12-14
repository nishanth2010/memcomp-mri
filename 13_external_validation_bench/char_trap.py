#!/usr/bin/env python3
"""
W1, part 3: figures for the mechanism and the scaling of the DMM (for the characterisation section).

1. Trap traces: one long float DMM run with the long-term memory (LTM) on and one with it off, on a weighted
   MAX-2-SAT and a 3D spin-glass instance (seed 0), logging every --log steps: best-energy gap, share of saturated
   voltages, mean x_s, median x_l and the time step dt (week-10 finding: with LTM on, v saturates, dt sits at its
   floor and the search freezes on frustrated weighted problems).
2. Scaling: if dmm_scaling/scaling.csv (weeks 7-9) exists, the median gap against steps per family, and if
   dmm_final/results.csv (weeks 13-15) exists, the gap of the chosen variant against problem size.

Usage (the repository root):  python 13_external_validation_bench/char_trap.py
Writes characterisation/trap_trace.csv, trap_<family>.png, scaling_steps.png, gap_vs_n.png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from bench_instances import FAMILIES
from dmm_core import bench_setup, dmm_run, reference
from qubo import to_ising, to_max2sat


def one(job):
    fam, ltm, steps, log, bench = job
    _, refs, params_for = bench_setup(bench)
    Q, c = FAMILIES[fam](0)
    p = dict(params_for(fam))
    if not ltm:
        p["alpha"] = 0.0
    r = dmm_run(Q, c, to_max2sat(*to_ising(Q, c)), p, steps, 0, log_every=log)
    ref = min(reference(fam, 0, Q, c, refs), r["best"])
    t = pd.DataFrame(r["trace"])
    t["family"], t["ltm"] = fam, "on" if ltm else "off"
    t["gap_best"] = (t.best - ref) / abs(ref)
    t["gap_now"] = (t.energy - ref) / abs(ref)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=["max2sat_200", "sg3d_8"])
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--log", type=int, default=200)
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--out", default="characterisation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    jobs = [(f, ltm, a.steps, a.log, a.bench) for f in a.families for ltm in (True, False)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        T = pd.concat(list(ex.map(one, jobs)))
    T.to_csv(os.path.join(a.out, "trap_trace.csv"), index=False)
    cols = [("gap_best", "best gap"), ("gap_now", "current gap"), ("v_saturated", "share |v| = 1"),
            ("xs_mean", "mean x_s"), ("xl_median", "median x_l"), ("dt", "dt")]
    for f, g in T.groupby("family"):
        fig, ax = plt.subplots(2, 3, figsize=(11, 5.5))
        for k, (col, lab) in enumerate(cols):
            A = ax.flat[k]
            for ltm, h in g.groupby("ltm"):
                A.plot(h.step, h[col], label=f"LTM {ltm}", lw=0.9)
            A.set_title(lab, fontsize=9)
            A.set_xlabel("step")
            if col in ("dt", "xl_median"):
                A.set_yscale("log")
        ax.flat[0].legend(fontsize=8)
        fig.suptitle(f"{f}, seed 0: DMM state with long-term memory on and off", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"trap_{f}.png"), dpi=130)
        plt.close(fig)
        print(f"{f}: final best gap LTM on {g[g.ltm == 'on'].gap_best.iloc[-1]:.2%}, off {g[g.ltm == 'off'].gap_best.iloc[-1]:.2%}; "
              f"share saturated v (last 25%) on {g[(g.ltm == 'on') & (g.step > 0.75 * a.steps)].v_saturated.mean():.0%}, "
              f"off {g[(g.ltm == 'off') & (g.step > 0.75 * a.steps)].v_saturated.mean():.0%}")
    sp = "dmm_scaling/scaling.csv"
    if os.path.exists(sp):
        S = pd.read_csv(sp)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for f, g in S.groupby("family"):
            m = g.groupby("steps").gap.median()
            ax.plot(m.index, 100 * m.values, marker="o", label=f)
        ax.set_xscale("log")
        ax.set_xlabel("DMM steps")
        ax.set_ylabel("median gap to best known (%)")
        ax.legend(fontsize=7)
        ax.set_title("Weeks 7-9: the gap plateaus, more steps do not help", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "scaling_steps.png"), dpi=130)
        print("scaling_steps.png written")
    fp = "dmm_final/results.csv"
    if os.path.exists(fp):
        D = pd.read_csv(fp)
        D = D[(D.split == "test")]
        ch = pd.read_json("dmm_final/choice.json", typ="series") if os.path.exists("dmm_final/choice.json") else None
        if ch is not None:
            D = D[D.apply(lambda r: r.variant == ch.get(r.family), axis=1)]
        D["n"] = D.family.map(lambda f: FAMILIES[f](0)[0].shape[0])
        D["kind"] = D.family.str.rsplit("_", n=1).str[0]
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for (kind, model), g in D.groupby(["kind", "model"]):
            m = g.groupby("n").gap.median()
            ax.plot(m.index, 100 * m.values, marker="o", ls="-" if model == "float" else "--", label=f"{kind} {model}")
        ax.set_xlabel("variables n")
        ax.set_ylabel("median gap (%)")
        ax.set_title("Weeks 13-15: chosen variant, gap grows with n", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "gap_vs_n.png"), dpi=130)
        print("gap_vs_n.png written")


if __name__ == "__main__":
    main()
