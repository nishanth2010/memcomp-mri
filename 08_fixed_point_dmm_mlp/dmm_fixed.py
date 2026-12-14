#!/usr/bin/env python3
"""
Week 11 (CPU): fixed-point DMM golden model, the reference the RTL must match bit-exactly (Gate 2),
and the plan's fixed-point ablation (16 / 12 / 8 bits).

Formats (fractional bits; truncation after every Euler step, dt rounded down to a power of two,
clause weights quantised):
  float  the floating-point model of weeks 6-10
  fx16   v Q2.14, x_s Q1.15, x_l Q10.6 (cap 1024), 16-bit weights   (the plan's RTL formats)
  fx12   v Q2.10, x_s Q1.11, x_l Q10.2, 12-bit weights
  fx8    v Q2.6,  x_s Q1.7,  x_l Q8.0 (cap 256), 8-bit weights
Same instances, seeds, parameters and restarts for every format, so the gaps are paired.

Usage: python 08_fixed_point_dmm_mlp/dmm_fixed.py --jobs 6
Writes dmm_fixed/results.csv and dmm_fixed/report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import _paths  # noqa: F401
from bench_instances import FAMILIES
from dmm_core import FORMATS, bench_setup, dmm_run, reference
from qubo import to_ising, to_max2sat


def one(args):
    fam, seed, p, steps, restarts, fmt, ref = args
    Q, c = FAMILIES[fam](seed)
    t = time.perf_counter()
    out = dmm_run(Q, c, to_max2sat(*to_ising(Q, c)), p, steps, seed, restarts=restarts, fx=FORMATS[fmt])
    return dict(family=fam, seed=seed, format=fmt, energy=out["best"], ref=ref, gap=(out["best"] - ref) / abs(ref),
                seconds=time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=["sg3d_6", "sg3d_8", "sk_128", "max2sat_200"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--out", default="dmm_fixed")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _, refs, params_for = bench_setup(a.bench)
    jobs = []
    for fam in a.families:
        for s in range(a.seeds):
            Q, c = FAMILIES[fam](s)
            r = reference(fam, s, Q, c, refs)
            jobs += [(fam, s, params_for(fam), a.steps, a.restarts, f, r) for f in a.formats]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, jobs):
            rows.append(r)
            print(f"  {r['family']} seed {r['seed']} {r['format']}: gap {100 * r['gap']:.2f}% ({r['seconds']:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "results.csv"), index=False)
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=["family", "seed"], columns="format", values="gap")
    L = ["# Week 11: fixed-point DMM", "", f"{a.restarts} restarts x {a.steps // a.restarts} steps. "
         "Median gap to the best known energy (share within 1%), then the median paired change against float in points.", "",
         "| Family | " + " | ".join(a.formats) + " |", "|---|" + "---|" * len(a.formats)]
    for fam in a.families:
        cells = []
        for f in a.formats:
            g = w.loc[fam, f] if f in w else pd.Series(dtype=float)
            d = (w.loc[fam, f] - w.loc[fam, "float"]).median() if "float" in w and f != "float" else None
            cells.append(f"{100 * g.median():.2f}% ({(g <= 0.01).mean():.0%})" + (f", {100 * d:+.2f}" if d is not None else ""))
        L.append(f"| {fam} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
