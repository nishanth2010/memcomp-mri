#!/usr/bin/env python3
"""Summarise cost_sweep.py: the accuracy-cost frontier per model and K, over folds and seeds.

Usage: python 05_selection_cost_sweep/summarize_sweep.py --sweep cost_sweep --out cost_sweep_results
"""
import argparse
import glob
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="cost_sweep")
    ap.add_argument("--out", default="cost_sweep_results")
    a = ap.parse_args()
    fr = []
    for p in sorted(glob.glob(os.path.join(a.sweep, "*", "seed*", "outer*", "results.csv"))):
        s = p.split(os.sep)
        fr.append(pd.read_csv(p).assign(arch=s[-4], seed=s[-3], outer_fold=s[-2]))
    if not fr:
        sys.exit("no results")
    df = pd.concat(fr, ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "all_results.csv"), index=False)
    df["l3"] = df["l3"].fillna(-1)
    n = df.groupby(["arch", "seed", "outer_fold"]).ngroups
    L = ["# Week-5 accuracy-cost frontier", "", f"{n} outer folds. Mean over folds and seeds. "
         "Cost: 2 per 8-bit channel, 1 per 4-bit channel (placeholder alphas).", ""]
    for arch, g in df.groupby("arch"):
        L += [f"## {arch}", "", "| K | Method | l3 | Test macro-F1 | Patient macro-F1 | 4-bit / 8-bit | HW cost |",
              "|---|---|---|---|---|---|---|"]
        for (K, m, l3), h in g.groupby(["K", "method", "l3"]):
            L.append(f"| {K} | {m} | {'-' if l3 < 0 else l3} | {h.test_macro_f1.mean():.3f} | "
                     f"{h.patient_macro_f1.mean():.3f} | {h.n4.mean():.1f} / {h.n8.mean():.1f} | {h.hw_cost.mean():.1f} |")
        L.append("")
    gs = df[df.method.isin(["tabu", "greedy_swap"])].pivot_table(index=["arch", "seed", "outer_fold", "K", "l3"],
                                                                  columns="method", values="energy")
    gap = (gs["greedy_swap"] - gs["tabu"]) / gs["tabu"].abs()
    L += ["## Greedy swap search vs tabu (QUBO energy)", "",
          f"- Median gap {gap.median():.2%}; within 1% of tabu on {(gap <= 0.01).mean():.0%} of {len(gap)} instances.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
