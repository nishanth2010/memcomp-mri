#!/usr/bin/env python3
"""
Step 3 of week 3: summarise run_selection.py over outer folds and seeds.

Writes selection_results/summary.md and all_results.csv:
  - per architecture, K and method: mean (sd) test macro-F1, patient macro-F1, hardware cost,
    QUBO energy gap to the best of SA/tabu/DMM, and solve time
  - the Gate-1 check (plan): share of instances where the DMM is within 1% of the best energy

Usage
  python 03_selection_qubo/summarize_selection.py --sel selection --out selection_results
"""
import argparse
import glob
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default="selection")
    ap.add_argument("--out", default="selection_results")
    a = ap.parse_args()
    frames = []
    for p in sorted(glob.glob(os.path.join(a.sel, "*", "seed*", "outer*", "results.csv"))):
        parts = p.split(os.sep)
        d = pd.read_csv(p)
        d["arch"], d["seed"], d["outer_fold"] = parts[-4], parts[-3], parts[-2]
        frames.append(d)
    if not frames:
        sys.exit(f"No results under {a.sel}/")
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "all_results.csv"), index=False)

    def ms(s):
        return f"{s.mean():.3f} ({s.std():.3f})" if len(s) > 1 else f"{s.mean():.3f}"

    lines = ["# Week-3 channel selection results", "",
             f"{df.groupby(['arch', 'seed', 'outer_fold']).ngroups} outer folds in total. "
             "Values are mean (sd) over outer folds and seeds.", ""]
    for arch, g in df.groupby("arch"):
        lines += [f"## {arch}", "",
                  "| K | Method | Folds | Test macro-F1 | Patient macro-F1 | 4-bit / 8-bit | HW cost | Energy gap | Time (s) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        order = {m: i for i, m in enumerate(["all_fp32", "all_8bit", "topk", "random", "mrmr", "sa", "tabu", "dmm", "dmm_plain"])}
        for (K, m), h in sorted(g.groupby(["K", "method"]), key=lambda t: (-t[0][0] if t[0][1].startswith("all") else t[0][0], order.get(t[0][1], 99))):
            gap = h["energy_gap_vs_best"].dropna() if "energy_gap_vs_best" in h else pd.Series(dtype=float)
            lines.append(f"| {K} | {m} | {len(h)} | {ms(h['test_macro_f1'])} | {ms(h['patient_macro_f1'])} | "
                         f"{h['n4'].mean():.1f} / {h['n8'].mean():.1f} | {h['hw_cost'].mean():.1f} | "
                         f"{(100 * gap.mean()):.2f}% |" .replace("nan%", "-") + f" {h['time_s'].mean():.1f} |")
        dm = g[g["method"] == "dmm"]
        if len(dm):
            ok = (dm["energy_gap_vs_best"] <= 0.01).mean()
            lines += ["", f"**Gate 1 (DMM within 1% of the best energy):** {ok:.0%} of {len(dm)} instances "
                          f"(target 95%).", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
