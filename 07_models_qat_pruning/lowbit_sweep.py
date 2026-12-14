#!/usr/bin/env python3
"""
Week 7 (CPU): where does feature precision start to hurt? Week 5 found 4-bit = 8-bit.

For every hold-out model (runs_holdout/, week 4) and K, the mRMR channel set (from the hold-out
fold) is scored with every channel quantised to b bits, b in {1, 2, 3, 4, 8}, and in FP32.
The bit-width set for the mixed-precision QUBO should straddle the point where accuracy drops.

Usage: python 07_models_qat_pruning/lowbit_sweep.py
Writes lowbit_sweep/results.csv and lowbit_sweep/report.md
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from qubo import quant_ranges, redundancy, relevance
from run_selection import score_mask
from solvers import select_mrmr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--K", type=int, nargs="+", default=[2, 4, 8, 16, 64])
    ap.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3, 4, 8])
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--out", default="lowbit_sweep")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.runs, "*", "seed*", "outer*", "sel_embeddings.npz"))):
        arch, seed, fold = p.split(os.sep)[-4:-1]
        z = np.load(p, allow_pickle=True)
        F, y = z["holdout_emb"].astype(np.float64), z["holdout_y"]
        tr = dict(emb=z["train_emb"], y=z["train_y"])
        te = dict(emb=z["test_emb"], y=z["test_y"], group_id=z["test_group_id"])
        R_all = relevance(F, y, *quant_ranges(F))
        pool = np.sort(np.argsort(-R_all.max(1), kind="stable")[:min(a.pool, F.shape[1])])
        Dfull = redundancy(F[:, pool], 0.0)
        lo, hi = quant_ranges(tr["emb"].astype(np.float64))
        for K in a.K:
            if K >= len(pool):
                continue
            ch = pool[np.nonzero(select_mrmr(R_all[pool], Dfull, K).reshape(-1, 2).any(1))[0]]
            for b in a.bits + [None]:
                r = dict(arch=arch, seed=seed, outer_fold=fold, K=K, bits="fp32" if b is None else b)
                r.update(score_mask(tr, te, ch, None if b is None else [b] * len(ch), lo, hi, "logreg"))
                rows.append(r)
        print(f"  {arch} {seed} {fold}: done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "results.csv"), index=False)
    df = pd.DataFrame(rows)
    L = ["# Feature precision break-point (mRMR channels, all at b bits)", "",
         "Mean test macro-F1 over folds and seeds.", ""]
    for arch, g in df.groupby("arch"):
        t = g.pivot_table(index="K", columns="bits", values="test_macro_f1", aggfunc="mean")
        L += [f"## {arch}", "", "| K | " + " | ".join(f"{c} bit" if c != "fp32" else "FP32" for c in t.columns) + " |",
              "|---|" + "---|" * len(t.columns)]
        for K, r in t.iterrows():
            L.append(f"| {K} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
        L.append("")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
