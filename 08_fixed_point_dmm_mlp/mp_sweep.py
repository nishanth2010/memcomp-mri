#!/usr/bin/env python3
"""
Week 10 (CPU): mixed-precision QUBO with low bit-widths (plan E11, accuracy-cost frontier).

Week 7 found the break point at 3 bits (3 bits = FP32, 2 bits loses ~2 points at K = 2, 1 bit
loses a lot), so with B = {4, 8} (week 5) the precision choice was free. Here, for each
hold-out model (runs_holdout/), bit set, K and cost weight l3, the QUBO is solved by tabu and by
greedy swap search and the mask is scored on the test fold (logistic regression on the selected
channels at their chosen bit-widths, as in weeks 4-5). References: mRMR with every channel at
one fixed bit-width b, for each b in the set.

Usage: python 08_fixed_point_dmm_mlp/mp_sweep.py --jobs 3
Writes mp_sweep/<arch>/seed<s>/outer<f>/results.csv (+ preds.npz: test probabilities per row,
used by the week-12 statistics) and mp_sweep/all_results.csv, mp_sweep/report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from mp_select import Fold, decode, fold_paths, mrmr_b, solve, score
from qubo import energy

BITSETS = {"123": (1, 2, 3), "1234": (1, 2, 3, 4), "48": (4, 8)}


def run_model(args):
    arch, s, f, path, a = args
    od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}")
    if os.path.exists(os.path.join(od, "results.csv")):
        return f"{arch} seed {s} outer {f}: done, skipped"
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    fold = Fold(path, arch, a.pool)
    rows, preds = [], {}

    def add(r, ch, bits, C_row=None):
        m, p = score(fold, ch, bits)
        r.update(m, channels=len(ch), mean_bits=float(np.mean(bits)) if len(bits) else np.nan,
                 hw_cost=float(C_row) if C_row is not None else np.nan,
                 mask=" ".join(f"{c}:{b}" for c, b in zip(ch, bits)), arch=arch, seed=s, outer_fold=f)
        key = f"r{len(rows)}"
        r["pred_key"] = key
        preds[key] = p
        rows.append(r)

    for bs in a.bitsets:
        bits = BITSETS[bs]
        nb = len(bits)
        for K in a.K:
            # references: mRMR at one fixed bit-width
            for k, b in enumerate(bits):
                sel = mrmr_b(fold.R(bits), fold.D(0.0), K, k)
                C = fold.qubo(bits, K)[2]
                add(dict(bitset=bs, K=K, l3=np.nan, method=f"mrmr_{b}bit", energy=np.nan), fold.pool[sel], [b] * K,
                    C[sel, k].sum())
            for l3 in a.l3:
                Q, c, C = fold.qubo(bits, K, tau=a.tau, l3=l3)
                for method in a.solvers:
                    x = solve(Q, c, nb, method, K, R=fold.R(bits), seed=f)
                    ch, b_list, sel, kidx = decode(x, nb, bits, fold.pool)
                    add(dict(bitset=bs, K=K, l3=l3, method=method, energy=energy(Q, c, x)), ch, b_list,
                        C[sel, kidx].sum() if len(sel) else 0.0)
    pd.DataFrame(rows).to_csv(os.path.join(od, "results.csv"), index=False)
    np.savez_compressed(os.path.join(od, "preds.npz"), y=fold.te["y"], group_id=fold.te["group_id"],
                        index=fold.te["index"], **preds)
    return f"{arch} seed {s} outer {f}: {len(rows)} masks ({time.time() - t0:.0f}s)"


def report(out):
    parts = [pd.read_csv(os.path.join(r, "results.csv"), dtype={"bitset": str}) for r, _, fs in os.walk(out) if "results.csv" in fs]
    if not parts:
        return
    df = pd.concat(parts)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    L = ["# Week 10: mixed-precision QUBO with low bit-widths", "",
         "Mean over models. Cost = last-stage MAC + memory cost relative to one 8-bit channel (so K 8-bit channels cost 2K).",
         "Each cell: test macro-F1 / cost / mean bits of the selected channels.", ""]
    for arch, g in df.groupby("arch"):
        L += [f"## {arch}", ""]
        for bs, h in g.groupby("bitset"):
            l3s = sorted(h.l3.dropna().unique())
            refs = sorted(m for m in h.method.unique() if m.startswith("mrmr"))
            L += [f"### Bit set {{{', '.join(bs)}}}", "",
                  "| K | " + " | ".join(f"tabu l3={v:g}" for v in l3s) + " | " + " | ".join(refs) + " |",
                  "|---|" + "---|" * (len(l3s) + len(refs))]
            for K, k in h.groupby("K"):
                cells = []
                for v in l3s:
                    t = k[(k.method == "tabu") & (k.l3 == v)]
                    cells.append(f"{t.test_macro_f1.mean():.3f} / {t.hw_cost.mean():.2f} / {t.mean_bits.mean():.1f}")
                for m in refs:
                    t = k[k.method == m]
                    cells.append(f"{t.test_macro_f1.mean():.3f} / {t.hw_cost.mean():.2f}")
                L.append(f"| {K} | " + " | ".join(cells) + " |")
            L.append("")
        t = g[g.method.isin(["tabu", "greedy"])].pivot_table(index=["bitset", "K", "l3", "seed", "outer_fold"],
                                                             columns="method", values="energy")
        if {"tabu", "greedy"} <= set(t.columns):
            gap = (t.greedy - t.tabu) / t.tabu.abs()
            L += [f"Greedy swap vs tabu energy: greedy lower in {(gap < -1e-9).mean():.0%}, equal in "
                  f"{(gap.abs() <= 1e-9).mean():.0%}, higher in {(gap > 1e-9).mean():.0%} of QUBOs (median gap {100 * gap.median():.2f}%).", ""]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--archs", nargs="+", default=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--bitsets", nargs="+", default=list(BITSETS))
    ap.add_argument("--K", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--l3", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--solvers", nargs="+", default=["tabu", "greedy"])
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--out", default="mp_sweep")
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
