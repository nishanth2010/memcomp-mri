#!/usr/bin/env python3
"""
Weeks 16-18: one results table for the plan's experiments E1-E12, collected from every earlier run,
plus the paper's figures. Nothing is re-trained here; missing inputs are reported as missing.

  E1/E2   FP32 CNNs, test macro-F1           runs_holdout/<arch>/seed*/outer*/metrics.json
  (QAT)   quantised CNNs                     runs_qat/all_results.csv, runs_qat_v2/all_results.csv
  E3      all channels at 8 bits, int MLP    mlp_fixed/all_results.csv (method all8, 24-bit acc)
  E4/E5   top-K / mRMR at 3 bits, int MLP    mlp_fixed (topk3, mrmr3)
  E6      L1-norm pruning + fine-tune        runs_pruned/all_results.csv (l1norm, and qubo for reference)
  E7-E10  QUBO solvers, int MLP              selection_hw/all_results.csv (this package)
  E11     K x bit-set sweep                  mp_sweep/all_results.csv (accuracy-cost frontier)
  E12     re-selection on external patients  not run yet (needs an external data set)
Every number is the mean over models (seeds x outer folds) with the standard deviation; for the
solver rows also the median energy gap. The integer-MLP rows use the given embedding source.

Usage: python 10_selection_hw_etable/e_table.py [--source fp32] [--K 4 8 16]
Writes e_table/e_table.md, e_table/e_table.csv, e_table/frontier_<arch>.png, e_table/solvers.png
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ARCHS = ["mobilenet_v3_small", "resnet18"]
SHORT = {"mobilenet_v3_small": "MobileNetV3-S", "resnet18": "ResNet-18"}


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def cnn_f1(runs, arch):
    v = []
    for p in glob.glob(os.path.join(runs, arch, "seed*", "outer*", "metrics.json")):
        m = json.load(open(p)).get("test", {})
        if "macro_f1" in m:
            v.append(m["macro_f1"])
    return np.array(v)


def fmt(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return "–"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="fp32", help="embedding source for the integer-MLP rows (fp32 or qat_w4a4)")
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--acc", type=int, default=24)
    ap.add_argument("--out", default="e_table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mf, sh = read("mlp_fixed/all_results.csv"), read("selection_hw/all_results.csv")
    pr, qat, qat2 = read("runs_pruned/all_results.csv"), read("runs_qat/all_results.csv"), read("runs_qat_v2/all_results.csv")
    sw = read("mp_sweep/all_results.csv")
    rows = []

    def add(exp, desc, arch, K, vals, extra=""):
        rows.append(dict(experiment=exp, description=desc, arch=arch, K=K, n=int(np.sum(~np.isnan(np.asarray(vals, float)))),
                         mean=float(np.nanmean(vals)) if len(vals) else np.nan, cell=fmt(vals), extra=extra))

    for arch in ARCHS:
        add("E1/E2", "FP32 CNN (full network)", arch, None, cnn_f1("runs_holdout", arch))
        for df, label in [(qat, "QAT CNN"), (qat2, "QAT CNN, per-channel act. ranges")]:
            if df is not None:
                for cfg, g in df[df.arch == arch].groupby("config"):
                    if str(cfg).startswith("W32"):
                        continue
                    add("(QAT)", f"{label} {cfg}", arch, None, g.qat_test_macro_f1.to_numpy(), f"{g.size_mb.mean():.2f} MB")
        if mf is not None:
            m = mf[(mf.arch == arch) & (mf.source == a.source) & (mf.acc_bits == a.acc)]
            add("E3", "all channels, 8 bit, int MLP", arch, None, m[m.method == "all8"].int_macro_f1.to_numpy())
            for K in a.K:
                pick = [("topk3", "E4", "top-K relevance, 3 bit"), ("mrmr3", "E5", "greedy mRMR, 3 bit")]
                if sh is None:
                    pick.append(("qubo", "E7", "QUBO (tabu), bits {1,2,3}"))
                for meth, e, d in pick:
                    g = m[(m.method == meth) & (m.K == K)]
                    add(e, d, arch, K, g.int_macro_f1.to_numpy(), f"{g.mean_bits.mean():.2f} bits" if len(g) else "")
        if pr is not None:
            for K in a.K:
                for meth, e, d in [("l1norm", "E6", "L1-norm pruning + fine-tune (CNN)"), ("qubo", "E6", "QUBO pruning + fine-tune (CNN)")]:
                    g = pr[(pr.arch == arch) & (pr.method == meth) & (pr.K == K)]
                    add(e, d, arch, K, g.after_test_macro_f1.to_numpy())
        if sh is not None:
            s = sh[(sh.arch == arch) & (sh.source == a.source)]
            names = dict(tabu="tabu", greedy="greedy swap", sa="simulated annealing", sb="simulated bifurcation",
                         sb_ls="sim. bifurcation + swap polish", gurobi="Gurobi", ga="genetic algorithm", pso="binary PSO",
                         dmm_w4="DMM float, week-4 tuned", dmm_noltm="DMM float, no LTM + restarts",
                         dmm_w4_int="DMM RTL model, week-4 tuned", dmm_noltm_int="DMM RTL model, no LTM + restarts")
            for K in a.K:
                for meth, d in names.items():
                    g = s[(s.method == meth) & (s.K == K)]
                    if len(g):
                        add(g.experiment.iloc[0], d, arch, K, g.int_macro_f1.to_numpy(),
                            f"gap {100 * g.gap.median():.1f}%, best {100 * (g.gap <= 1e-9).mean():.0f}%, {g.time_s.mean():.1f} s")
        if sw is not None:
            for K in a.K:
                g = sw[(sw.arch == arch) & (sw.K == K) & (sw.method == "tabu")]
                if len(g):
                    add("E11", "QUBO, all bit sets and l3 (see frontier figure)", arch, K, g.test_macro_f1.to_numpy(),
                        f"cost {g.hw_cost.min():.1f}–{g.hw_cost.max():.1f}")
        add("E12", "re-selection on 10 external calibration patients", arch, None, [], "not run: needs an external data set")
    df = pd.DataFrame(rows)
    df = df[(df.n > 0) | (df.experiment == "E12")]
    rank = {e: i for i, e in enumerate(["E1/E2", "(QAT)", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12"])}
    df = df.iloc[np.argsort(df.experiment.map(rank).to_numpy(), kind="stable")]
    df.to_csv(os.path.join(a.out, "e_table.csv"), index=False)

    L = ["# Experiments E1–E12", "", f"Test macro-F1, mean ± SD over models (seeds × outer folds). Integer-MLP rows: "
         f"embeddings '{a.source}', {a.acc}-bit accumulators. Solver rows: median energy gap to the best solver, share "
         "of QUBOs where the solver found that best, mean time.", ""]
    for arch in ARCHS:
        d = df[df.arch == arch]
        if d.empty:
            continue
        L += [f"## {SHORT[arch]}", "", "| Exp. | Method | All channels | " + " | ".join(f"K = {k}" for k in a.K) + " | Notes |",
              "|---|---|---|" + "---|" * len(a.K) + "---|"]
        for (e, desc), g in d.groupby(["experiment", "description"], sort=False):
            if g.K.isna().all():
                cells = [g.cell.iloc[0]] + [""] * len(a.K)
                note = g.extra.iloc[0]
            else:
                cells = [""] + [g[g.K == k].cell.iloc[0] if (g.K == k).any() else "–" for k in a.K]
                note = " / ".join(x for x in g.extra if x)
            L.append(f"| {e} | {desc} | " + " | ".join(cells) + f" | {note} |")
        L.append("")
    open(os.path.join(a.out, "e_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    figures(sw, sh, a)


def figures(sw, sh, a):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped")
        return
    if sw is not None:
        for arch in ARCHS:
            g = sw[sw.arch == arch]
            if g.empty:
                continue
            fig, ax = plt.subplots(figsize=(6, 4.2))
            pts = g.groupby(["method", "bitset", "K", "l3"], dropna=False).agg(cost=("hw_cost", "mean"), f1=("test_macro_f1", "mean")).reset_index()
            uni = pts[pts.method.astype(str).str.startswith("mrmr")]
            qb = pts[pts.method == "tabu"]
            ax.scatter(qb.cost, qb.f1, s=16, c="#2a6fdb", label="QUBO (bit sets × l3)")
            ax.scatter(uni.cost, uni.f1, s=26, marker="s", c="#d9822b", label="mRMR, uniform precision")
            P = pts.sort_values(["cost", "f1"], ascending=[True, False])
            front, best = [], -1
            for _, r in P.iterrows():
                if r.f1 > best:
                    front.append(r)
                    best = r.f1
            if front:
                F = pd.DataFrame(front)
                ax.step(F.cost, F.f1, where="post", c="#444", lw=1, label="Pareto front")
            ax.set_xlabel("hardware cost (8-bit channel = 1)")
            ax.set_ylabel("test macro-F1 (mean over models)")
            ax.set_title(f"E11 accuracy–cost frontier, {SHORT[arch]}")
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, f"frontier_{arch}.png"), dpi=200)
            plt.close(fig)
    if sh is not None and len(sh):
        order = [m for m in ["tabu", "greedy", "sa", "sb", "sb_ls", "gurobi", "ga", "pso", "dmm_w4", "dmm_noltm",
                             "dmm_w4_int", "dmm_noltm_int"] if m in set(sh.method)]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        data = [100 * sh[sh.method == m].gap.clip(lower=1e-4).to_numpy() for m in order]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=35, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("energy gap to best solver (%)")
        ax.set_title("E7–E10 on the MRI selection QUBOs")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "solvers.png"), dpi=200)
        plt.close(fig)
    print(f"Figures in {a.out}/")


if __name__ == "__main__":
    main()
