#!/usr/bin/env python3
"""
W1, part 1: accuracy-to-solution on the real selection QUBOs (no new solver runs; reads weeks 16-18 results).

Gate 1 measured the energy gap. For feature selection what matters is whether the chosen channel set is as
accurate as the best solver's. Pre-registered margin (strategy document, 7 Dec 2026): a mask is TARGET QUALITY
when its integer-MLP test macro-F1 is at least the tabu mask's F1 minus --margin (default 0.005 = 0.5 points)
on the same model, embedding source and K.

For every solver: share of QUBOs with a target-quality mask (Wilson 95% CI), mean ΔF1 vs tabu with a bootstrap
95% CI over models, median energy gap, median time; and the rank correlation between energy gap and ΔF1 over all
non-tabu solver runs (does a better energy buy a better classifier?). If an E12b result file is given, the same
is done for the re-selected masks on the external set (dmm64 against tabu64 on the same draws).

Usage (the repository root):  python 13_external_validation_bench/char_solution.py [--sel selection_hw/all_results.csv] [--e12b external/bdneuro/e12b.csv]
Writes characterisation/accuracy_to_solution.md, .csv and gap_vs_dF1.png
"""
import argparse
import os

import numpy as np
import pandas as pd

ORDER = ["tabu", "greedy", "sa", "sb", "sb_ls", "gurobi", "ga", "pso", "dmm_w4", "dmm_noltm", "dmm_w4_int", "dmm_noltm_int"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_ci(x, reps=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x)).mean() for _ in range(reps)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def table(df, key, ref, margin, order):
    """df: one row per (instance key..., method) with int_macro_f1, gap, time_s."""
    piv = df.pivot_table(index=key, columns="method", values="int_macro_f1", aggfunc="first")
    rows = []
    for meth in [o for o in order if o in piv.columns]:
        d = (piv[meth] - piv[ref]).dropna()
        sub = df[df.method == meth]
        ok = int((d >= -margin - 1e-12).sum())
        lo, hi = wilson(ok, len(d))
        clo, chi = boot_ci(d.to_numpy())
        rows.append(dict(method=meth, n=len(d), target_share=ok / len(d) if len(d) else np.nan, target_lo=lo, target_hi=hi,
                         dF1_mean=d.mean(), dF1_lo=clo, dF1_hi=chi, dF1_min=d.min() if len(d) else np.nan,
                         median_gap=sub.gap.median() if "gap" in sub else np.nan, median_time_s=sub.time_s.median()
                         if "time_s" in sub else np.nan))
    return pd.DataFrame(rows), piv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", default="selection_hw/all_results.csv")
    ap.add_argument("--e12b", nargs="*", default=[])
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--out", default="characterisation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from scipy.stats import spearmanr
    df = pd.read_csv(a.sel)
    df = df[~((df.arch == "mobilenet_v3_small") & (df.source == "qat_w4a4"))]      # broken week-8 quantiser (week 12)
    key = ["arch", "source", "seed", "outer_fold", "K"]
    L = ["# Accuracy-to-solution on the selection QUBOs (W1)", "",
         f"Target quality = integer-MLP test macro-F1 >= tabu's F1 - {a.margin} on the same model, source and K. "
         "Share with Wilson 95% CI; ΔF1 = solver - tabu, mean with bootstrap 95% CI over instances. "
         "MobileNetV3 W4A4 embeddings excluded (broken quantiser, week 12).", ""]
    allrows = []
    for (arch, src), g in df.groupby(["arch", "source"]):
        t, piv = table(g, key, "tabu", a.margin, ORDER)
        t.insert(0, "source", src)
        t.insert(0, "arch", arch)
        allrows.append(t)
        L += [f"## {arch}, {src} ({piv.shape[0]} QUBOs)", "",
              "| Solver | Target-quality share | ΔF1 vs tabu (95% CI) | Worst ΔF1 | Median energy gap | Median time |",
              "|---|---|---|---|---|---|"]
        for r in t.itertuples():
            L.append(f"| {r.method} | {r.target_share:.0%} [{r.target_lo:.0%}, {r.target_hi:.0%}] | {r.dF1_mean:+.4f} "
                     f"[{r.dF1_lo:+.4f}, {r.dF1_hi:+.4f}] | {r.dF1_min:+.4f} | {100 * r.median_gap:.1f}% | {r.median_time_s:.2f} s |")
        L.append("")
    # energy vs accuracy over all non-tabu runs
    piv = df.pivot_table(index=key, columns="method", values="int_macro_f1", aggfunc="first")
    ref = piv["tabu"]
    pts = []
    for meth in [m for m in piv.columns if m != "tabu"]:
        sub = df[df.method == meth].set_index(key)
        d = (sub.int_macro_f1 - ref.reindex(sub.index)).dropna()
        pts.append(pd.DataFrame(dict(method=meth, gap=sub.gap.reindex(d.index).to_numpy(), dF1=d.to_numpy())))
    P = pd.concat(pts)
    P = P[np.isfinite(P.gap) & np.isfinite(P.dF1)]
    rho, pv = spearmanr(P.gap, P.dF1)
    near = P[P.gap <= 0.30]
    rho2, pv2 = spearmanr(near.gap, near.dF1) if len(near) > 5 else (np.nan, np.nan)
    L += ["## Does a lower energy buy a better classifier?", "",
          f"- Spearman ρ(energy gap, ΔF1) over {len(P)} non-tabu runs: {rho:+.3f} (p = {pv:.2g})",
          f"- Restricted to gaps <= 30% (the range of every DMM variant): ρ = {rho2:+.3f} (p = {pv2:.2g}), n = {len(near)}",
          "- Figure: gap_vs_dF1.png", ""]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for meth, g in P.groupby("method"):
            ax.scatter(100 * g.gap, 100 * g.dF1, s=10, alpha=0.6, label=meth)
        ax.axhline(-100 * a.margin, ls="--", c="k", lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("energy gap to best solver (%)")
        ax.set_ylabel("ΔF1 vs tabu (points)")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "gap_vs_dF1.png"), dpi=150)
    except Exception as e:  # noqa: BLE001
        L.append(f"(figure skipped: {e})")
    # external re-selection
    for path in a.e12b:
        if not os.path.exists(path):
            continue
        B = pd.read_csv(path)
        k2 = ["arch", "seed", "outer_fold", "N", "draw"]
        B = B.rename(columns={"macro_f1": "int_macro_f1", "select_s": "time_s"})
        name = os.path.basename(os.path.dirname(path))
        L += [f"## External re-selection ({name}): solvers against tabu64 on the same draw", ""]
        for arch, g in B.groupby("arch"):
            t, piv = table(g, k2, "reselect_tabu64", a.margin,
                           ["reselect_tabu", "reselect_greedy", "reselect_dmm64"])
            L += [f"### {arch}", "", "| Re-selection | Pairs | Target-quality share | ΔF1 vs tabu64 (95% CI) | Median time |",
                  "|---|---|---|---|---|"]
            for r in t.itertuples():
                L.append(f"| {r.method} | {r.n} | {r.target_share:.0%} [{r.target_lo:.0%}, {r.target_hi:.0%}] | {r.dF1_mean:+.4f} "
                         f"[{r.dF1_lo:+.4f}, {r.dF1_hi:+.4f}] | {r.median_time_s:.2f} s |")
            L.append("")
    pd.concat(allrows).to_csv(os.path.join(a.out, "accuracy_to_solution.csv"), index=False)
    open(os.path.join(a.out, "accuracy_to_solution.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
