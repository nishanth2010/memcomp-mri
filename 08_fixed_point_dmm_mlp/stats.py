#!/usr/bin/env python3
"""
Week 12 (CPU): the plan's statistics on the deployable pipeline (week-11 integer MLP).

For each architecture, embedding source and seed, the 5 outer test folds are pooled (every
image is tested exactly once per seed). For each K, the QUBO pipeline is compared with:
  all8   E3, every channel at 8 bits: NON-INFERIORITY, margin --margin macro-F1 points
         (one-sided 95%: the lower 5% bound of the patient-bootstrap difference must be > -margin)
  mrmr3, topk3  superiority: McNemar (exact, slice level), DeLong per class (one-vs-rest AUC),
         patient-bootstrap 95% CI of the macro-F1 difference
Also each pipeline's slice and patient macro-F1 with patient-bootstrap 95% CIs.
Seed 0 is the primary analysis; seeds 1 and 2 are shown as replications.

Usage: python 08_fixed_point_dmm_mlp/stats.py
Writes stats/comparisons.csv, stats/pipelines.csv, stats/report.md
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats as ss


def macro_f1(y, pred):
    f = []
    for k in range(3):
        tp = np.sum((pred == k) & (y == k))
        fp = np.sum((pred == k) & (y != k))
        fn = np.sum((pred != k) & (y == k))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


def patient_probs(g, y, p):
    df = pd.DataFrame(dict(g=g, y=y, p0=p[:, 0], p1=p[:, 1], p2=p[:, 2]))
    a = df.groupby("g").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    return a.y.to_numpy(), a[["p0", "p1", "p2"]].to_numpy()


def boot_idx(groups, reps, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {u: np.flatnonzero(groups == u) for u in uniq}
    for _ in range(reps):
        pick = rng.choice(uniq, len(uniq), replace=True)
        yield np.concatenate([rows[u] for u in pick])


def delong(y, s1, s2):
    """Paired DeLong test for two AUCs on the same cases (y in {0,1}). Returns (auc1, auc2, p)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan
    V10, V01, A = [], [], []
    for s in (s1, s2):
        X, Y = s[pos], s[neg]
        rk = lambda v: ss.rankdata(v)  # noqa: E731
        allr = rk(np.concatenate([X, Y]))
        v10 = (allr[:m] - rk(X)) / n
        v01 = 1 - (allr[m:] - rk(Y)) / m
        A.append(v10.mean())
        V10.append(v10)
        V01.append(v01)
    S10, S01 = np.cov(np.array(V10)), np.cov(np.array(V01))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    if var <= 0:
        return A[0], A[1], 1.0
    z = (A[0] - A[1]) / np.sqrt(var)
    return A[0], A[1], float(2 * ss.norm.sf(abs(z)))


def mcnemar(y, pa, pb):
    a_ok, b_ok = pa == y, pb == y
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = ss.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def load(mlp_dir, acc):
    """{(arch, source, seed): dict(y, g, idx, preds={(method, K): probs})} pooled over outer folds."""
    out = {}
    for rp in glob.glob(os.path.join(mlp_dir, "*", "seed*", "outer*", "*", "results.csv")):
        d = os.path.dirname(rp)
        r = pd.read_csv(rp)
        r = r[r.acc_bits == acc]
        z = np.load(os.path.join(d, "preds.npz"))
        arch, seed, src = r.arch.iloc[0], int(r.seed.iloc[0]), r.source.iloc[0]
        e = out.setdefault((arch, src, seed), dict(y=[], g=[], idx=[], preds={}, folds=0))
        e["y"].append(z["y"])
        e["g"].append(z["group_id"])
        e["idx"].append(z["index"])
        e["folds"] += 1
        for _, row in r.iterrows():
            e["preds"].setdefault((row.method, int(row.K)), []).append(z[row.int_key])
    for e in out.values():
        e["y"], e["g"], e["idx"] = (np.concatenate(e[k]) for k in ("y", "g", "idx"))
        n = len(e["y"])
        e["preds"] = {k: np.concatenate(v) for k, v in e["preds"].items() if sum(len(x) for x in v) == n}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mlp", default="mlp_fixed")
    ap.add_argument("--acc-bits", type=int, default=24)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", default="stats")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load(a.mlp, a.acc_bits)
    if not data:
        raise SystemExit(f"No results under {a.mlp}/; run mlp_fixed.py first.")
    pipes, comps = [], []
    for (arch, src, seed), e in sorted(data.items()):
        y, g, P = e["y"], e["g"], e["preds"]
        boots = list(boot_idx(g, a.reps, seed))
        for key, p in P.items():
            pred = p.argmax(1)
            yp, pp = patient_probs(g, y, p)
            bs = [macro_f1(y[i], pred[i]) for i in boots]
            pipes.append(dict(arch=arch, source=src, seed=seed, folds=e["folds"], method=key[0], K=key[1], n=len(y),
                              macro_f1=macro_f1(y, pred), ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975),
                              patient_macro_f1=macro_f1(yp, pp.argmax(1))))
        all8 = next((k for k in P if k[0] == "all8"), None)
        for (m, K), pq in P.items():
            if m != "qubo":
                continue
            for ref in [all8] + [(r, K) for r in ("mrmr3", "topk3")]:
                if ref is None or ref not in P:
                    continue
                pr = P[ref]
                aq, ar = pq.argmax(1), pr.argmax(1)
                diff = macro_f1(y, aq) - macro_f1(y, ar)
                bd = np.array([macro_f1(y[i], aq[i]) - macro_f1(y[i], ar[i]) for i in boots])
                n01, n10, p_mc = mcnemar(y, aq, ar)
                dl = [delong((y == k).astype(int), pq[:, k], pr[:, k]) for k in range(3)]
                comps.append(dict(arch=arch, source=src, seed=seed, K=K, reference=f"{ref[0]}" + ("" if ref[0] == "all8" else f"@K{K}"),
                                  f1_qubo=macro_f1(y, aq), f1_ref=macro_f1(y, ar), diff=diff,
                                  ci_lo=np.quantile(bd, 0.025), ci_hi=np.quantile(bd, 0.975), lo5=np.quantile(bd, 0.05),
                                  non_inferior=bool(np.quantile(bd, 0.05) > -a.margin) if ref[0] == "all8" else np.nan,
                                  mcnemar_qubo_only_right=n01, mcnemar_ref_only_right=n10, mcnemar_p=p_mc,
                                  **{f"delong_p_class{k}": dl[k][2] for k in range(3)},
                                  **{f"auc_diff_class{k}": dl[k][0] - dl[k][1] for k in range(3)}))
        print(f"  {arch} {src} seed {seed}: {len(P)} pipelines, {e['folds']} folds, {len(y)} slices", flush=True)
    pipes, comps = pd.DataFrame(pipes), pd.DataFrame(comps)
    pipes.to_csv(os.path.join(a.out, "pipelines.csv"), index=False)
    comps.to_csv(os.path.join(a.out, "comparisons.csv"), index=False)

    L = ["# Week 12: statistics (integer MLP pipeline, %d-bit accumulators)" % a.acc_bits, "",
         "Pooled over the 5 outer test folds of each seed. CIs: patient-level bootstrap (%d resamples), "
         "resampling group_id with all its slices. Non-inferiority vs E3 (all channels, 8 bit): lower one-sided 95%% "
         "bound of the macro-F1 difference > -%.2f." % (a.reps, a.margin), ""]
    for (arch, src), h in comps.groupby(["arch", "source"]):
        prim = h[h.seed == 0]
        if prim.empty:
            continue
        L += [f"## {arch}, embeddings: {src} (seed 0; replications = same sign in seeds 1, 2)", "",
              "| K | QUBO vs | QUBO F1 | Ref F1 | Diff [95% CI] | Non-inferior | McNemar p | DeLong p (min over classes) | Replications |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in prim.sort_values(["K", "reference"]).iterrows():
            rep = h[(h.seed != 0) & (h.K == r.K) & (h.reference == r.reference)]
            same = int((np.sign(rep["diff"]) == np.sign(r["diff"])).sum())
            ni = "-" if r.reference != "all8" else ("yes" if r.non_inferior else "no")
            dmin = min(r.delong_p_class0, r.delong_p_class1, r.delong_p_class2)
            L.append(f"| {r.K} | {r.reference} | {r.f1_qubo:.3f} | {r.f1_ref:.3f} | {r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | "
                     f"{ni} | {r.mcnemar_p:.3f} | {dmin:.3f} | {same}/{len(rep)} |")
        L.append("")
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
