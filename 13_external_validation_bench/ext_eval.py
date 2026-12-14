#!/usr/bin/env python3
"""
E12: external validation on a screened external set (after ext_prepare.py and ext_screen.py).

Uses the 30 week-4 hold-out models (runs_holdout/<arch>/seed<s>/outer<f>) unchanged: no CNN is retrained.
Only images kept by the screen are used.

E12a  zero-shot transfer. Every Figshare pipeline is applied to the external images as it is:
        cnn      the full CNN with its own linear head (fp32, E1/E2)
        all8     all channels at 8 bits, integer MLP (E3)
        qubo     QUBO mask, K = 8, bit set {1,2,3}, tabu (E7), integer MLP
        mrmr3    mRMR, K = 8, 3 bits;  topk3  top-K relevance, K = 8, 3 bits
      Reported next to the same pipeline's Figshare test score.
E12b  site adaptation from a few calibration pseudo-patients. For N in --N groups per class (pseudo-patients
      from the screen), --draws random draws: the calibration groups go to adaptation, every other external
      image is the test set. Methods (integer MLP, 24-bit accumulators, K = 8):
        none          the Figshare qubo pipeline unchanged
        refit         same mask; quantisation ranges and MLP re-fitted on Figshare training + calibration
                      (calibration repeated so it carries about a quarter of the weight)
        reselect_*    as refit, but the mask is re-selected first: pool, relevance (blend of Figshare hold-out
                      and calibration, --lam) and redundancy (pooled) recomputed, QUBO solved by
                        tabu / greedy (pool 128), tabu64 and dmm64 (pool 64 = the instance the FPGA core solves;
                        dmm64 = the bit-exact integer model of the core, host top-K readout, as in E10)
        all8_refit    all channels at 8 bits, ranges and MLP re-fitted (reference)
      'reselect - refit' isolates what re-selection adds over re-fitting the classifier.

Usage (the repository root):  python 13_external_validation_bench/ext_eval.py --name bdneuro --jobs 12
Writes external/<name>/emb/*.npz (embeddings per model), e12a.csv, e12b.csv, e12_report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from common import metrics
from mp_select import Fold, cost_b, decode, mrmr_b, relevance_b, solve
from qubo import build_qubo, quant_ranges, redundancy, to_ising, to_max2sat
from run_selection import features
from selection_hw import BITS, NB, dmm_integer, dmm_params, int_logits

ACC = 24


# ----------------------------------------------------------------------------- embeddings
def embed_external(model_dir, images, device, out_path):
    """Same preprocessing as train_cnn.SliceDataset (eval): 224 bilinear, z-score with the model's mean/std."""
    if os.path.exists(out_path):
        return
    import torch
    import torch.nn.functional as F
    import train_cnn as T
    ck = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)
    net = T.Net(ck["arch"], False)
    net.load_state_dict(ck["state_dict"])
    net = net.to(device).eval()
    E, P = [], []
    with torch.no_grad():
        for s in range(0, len(images), 64):
            x = torch.from_numpy(np.asarray(images[s:s + 64], np.float32))[:, None]
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            x = ((x - ck["mean"]) / (ck["std"] + 1e-6)).expand(-1, 3, -1, -1).to(device)
            logits, e = net(x)
            P.append(torch.softmax(logits.float(), 1).cpu().numpy())
            E.append(e.float().cpu().numpy())
    np.savez_compressed(out_path, emb=np.concatenate(E).astype(np.float32), prob=np.concatenate(P).astype(np.float32))


# ----------------------------------------------------------------------------- classifier
def int_probs(tr_emb, tr_y, ch, b, lo, hi, te_emb):
    """Integer K -> 32 -> 3 MLP as in E10 (selection_hw): fit in float, run in integer arithmetic."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    Xtr = features(tr_emb, ch, b, lo, hi)
    sc = StandardScaler().fit(Xtr)
    mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(sc.transform(Xtr), tr_y)
    ns = SimpleNamespace(lo_t=lo, hi_t=hi, tr=dict(emb=tr_emb), te=dict(emb=te_emb))
    logits, _ = int_logits(mlp, sc, ch, b, ns, ACC)
    if logits is None:
        return None
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def m(y, p):
    if p is None:
        return dict(macro_f1=np.nan, balanced_accuracy=np.nan, ece=np.nan)
    r = metrics(y, p)
    return {k: r[k] for k in ("macro_f1", "balanced_accuracy", "accuracy", "ece", "sens_meningioma", "sens_glioma",
                              "sens_pituitary")}


def figshare_masks(fold, K, l3, tau, seed):
    Q, c, _ = fold.qubo(BITS, K, tau=tau, l3=l3)
    ch, b, _, _ = decode(solve(Q, c, NB, "tabu", K, seed=seed), NB, BITS, fold.pool)
    R = fold.R(BITS)
    out = {"qubo": (ch, list(b)), "mrmr3": (fold.pool[mrmr_b(R, fold.D(0.0), K, 2)], [3] * K),
           "topk3": (fold.pool[np.argsort(-R[:, 2], kind="stable")[:K]], [3] * K)}
    N = fold.F.shape[1]
    out["all8"] = (np.arange(N), [8] * N)
    return out


# ----------------------------------------------------------------------------- re-selection statistics
class Pooled:
    """Selection statistics for re-selection: Figshare hold-out + external calibration."""

    def __init__(self, fold, cal, ycal, lam, pool):
        self.arch = fold.arch
        F = np.vstack([fold.F, cal])
        lo, hi = quant_ranges(F)
        r8 = lambda X, y: relevance_b(X, y, lo, hi, (8,))[:, 0]  # noqa: E731
        R8 = (1 - lam) * r8(fold.F, fold.y) + lam * r8(cal, ycal)
        self.pool = np.sort(np.argsort(-R8, kind="stable")[:min(pool, F.shape[1])])
        P = self.pool
        self.Rb = (1 - lam) * relevance_b(fold.F[:, P], fold.y, lo[P], hi[P], BITS) + \
            lam * relevance_b(cal[:, P], ycal, lo[P], hi[P], BITS)
        self.Fp = F[:, P]
        self._D = {}

    def R(self, bits):
        return self.Rb

    def D(self, tau):
        if tau not in self._D:
            self._D[tau] = redundancy(self.Fp, tau)
        return self._D[tau]

    def qubo(self, bits, K, tau=0.3, l3=0.3, l4=2.0):
        C = cost_b(self.arch, len(self.pool), bits)
        Q, c = build_qubo(self.Rb, self.D(tau), C, K, l3=l3, l4=l4)
        return Q, c, C


# ----------------------------------------------------------------------------- jobs
def load_model(a, arch, s, f):
    d = os.path.join(a.runs, arch, f"seed{s}", f"outer{f}")
    fold = Fold(os.path.join(d, "sel_embeddings.npz"), arch, 128)
    z = np.load(os.path.join(a.ext, a.name, "emb", f"{arch}_s{s}_o{f}.npz"))
    return fold, z["emb"].astype(np.float64), z["prob"]


def job_e12a(args):
    a, arch, s, f, keep, y = args
    fold, E, P = load_model(a, arch, s, f)
    E, P = E[keep], P[keep]
    rows = [dict(arch=arch, seed=s, outer_fold=f, pipeline="cnn", set="external", **m(y, P))]
    zt = np.load(os.path.join(a.runs, arch, f"seed{s}", f"outer{f}", "sel_embeddings.npz"))
    rows.append(dict(arch=arch, seed=s, outer_fold=f, pipeline="cnn", set="figshare_test", **m(fold.te["y"], zt["test_prob"])))
    masks = figshare_masks(fold, a.K, a.l3, a.tau, f)
    for name, (ch, b) in masks.items():
        for setname, te, yy in (("external", E, y), ("figshare_test", fold.te["emb"], fold.te["y"])):
            p = int_probs(fold.tr["emb"], fold.tr["y"], ch, b, fold.lo_t, fold.hi_t, te)
            rows.append(dict(arch=arch, seed=s, outer_fold=f, pipeline=name, set=setname, mean_bits=float(np.mean(b)),
                             mask=" ".join(f"{c_}:{b_}" for c_, b_ in zip(ch, b)) if name != "all8" else "all", **m(yy, p)))
    return rows


def job_e12b(args):
    a, arch, s, f, keep, y, groups, glab, N, draw, do_dmm = args
    fold, E, _ = load_model(a, arch, s, f)
    E = E[keep]
    rng = np.random.default_rng(10007 * draw + 101 * N + 7)
    cal_g = np.concatenate([rng.choice(np.unique(groups[glab[groups] == c]), N, replace=False) for c in (0, 1, 2)])
    is_cal = np.isin(groups, cal_g)
    cal, ycal, te, yte = E[is_cal], y[is_cal], E[~is_cal], y[~is_cal]
    w = max(1, int(round(len(fold.tr["y"]) / (3.0 * len(ycal)))))
    tr_emb = np.vstack([fold.tr["emb"], np.repeat(cal, w, axis=0)])
    tr_y = np.concatenate([fold.tr["y"], np.repeat(ycal, w)])
    lo, hi = quant_ranges(np.vstack([fold.tr["emb"], cal]))
    base = dict(arch=arch, seed=s, outer_fold=f, N=N, draw=draw, n_cal=int(is_cal.sum()), n_test=int((~is_cal).sum()), cal_weight=w)
    rows = []
    ch0, b0 = figshare_masks(fold, a.K, a.l3, a.tau, f)["qubo"]
    p = int_probs(fold.tr["emb"], fold.tr["y"], ch0, b0, fold.lo_t, fold.hi_t, te)
    rows.append(dict(base, method="none", **m(yte, p), mask=" ".join(f"{c}:{b}" for c, b in zip(ch0, b0)), select_s=0.0))
    rows.append(dict(base, method="refit", **m(yte, int_probs(tr_emb, tr_y, ch0, b0, lo, hi, te)),
                     mask=" ".join(f"{c}:{b}" for c, b in zip(ch0, b0)), select_s=0.0))
    methods = [("tabu", 128), ("greedy", 128), ("tabu", 64)] + ([("dmm", 64)] if do_dmm else [])
    stats = {}
    for meth, pool in methods:
        if pool not in stats:
            stats[pool] = Pooled(fold, cal, ycal, a.lam, pool)
        st = stats[pool]
        Q, c, _ = st.qubo(BITS, a.K, tau=a.tau, l3=a.l3)
        t = time.perf_counter()
        if meth == "dmm":
            pp = dmm_params(a.dmm_params)
            Qd, _, _ = st.qubo(BITS, a.K, tau=a.tau, l3=a.l3, l4=2.0 * pp["clause_l4"])
            sat = to_max2sat(*to_ising(Qd, 0.0))
            from mp_select import repair_b
            x = repair_b(Q, c, dmm_integer(Q, c, sat, pp, a.K, a.dmm_steps, 4, 50, f), NB)
        else:
            x = solve(Q, c, NB, meth, a.K, R=st.Rb, seed=f)
        secs = time.perf_counter() - t
        ch, b, _, _ = decode(x, NB, BITS, st.pool)
        name = f"reselect_{meth}" + ("64" if pool == 64 and meth == "tabu" else "")
        name = "reselect_dmm64" if meth == "dmm" else name
        p = int_probs(tr_emb, tr_y, ch, list(b), lo, hi, te) if len(ch) else None
        rows.append(dict(base, method=name, **m(yte, p), mask=" ".join(f"{c_}:{b_}" for c_, b_ in zip(ch, b)), select_s=secs,
                         channels=len(ch), overlap_with_figshare=len(set(ch) & set(ch0))))
    if a.all8:
        Nc = E.shape[1]
        rows.append(dict(base, method="all8_refit", **m(yte, int_probs(tr_emb, tr_y, np.arange(Nc), [8] * Nc, lo, hi, te)),
                         mask="all", select_s=0.0))
    return rows


# ----------------------------------------------------------------------------- report
def ms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f}" if len(x) else "-"


def report(a, od, A, B):
    L = [f"# E12 external validation: '{a.name}'", "",
         "Test macro-F1, mean ± SD over models (E12a) or over models x draws (E12b). Integer MLP, 24-bit accumulators, K = 8.", ""]
    if A is not None and len(A):
        L += ["## E12a: zero-shot transfer", "", "| Arch | Pipeline | Figshare test F1 | External F1 | External balanced acc. | External ECE |",
              "|---|---|---|---|---|---|"]
        for (arch, pl), g in A.groupby(["arch", "pipeline"]):
            ex, fi = g[g.set == "external"], g[g.set == "figshare_test"]
            L.append(f"| {arch} | {pl} | {ms(fi.macro_f1)} | {ms(ex.macro_f1)} | {ms(ex.balanced_accuracy)} | {ms(ex.ece)} |")
        L.append("")
    if B is not None and len(B):
        from scipy.stats import wilcoxon
        order = ["none", "refit", "reselect_tabu", "reselect_greedy", "reselect_tabu64", "reselect_dmm64", "all8_refit"]
        L += ["## E12b: adaptation from N calibration pseudo-patients per class", ""]
        for arch, g in B.groupby("arch"):
            Ns = sorted(g.N.unique())
            L += [f"### {arch}", "", "| Method | " + " | ".join(f"N = {n}" for n in Ns) + " | Median selection time |",
                  "|---|" + "---|" * (len(Ns) + 1)]
            for meth in [o for o in order if o in set(g.method)]:
                h = g[g.method == meth]
                L.append(f"| {meth} | " + " | ".join(ms(h[h.N == n].macro_f1) for n in Ns) + f" | {h.select_s.median():.2f} s |")
            L += ["", "Paired difference against 'refit' (same model and draw): mean, 95% bootstrap CI, Wilcoxon p", "",
                  "| Method | N | Δ F1 | 95% CI | p | pairs |", "|---|---|---|---|---|---|"]
            key = ["seed", "outer_fold", "N", "draw"]
            ref = g[g.method == "refit"].set_index(key).macro_f1
            rng = np.random.default_rng(0)
            for meth in [o for o in order if o.startswith("reselect") or o in ("none", "all8_refit")]:
                h = g[g.method == meth].set_index(key).macro_f1
                for n in Ns:
                    d = (h - ref).dropna()
                    d = d[d.index.get_level_values("N") == n].to_numpy()
                    if len(d) < 3:
                        continue
                    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                    try:
                        pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    except ValueError:
                        pv = np.nan
                    L.append(f"| {meth} | {n} | {d.mean():+.4f} | [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] | "
                             f"{pv:.3g} | {len(d)} |")
            L.append("")
    open(os.path.join(od, "e12_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    import argparse as _ap
    ap = _ap.ArgumentParser(description=__doc__, formatter_class=_ap.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ext", default="external")
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--archs", nargs="+", default=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--N", type=int, nargs="+", default=[5, 10, 20], help="calibration pseudo-patients per class")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.5, help="weight of the calibration relevance in re-selection")
    ap.add_argument("--dmm-archs", nargs="+", default=["resnet18"])
    ap.add_argument("--dmm-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--dmm-draws", type=int, default=5)
    ap.add_argument("--dmm-steps", type=int, default=10000)
    ap.add_argument("--dmm-params", default="dmm_tuning/best_params.json")
    ap.add_argument("--no-all8", dest="all8", action="store_false")
    ap.add_argument("--stage", choices=["all", "a", "b", "report"], default="all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    od = os.path.join(a.ext, a.name)
    scr = pd.read_csv(os.path.join(od, "screen.csv"))
    keep = np.flatnonzero(~scr.removed.to_numpy())
    y = scr.label.to_numpy()[keep] - 1
    groups = scr.group.to_numpy()[keep]
    glab = pd.Series(y).groupby(groups).agg(lambda v: np.bincount(v, minlength=3).argmax()).to_dict()
    glab_arr = np.full(groups.max() + 1, -1)
    for g, l_ in glab.items():
        glab_arr[g] = l_
    models = []
    for arch in a.archs:
        for s in a.seeds:
            base = os.path.join(a.runs, arch, f"seed{s}")
            if os.path.isdir(base):
                models += [(arch, s, int(d[5:])) for d in sorted(os.listdir(base))
                           if d.startswith("outer") and os.path.exists(os.path.join(base, d, "sel_embeddings.npz"))]
    print(f"{len(models)} models; {len(keep)} external images kept, {len(np.unique(groups))} pseudo-patients", flush=True)
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    images = np.load(os.path.join(od, "images_256.npy"), mmap_mode="r")
    os.makedirs(os.path.join(od, "emb"), exist_ok=True)
    for arch, s, f in models:
        embed_external(os.path.join(a.runs, arch, f"seed{s}", f"outer{f}"), images, dev,
                       os.path.join(od, "emb", f"{arch}_s{s}_o{f}.npz"))
    print("embeddings ready", flush=True)
    pa, pb = os.path.join(od, "e12a.csv"), os.path.join(od, "e12b.csv")
    A = pd.read_csv(pa) if os.path.exists(pa) else None
    B = pd.read_csv(pb) if os.path.exists(pb) else None
    if a.stage in ("all", "a") and A is None:
        rows = []
        with ProcessPoolExecutor(a.jobs) as ex:
            for r in ex.map(job_e12a, [(a, arch, s, f, keep, y) for arch, s, f in models]):
                rows += r
                print(f"  E12a {r[0]['arch']} seed {r[0]['seed']} outer {r[0]['outer_fold']}: external F1 "
                      + ", ".join(f"{x['pipeline']} {x['macro_f1']:.3f}" for x in r if x["set"] == "external"), flush=True)
        A = pd.DataFrame(rows)
        A.to_csv(pa, index=False)
    if a.stage in ("all", "b"):
        avail = min(len(set(groups[glab_arr[groups] == c])) for c in (0, 1, 2))
        dropped = [N for N in a.N if 2 * N > avail]
        a.N = [N for N in a.N if 2 * N <= avail]
        if dropped:
            print(f"  N = {dropped} skipped: the smallest class has only {avail} pseudo-patients "
                  "(calibration may use at most half of them)", flush=True)
        done = set() if B is None else set(zip(B.arch, B.seed, B.outer_fold, B.N, B.draw))
        jobs = [(a, arch, s, f, keep, y, groups, glab_arr, N, d,
                 arch in a.dmm_archs and s in a.dmm_seeds and d < a.dmm_draws)
                for arch, s, f in models for N in a.N for d in range(a.draws) if (arch, s, f, N, d) not in done]
        jobs.sort(key=lambda j: -int(j[-1]))                  # DMM jobs (slow) first
        print(f"E12b: {len(jobs)} jobs on {a.jobs} processes", flush=True)
        rows = [] if B is None else B.to_dict("records")
        t0 = time.time()
        with ProcessPoolExecutor(a.jobs) as ex:
            for k, r in enumerate(ex.map(job_e12b, jobs)):
                rows += r
                if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                    pd.DataFrame(rows).to_csv(pb, index=False)
                    print(f"  E12b {k + 1}/{len(jobs)} jobs ({(time.time() - t0) / 60:.1f} min)", flush=True)
        B = pd.DataFrame(rows)
        B.to_csv(pb, index=False)
    report(a, od, A, B)


if __name__ == "__main__":
    main()
