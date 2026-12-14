#!/usr/bin/env python3
"""
Week 11 (CPU): the on-chip classifier, a K -> 32 -> 3 MLP in integer arithmetic (plan, Phase C
step 11, module quant_mlp; experiments E3 and E11).

For every hold-out model and every embedding source
  fp32          the week-4 network (runs_holdout/)
  qat_w4a4      the week-8 QAT network (runs_qat/.../w4a4/)
  qatv2_<cfg>   the week-10 QAT networks (runs_qat_v2/.../<cfg>/), if present
the channels are selected on that network's own hold-out fold:
  all8   every channel at 8 bits (E3, the hardware baseline)
  qubo   mixed-precision QUBO, bit set {1,2,3}, l3 = --l3, tabu (K = 4, 8, 16)
  mrmr3  mRMR, all channels at 3 bits;  topk3  top-K relevance at 3 bits
An MLP (32 ReLU units) is trained on the training folds, then run in integer arithmetic:
inputs are the b-bit channel codes, weights int8 with one scale per output unit (input scaling
and standardisation folded into layer 1), hidden activations re-quantised to uint8, and
accumulators of each --acc-bits width (default 16, 24, 32) with saturation. Reported: float vs integer macro-F1, agreement,
share of saturated accumulators and the accumulator width actually needed.

Usage: python 08_fixed_point_dmm_mlp/mlp_fixed.py --jobs 3
Writes mlp_fixed/<arch>/seed<s>/outer<f>/<source>/results.csv + preds.npz, mlp_fixed/report.md
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from common import metrics
from mp_select import Fold, decode, mrmr_b, solve
from qubo import quantise_codes

BITS = (1, 2, 3)


def sources_for(arch, s, f, a):
    out = [("fp32", os.path.join(a.runs, arch, f"seed{s}", f"outer{f}", "sel_embeddings.npz"))]
    p = os.path.join(a.qat_runs, arch, f"seed{s}", f"outer{f}", "w4a4", "sel_embeddings.npz")
    if os.path.exists(p):
        out.append(("qat_w4a4", p))
    d = os.path.join(a.qat_v2_runs, arch, f"seed{s}", f"outer{f}")
    if os.path.isdir(d):
        for c in sorted(os.listdir(d)):
            p = os.path.join(d, c, "sel_embeddings.npz")
            if os.path.exists(p):
                out.append((f"qatv2_{c}", p))
    return [x for x in out if os.path.exists(x[1])]


def sym_q(w, bits=8, axis=0):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max(axis=axis, keepdims=True) / qmax
    s = np.where(s == 0, 1.0, s)
    return np.clip(np.round(w / s), -qmax - 1, qmax).astype(np.int64), s


def sat(acc, bits):
    lim = 2 ** (bits - 1)
    return np.clip(acc, -lim, lim - 1), (np.abs(acc) >= lim).mean()


def int_mlp(mlp, scaler, ch, bits, lo, hi, emb_tr, emb_te, acc_bits):
    """Integer inference of a trained sklearn MLP; returns (logits, saturated share, bits needed)."""
    lo_c, hi_c = lo[ch], hi[ch]
    step = (hi_c - lo_c) / (2.0 ** np.asarray(bits) - 1)
    mu, sd = scaler.mean_, scaler.scale_
    W1, b1 = mlp.coefs_[0], mlp.intercepts_[0]
    W2, b2 = mlp.coefs_[1], mlp.intercepts_[1]
    A = W1 * (step / sd)[:, None]                         # acts on integer codes
    b1f = b1 + ((lo_c - mu) / sd) @ W1
    A_q, sa = sym_q(A, 8, axis=0)
    W2_q, s2 = sym_q(W2, 8, axis=0)

    def codes(emb):
        return np.stack([quantise_codes(emb[:, c], l, h, b) for c, l, h, b in zip(ch, lo_c, hi_c, bits)], 1).astype(np.int64)

    h_tr = np.maximum(codes(emb_tr) @ A_q * sa + b1f, 0)
    sh = max(h_tr.max(), 1e-8) / 255.0                    # uint8 hidden scale from the training data
    ct = codes(emb_te)
    acc1 = ct @ A_q + np.round(b1f / sa).astype(np.int64)
    need = [np.abs(acc1).max()]
    acc1, o1 = sat(acc1, acc_bits)
    hq = np.clip(np.round(np.maximum(acc1, 0) * sa / sh), 0, 255).astype(np.int64)
    acc2 = hq @ W2_q + np.round(b2 / (sh * s2)).astype(np.int64)
    need.append(np.abs(acc2).max())
    acc2, o2 = sat(acc2, acc_bits)
    return acc2 * sh * s2, (o1 + o2) / 2, int(np.ceil(np.log2(max(need) + 1))) + 1


def run_job(args):
    arch, s, f, src, path, a = args
    od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}", src)
    if os.path.exists(os.path.join(od, "results.csv")):
        return f"{arch} seed {s} outer {f} {src}: done, skipped"
    os.makedirs(od, exist_ok=True)
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    t0 = time.time()
    fold = Fold(path, arch, a.pool)
    N = fold.F.shape[1]
    masks = [("all8", N, np.arange(N), [8] * N)]
    R = fold.R(BITS)
    for K in a.K:
        Q, c, _ = fold.qubo(BITS, K, l3=a.l3)
        ch, b, _, _ = decode(solve(Q, c, len(BITS), "tabu", K, seed=f), len(BITS), BITS, fold.pool)
        masks.append(("qubo", K, ch, b))
        masks.append(("mrmr3", K, fold.pool[mrmr_b(R, fold.D(0.0), K, 2)], [3] * K))
        masks.append(("topk3", K, fold.pool[np.argsort(-R[:, 2], kind="stable")[:K]], [3] * K))
    rows, preds = [], {}
    from run_selection import features
    for method, K, ch, b in masks:
        if len(ch) == 0:
            continue
        Xtr = features(fold.tr["emb"], ch, b, fold.lo_t, fold.hi_t)
        Xte = features(fold.te["emb"], ch, b, fold.lo_t, fold.hi_t)
        sc = StandardScaler().fit(Xtr)
        mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(sc.transform(Xtr), fold.tr["y"])
        pf = mlp.predict_proba(sc.transform(Xte))
        mf = metrics(fold.te["y"], pf)
        key = f"r{len(rows)}"
        preds[key + "_float"] = pf.astype(np.float32)
        for acc_bits in a.acc_bits:
            logits, ovf, need = int_mlp(mlp, sc, ch, b, fold.lo_t, fold.hi_t, fold.tr["emb"], fold.te["emb"], acc_bits)
            pi = np.exp(logits - logits.max(1, keepdims=True))
            pi /= pi.sum(1, keepdims=True)
            mi = metrics(fold.te["y"], pi)
            k2 = f"{key}_int{acc_bits}"
            preds[k2] = pi.astype(np.float32)
            rows.append(dict(arch=arch, seed=s, outer_fold=f, source=src, method=method, K=K, channels=len(ch),
                             mean_bits=float(np.mean(b)), acc_bits=acc_bits, float_macro_f1=mf["macro_f1"],
                             int_macro_f1=mi["macro_f1"], int_accuracy=mi["accuracy"], int_mcc=mi["mcc"],
                             agreement=float((pf.argmax(1) == pi.argmax(1)).mean()), saturated=ovf,
                             acc_bits_needed=need, float_key=key + "_float", int_key=k2,
                             mask=" ".join(f"{c_}:{b_}" for c_, b_ in zip(ch, b))))
    pd.DataFrame(rows).to_csv(os.path.join(od, "results.csv"), index=False)
    np.savez_compressed(os.path.join(od, "preds.npz"), y=fold.te["y"], group_id=fold.te["group_id"],
                        index=fold.te["index"], **preds)
    return f"{arch} seed {s} outer {f} {src}: {len(rows)} rows ({time.time() - t0:.0f}s)"


def report(out):
    parts = [pd.read_csv(os.path.join(r, "results.csv")) for r, _, fs in os.walk(out) if "results.csv" in fs]
    if not parts:
        return
    df = pd.concat(parts)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    accs = sorted(df.acc_bits.unique())
    lo_acc = accs[0]
    L = ["# Week 11: integer K -> 32 -> 3 MLP", "",
         "Mean over models. Integer macro-F1 per accumulator width; agreement and saturated share are for the "
         f"narrowest ({lo_acc}-bit) accumulator; 'needed' = widest accumulator value seen (bits, signed).", ""]
    for (arch, src), g in df.groupby(["arch", "source"]):
        L += [f"## {arch}, embeddings: {src}", "", "| Method | K | Mean bits | " +
              " | ".join(f"Int F1 ({b}-bit acc)" for b in accs) + " | Float F1 | Agreement | Saturated | Bits needed |",
              "|---|---|---|" + "---|" * (len(accs) + 4)]
        for (m, K), h in g.groupby(["method", "K"]):
            lo = h[h.acc_bits == lo_acc]
            L.append(f"| {m} | {K} | {h.mean_bits.mean():.1f} | " +
                     " | ".join(f"{h[h.acc_bits == b].int_macro_f1.mean():.3f}" for b in accs) +
                     f" | {h.float_macro_f1.mean():.3f} | {lo.agreement.mean():.3f} | {100 * lo.saturated.mean():.1f}% | "
                     f"{int(h.acc_bits_needed.max())} |")
        L.append("")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--qat-runs", default="runs_qat")
    ap.add_argument("--qat-v2-runs", default="runs_qat_v2")
    ap.add_argument("--archs", nargs="+", default=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--acc-bits", type=int, nargs="+", default=[16, 24, 32])
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--out", default="mlp_fixed")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    jobs = []
    for arch in a.archs:
        for s in a.seeds:
            base = os.path.join(a.runs, arch, f"seed{s}")
            if not os.path.isdir(base):
                continue
            for d in sorted(os.listdir(base)):
                if d.startswith("outer"):
                    f = int(d[5:])
                    jobs += [(arch, s, f, src, p, a) for src, p in sources_for(arch, s, f, a)]
    print(f"{len(jobs)} (model, embedding source) jobs on {a.jobs} processes", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(run_job, jobs):
            print("  " + msg, flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
