#!/usr/bin/env python3
"""
Week 4, step 2: hardware-aware channel selection by QUBO, solved by the DMM and baselines,
then scored on the outer test fold. Same as week 3's run_selection.py, plus:

  --source holdout (default)  R and D come from the selection hold-out fold embedded by the
                              SAME network that is scored and later pruned (train_holdout.py).
                              Fixes the channel-alignment problem found in week 3.
  --source oof                week-3 behaviour (OOF embeddings from 4 inner models).
  Default K now includes small values (2, 4) where the choice of channels should matter.

For each outer fold (nothing here looks at the test fold until the final scoring):
  1. From the selection embeddings (hold-out fold, or OOF with --source oof):
       R[i,b]  relevance: mutual information between the b-bit quantised channel and the class
               (Miller-Madow corrected), normalised to [0, 1]
       D[i,j]  redundancy: |corr|, set to 0 below --tau
       C[i,b]  hardware cost per channel and bit-width (placeholder alphas until the Vivado fit)
  2. Keep the --pool channels with the highest relevance (default 128, i.e. 256 variables, the
     size the plan's RTL estimate assumes).
  3. For each K: build the QUBO and solve it with
       topk, random, mrmr   selection baselines (8-bit, no QUBO)
       sa, tabu             classical QUBO solvers (the reference energies)
       dmm                  memcomputing golden model: clauses from the QUBO WITHOUT the
                            cardinality term, read out as the top-K channels by voltage
       dmm_plain            (with --dmm-plain) the plan's literal formulation: clauses from the
                            full QUBO, read out as v > 0
     Every mask is repaired (one bit-width per channel) and scored on the full QUBO.
  4. Score each mask: fit a logistic regression on the outer model's TRAINING embeddings of the
     selected channels, quantised to the selected bit-widths, and test on the outer test fold.
     References: all channels FP32 and all channels 8-bit.

Usage
  python 04_selection_holdout/run_selection.py --runs runs_holdout --arch resnet18 --seed 0
Writes selection/<arch>/seed<s>/outer<f>/results.csv, masks.npz, qubo_terms.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "02_split_baselines"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "03_selection_qubo"))
sys.path.insert(0, HERE)
from common import metrics  # noqa: E402
from qubo import (BITS, build_qubo, cost, dequantise, energy, quant_ranges, quantise_codes,  # noqa: E402
                  redundancy, relevance, to_ising, to_max2sat)
from solvers import (repair, select_mrmr, select_random, select_topk, solve_dmm, solve_sa,  # noqa: E402
                     solve_tabu)


def features(emb, ch, bits, lo, hi):
    """Selected channels, each quantised to its bit-width (None = keep FP32)."""
    if bits is None:
        return emb[:, ch].astype(np.float64)
    cols = [dequantise(quantise_codes(emb[:, [i]], lo[i], hi[i], b), lo[i], hi[i], b) for i, b in zip(ch, bits)]
    return np.hstack(cols)


def score_mask(tr, te, ch, bits, lo, hi, clf):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = features(tr["emb"], ch, bits, lo, hi), features(te["emb"], ch, bits, lo, hi)
    if clf == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000, random_state=0)
    else:
        model = LogisticRegression(max_iter=5000, C=1.0)
    model = make_pipeline(StandardScaler(), model).fit(Xtr, tr["y"])
    p = model.predict_proba(Xte)
    m = metrics(te["y"], p)
    df = pd.DataFrame(dict(g=te["group_id"], y=te["y"], p0=p[:, 0], p1=p[:, 1], p2=p[:, 2]))
    pg = df.groupby("g").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    mp = metrics(pg["y"].to_numpy(), pg[["p0", "p1", "p2"]].to_numpy())
    return dict(test_accuracy=m["accuracy"], test_macro_f1=m["macro_f1"], test_mcc=m["mcc"],
                test_balanced_accuracy=m["balanced_accuracy"], test_auc=m["auc_ovr_macro"],
                patient_macro_f1=mp["macro_f1"], patient_accuracy=mp["accuracy"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--source", choices=["holdout", "oof"], default="holdout")
    ap.add_argument("--arch", required=True, choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None)
    ap.add_argument("--K", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--pool", type=int, default=128, help="Channels kept after relevance pre-filter")
    ap.add_argument("--tau", type=float, default=0.3, help="Redundancy threshold (D below it set to 0)")
    ap.add_argument("--l1", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--l3", type=float, default=0.1)
    ap.add_argument("--l4", type=float, default=2.0)
    ap.add_argument("--P", type=float, default=5.0)
    ap.add_argument("--alpha-mac", type=float, default=1.0)
    ap.add_argument("--alpha-mem", type=float, default=1.0)
    ap.add_argument("--dmm-steps", type=int, default=10000)
    ap.add_argument("--dmm-restarts", type=int, default=4)
    ap.add_argument("--dmm-params", default=None, help="JSON from dmm_tune.py (best_params.json)")
    ap.add_argument("--dmm-plain", action="store_true", help="Also run the plan's literal DMM formulation")
    ap.add_argument("--clf", choices=["logreg", "mlp"], default="logreg")
    ap.add_argument("--out", default="selection_holdout")
    a = ap.parse_args()

    base = os.path.join(a.runs, a.arch, f"seed{a.seed}")
    folds = a.outer_folds if a.outer_folds is not None else sorted(
        int(d[5:]) for d in os.listdir(base) if d.startswith("outer"))
    lam = dict(l1=a.l1, l2=a.l2, l3=a.l3, l4=a.l4, P=a.P)
    dmm_p = json.load(open(a.dmm_params)) if a.dmm_params else {}
    clause_l4 = dmm_p.pop("clause_l4", 0.0)
    dmm_p.update(steps=a.dmm_steps, restarts=a.dmm_restarts)
    for f in folds:
        od = os.path.join(base, f"outer{f}")
        if a.source == "holdout":
            path = os.path.join(od, "sel_embeddings.npz")
            if not os.path.exists(path):
                print(f"outer fold {f}: {path} missing; run train_holdout.py first. Skipping.")
                continue
            z = np.load(path, allow_pickle=True)
            sel = dict(emb=z["holdout_emb"], y=z["holdout_y"])
            tr = dict(emb=z["train_emb"], y=z["train_y"])
            te = dict(emb=z["test_emb"], y=z["test_y"], group_id=z["test_group_id"])
        else:
            need = ["oof_embeddings.npz", "test_embeddings.npz", "train_embeddings.npz"]
            if not all(os.path.exists(os.path.join(od, n)) for n in need):
                print(f"outer fold {f}: missing one of {need}. Skipping.")
                continue
            oof = np.load(os.path.join(od, "oof_embeddings.npz"), allow_pickle=True)
            sel = dict(emb=oof["emb"], y=oof["y"])
            tr = np.load(os.path.join(od, "train_embeddings.npz"), allow_pickle=True)
            te = np.load(os.path.join(od, "test_embeddings.npz"), allow_pickle=True)
        sd = os.path.join(a.out, a.arch, f"seed{a.seed}", f"outer{f}")
        os.makedirs(sd, exist_ok=True)
        print(f"\n=== {a.arch} seed {a.seed} outer fold {f} (selection statistics from: {a.source}) ===")

        # 1. QUBO terms from the selection embeddings only
        F = sel["emb"].astype(np.float64)
        y = sel["y"]
        N = F.shape[1]
        lo_o, hi_o = quant_ranges(F)
        R_all = relevance(F, y, lo_o, hi_o)
        pool = np.sort(np.argsort(-R_all.max(1), kind="stable")[:min(a.pool, N)])
        R = R_all[pool]
        D = redundancy(F[:, pool], a.tau)
        Dfull = redundancy(F[:, pool], 0.0)
        C = cost(a.arch, len(pool), a.alpha_mac, a.alpha_mem)
        np.savez_compressed(os.path.join(sd, "qubo_terms.npz"), pool=pool, R_all=R_all, R=R, D=D, C=C)
        print(f"  {N} channels, pool {len(pool)}; R(8-bit) > R(4-bit) for {np.mean(R[:, 1] > R[:, 0]):.0%} of pool; "
              f"D nonzero pairs {np.count_nonzero(np.triu(D, 1))} of {len(pool) * (len(pool) - 1) // 2}")

        # scoring ranges from the outer model's training embeddings
        lo_t, hi_t = quant_ranges(tr["emb"].astype(np.float64))
        trd = dict(emb=tr["emb"], y=tr["y"])
        ted = dict(emb=te["emb"], y=te["y"], group_id=te["group_id"])
        rows, masks = [], {}
        for name, bits in [("all_fp32", None), ("all_8bit", [8] * N)]:
            r = dict(K=N, method=name, channels=N, n4=0, n8=N if bits else 0, energy=np.nan, time_s=0.0,
                     hw_cost=float(cost(a.arch, N, a.alpha_mac, a.alpha_mem)[:, 1].sum()))
            r.update(score_mask(trd, ted, np.arange(N), bits, lo_t, hi_t, a.clf))
            rows.append(r)
            print(f"  reference {name:9s}: test macro-F1 {r['test_macro_f1']:.4f}")

        for K in a.K:
            if K >= len(pool):
                continue
            Q, c = build_qubo(R, D, C, K, **lam)
            Qd, _ = build_qubo(R, D, C, K, **dict(lam, l4=lam["l4"] * clause_l4))
            sat_d = to_max2sat(*to_ising(Qd, 0.0))
            cands = {}
            t = time.perf_counter(); cands["topk"] = (select_topk(R, K), time.perf_counter() - t)
            t = time.perf_counter(); cands["random"] = (select_random(len(pool), K, 1000 * a.seed + f), time.perf_counter() - t)
            t = time.perf_counter(); cands["mrmr"] = (select_mrmr(R, Dfull, K), time.perf_counter() - t)
            t = time.perf_counter(); cands["sa"] = (solve_sa(Q, c, seed=f), time.perf_counter() - t)
            t = time.perf_counter(); cands["tabu"] = (solve_tabu(Q, c, seed=f), time.perf_counter() - t)
            t = time.perf_counter()
            cands["dmm"] = (solve_dmm(Q, c, seed=f, K=K, sat=sat_d, params=dmm_p), time.perf_counter() - t)
            if a.dmm_plain:
                t = time.perf_counter()
                cands["dmm_plain"] = (solve_dmm(Q, c, seed=f, params=dict(steps=a.dmm_steps, restarts=a.dmm_restarts)),
                                      time.perf_counter() - t)
            energies = {}
            for name, (x, secs) in cands.items():
                x = repair(Q, c, x)
                e = energy(Q, c, x)
                energies[name] = e
                X = x.reshape(-1, 2)
                sel = np.nonzero(X.any(1))[0]
                bits = [BITS[int(X[i].argmax())] for i in sel]
                ch = pool[sel]
                masks[f"K{K}_{name}"] = ch * 10 + np.array(bits) // 4    # channel*10 + (1 = 4-bit, 2 = 8-bit)
                r = dict(K=K, method=name, channels=len(sel), n4=bits.count(4), n8=bits.count(8),
                         energy=e, time_s=secs, hw_cost=float(sum(C[i, int(X[i].argmax())] for i in sel)))
                r.update(score_mask(trd, ted, ch, bits, lo_t, hi_t, a.clf) if len(sel) else
                         dict(test_macro_f1=np.nan, patient_macro_f1=np.nan))
                rows.append(r)
            best = min(energies[m] for m in ("sa", "tabu", "dmm"))
            for r in rows:
                if r["K"] == K and r["method"] in energies:
                    r["energy_gap_vs_best"] = (r["energy"] - best) / abs(best) if best else np.nan
            line = "  ".join(f"{m} {r['test_macro_f1']:.3f} ({r['channels']} ch, {r['time_s']:.0f}s)"
                             for m in cands for r in rows if r["K"] == K and r["method"] == m)
            print(f"  K={K:3d}  macro-F1: {line}\n         DMM energy gap {100 * (energies['dmm'] - best) / abs(best):.2f}%")

        pd.DataFrame(rows).to_csv(os.path.join(sd, "results.csv"), index=False)
        np.savez_compressed(os.path.join(sd, "masks.npz"), **masks)
        json.dump(dict(vars(a), outer_fold=f), open(os.path.join(sd, "config.json"), "w"), indent=2)
    print(f"\nFinished. Next: python 03_selection_qubo/summarize_selection.py --sel {a.out} --out {a.out}_results")


if __name__ == "__main__":
    main()
