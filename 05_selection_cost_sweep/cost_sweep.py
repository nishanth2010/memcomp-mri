#!/usr/bin/env python3
"""
Week 5: accuracy-cost frontier (plan, experiment E11) by sweeping the hardware-cost weight l3.

For every outer fold of the hold-out models (runs_holdout/, from week 4), and for each K and
each l3, the QUBO is solved by tabu search (the best solver so far) and by a greedy swap search
(top-K channels, then the best single swaps while they lower the energy). The masks are scored
on the outer test fold exactly as in run_selection.py. References per K: mRMR with all
channels at 8 bits and with all channels at 4 bits.

Larger l3 makes 4-bit channels cheaper to choose, so the sweep traces how much hardware cost
can be removed before accuracy drops.

Usage
  python 05_selection_cost_sweep/cost_sweep.py --arch resnet18 --seed 0
  (default K 2 4 8 16, l3 0 0.1 0.3 1 3; add --with-dmm to also run the week-4 tuned DMM, slow)
Writes cost_sweep/<arch>/seed<s>/outer<f>/results.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in ("02_split_baselines", "03_selection_qubo", "04_selection_holdout"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
from qubo import BITS, build_qubo, cost, energy, quant_ranges, redundancy, relevance, to_ising, to_max2sat  # noqa: E402
from run_selection import score_mask  # noqa: E402
from solvers import mask_from_channels, repair, select_mrmr, select_topk, solve_dmm, solve_tabu  # noqa: E402
from greedy import swap_descent  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--arch", required=True, choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None)
    ap.add_argument("--K", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--l3", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--l1", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--l4", type=float, default=2.0)
    ap.add_argument("--P", type=float, default=5.0)
    ap.add_argument("--alpha-mac", type=float, default=1.0)
    ap.add_argument("--alpha-mem", type=float, default=1.0)
    ap.add_argument("--with-dmm", action="store_true")
    ap.add_argument("--dmm-params", default="dmm_tuning/best_params.json")
    ap.add_argument("--clf", choices=["logreg", "mlp"], default="logreg")
    ap.add_argument("--out", default="cost_sweep")
    a = ap.parse_args()

    base = os.path.join(a.runs, a.arch, f"seed{a.seed}")
    folds = a.outer_folds if a.outer_folds is not None else sorted(
        int(d[5:]) for d in os.listdir(base) if d.startswith("outer"))
    dmm_p, clause_l4 = {}, 0.0
    if a.with_dmm and os.path.exists(a.dmm_params):
        dmm_p = json.load(open(a.dmm_params))
        clause_l4 = dmm_p.pop("clause_l4", 0.0)
    for f in folds:
        path = os.path.join(base, f"outer{f}", "sel_embeddings.npz")
        sd = os.path.join(a.out, a.arch, f"seed{a.seed}", f"outer{f}")
        if not os.path.exists(path):
            print(f"outer fold {f}: {path} missing, skipping")
            continue
        if os.path.exists(os.path.join(sd, "results.csv")):
            print(f"outer fold {f}: already done, skipping")
            continue
        os.makedirs(sd, exist_ok=True)
        z = np.load(path, allow_pickle=True)
        F, y = z["holdout_emb"].astype(np.float64), z["holdout_y"]
        tr = dict(emb=z["train_emb"], y=z["train_y"])
        te = dict(emb=z["test_emb"], y=z["test_y"], group_id=z["test_group_id"])
        N = F.shape[1]
        R_all = relevance(F, y, *quant_ranges(F))
        pool = np.sort(np.argsort(-R_all.max(1), kind="stable")[:min(a.pool, N)])
        R, D, Dfull = R_all[pool], redundancy(F[:, pool], a.tau), redundancy(F[:, pool], 0.0)
        C = cost(a.arch, len(pool), a.alpha_mac, a.alpha_mem)
        lo_t, hi_t = quant_ranges(tr["emb"].astype(np.float64))
        rows = []

        def add(K, l3, method, x, secs, Q=None, c=None):
            X = x.reshape(-1, 2)
            sel = np.nonzero(X.any(1))[0]
            bits = [BITS[int(X[i].argmax())] for i in sel]
            r = dict(K=K, l3=l3, method=method, channels=len(sel), n4=bits.count(4), n8=bits.count(8),
                     hw_cost=float(sum(C[i, int(X[i].argmax())] for i in sel)), time_s=secs,
                     energy=energy(Q, c, x) if Q is not None else np.nan)
            r.update(score_mask(tr, te, pool[sel], bits, lo_t, hi_t, a.clf))
            rows.append(r)
            return r

        print(f"\n=== {a.arch} seed {a.seed} outer fold {f} ===")
        for K in a.K:
            m8 = select_mrmr(R, Dfull, K)
            add(K, np.nan, "mrmr_8bit", m8, 0.0)
            add(K, np.nan, "mrmr_4bit", mask_from_channels(np.nonzero(m8.reshape(-1, 2).any(1))[0], len(pool), 0), 0.0)
            for l3 in a.l3:
                lam = dict(l1=a.l1, l2=a.l2, l3=l3, l4=a.l4, P=a.P)
                Q, c = build_qubo(R, D, C, K, **lam)
                t = time.perf_counter(); xt = repair(Q, c, solve_tabu(Q, c, seed=f)); tt = time.perf_counter() - t
                t = time.perf_counter(); xg = repair(Q, c, swap_descent(Q, c, select_topk(R, K))); tg = time.perf_counter() - t
                rt = add(K, l3, "tabu", xt, tt, Q, c)
                rg = add(K, l3, "greedy_swap", xg, tg, Q, c)
                line = (f"  K={K:2d} l3={l3:<4}: tabu F1 {rt['test_macro_f1']:.3f} cost {rt['hw_cost']:.1f} "
                        f"({rt['n4']}x4b/{rt['n8']}x8b) | greedy F1 {rg['test_macro_f1']:.3f}, energy gap "
                        f"{100 * (rg['energy'] - rt['energy']) / abs(rt['energy']):.2f}%")
                if a.with_dmm:
                    Qd, _ = build_qubo(R, D, C, K, **dict(lam, l4=a.l4 * clause_l4))
                    t = time.perf_counter()
                    xd = repair(Q, c, solve_dmm(Q, c, seed=f, K=K, sat=to_max2sat(*to_ising(Qd, 0.0)), params=dmm_p))
                    rd = add(K, l3, "dmm", xd, time.perf_counter() - t, Q, c)
                    line += f" | dmm F1 {rd['test_macro_f1']:.3f}"
                print(line, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(sd, "results.csv"), index=False)
    print(f"\nFinished. Next: python 05_selection_cost_sweep/summarize_sweep.py --sweep {a.out}")


if __name__ == "__main__":
    main()
