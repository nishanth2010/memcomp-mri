#!/usr/bin/env python3
"""
Week 9 (GPU): prune the last CNN stage to K channels and fine-tune (plan experiment E6).

Each GAP-embedding channel is one output channel of the last conv layer (ResNet-18:
layer4[1].conv2 + its BN, MobileNetV3-Small: features[12] 1x1 conv), so keeping K embedding
channels = physically removing the other output filters of that layer. For every week-4
hold-out model, K and mask method:

  qubo    tabu solution of the week-3/4 QUBO (R, D from the hold-out fold, default lambdas)
  mrmr    greedy mRMR on the same hold-out statistics (the classical reference)
  l1norm  the K filters of the last conv with the largest L1 weight norm (standard pruning baseline)
  random  K random channels

  before  the original network, unused channels dropped, head = the original head's columns
  after   fine-tuned for --epochs (whole network + the K-input head), BN refreshed
Also "full": the unpruned network fine-tuned with the same recipe (control for the extra epochs).

Writes runs_pruned/<arch>/seed<s>/outer<f>/results.csv (one row per method and K) and
runs_pruned/report.md. Rerunning skips finished models.

Usage: python 07_models_qat_pruning/prune_ft.py --K 4 8 16
"""
import copy
import json
import os
import time

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import ft_common as FC
from qubo import build_qubo, cost, quant_ranges, redundancy, relevance
from solvers import repair, select_mrmr, solve_tabu

import torch
import torch.nn as nn


class Pruned(nn.Module):
    """Original network with only channels `keep` of the embedding and a K-input head."""

    def __init__(self, net, keep):
        super().__init__()
        self.body = net.body
        self.drop = net.drop
        self.register_buffer("keep", torch.as_tensor(np.asarray(keep), dtype=torch.long))
        self.head = nn.Linear(len(keep), net.head.out_features)
        with torch.no_grad():
            self.head.weight.copy_(net.head.weight[:, self.keep.cpu()])
            self.head.bias.copy_(net.head.bias)

    def forward(self, x):
        e = nn.functional.adaptive_avg_pool2d(self.body(x), 1).flatten(1)[:, self.keep]
        return self.head(self.drop(e)), e


def last_conv(net, arch):
    return net.body[-1][-1].conv2 if arch == "resnet18" else net.body[-1][0]


def masks_for(arch, f, s, z, net, Ks, pool_n, tau):
    F_ = z["holdout_emb"].astype(np.float64)
    y = z["holdout_y"]
    R_all = relevance(F_, y, *quant_ranges(F_))
    pool = np.sort(np.argsort(-R_all.max(1), kind="stable")[:min(pool_n, F_.shape[1])])
    R, D, Dfull = R_all[pool], redundancy(F_[:, pool], tau), redundancy(F_[:, pool], 0.0)
    C = cost(arch, len(pool))
    l1 = last_conv(net, arch).weight.detach().abs().flatten(1).sum(1).cpu().numpy()
    rng = np.random.default_rng(1000 * s + f)
    out = {}
    for K in Ks:
        Q, c = build_qubo(R, D, C, K)
        x = repair(Q, c, solve_tabu(Q, c, seed=f))
        out[(K, "qubo")] = pool[np.nonzero(x.reshape(-1, 2).any(1))[0]]
        out[(K, "mrmr")] = pool[np.nonzero(select_mrmr(R, Dfull, K).reshape(-1, 2).any(1))[0]]
        out[(K, "l1norm")] = np.sort(np.argsort(-l1, kind="stable")[:K])
        out[(K, "random")] = np.sort(rng.choice(F_.shape[1], K, replace=False))
    return out


def report(out):
    parts = [pd.read_csv(os.path.join(r, "results.csv")) for r, _, fs in os.walk(out) if "results.csv" in fs]
    if not parts:
        return
    df = pd.concat(parts)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    L = ["# Week 9: last-stage pruning + fine-tuning (E6)", "",
         "Mean test macro-F1 over seeds and outer folds. before = pruned, no training; after = fine-tuned.",
         "Pruned share of the last conv layer's MACs = 1 - K/N (that layer is 4.8% / 6.4% of all MACs).", ""]
    for arch, g in df.groupby("arch"):
        full = g[g.method == "full"]
        L += [f"## {arch}", "",
              f"Unpruned, same fine-tuning: macro-F1 {full.after_test_macro_f1.mean():.3f}, "
              f"patient macro-F1 {full.after_test_patient_macro_f1.mean():.3f} (n = {len(full)}).", "",
              "| K | Method | n | F1 before | F1 after | Patient F1 after | MCC after |", "|---|---|---|---|---|---|---|"]
        for (K, m), h in g[g.method != "full"].groupby(["K", "method"]):
            L.append(f"| {K} | {m} | {len(h)} | {h.before_test_macro_f1.mean():.3f} | {h.after_test_macro_f1.mean():.3f} | "
                     f"{h.after_test_patient_macro_f1.mean():.3f} | {h.after_test_mcc.mean():.3f} |")
        L.append("")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = FC.base_args(__doc__)
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--methods", nargs="+", default=["qubo", "mrmr", "l1norm", "random"])
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--out", default="runs_pruned")
    a = ap.parse_args()
    images, y, sha = FC.setup(a)
    for arch, s, f, d in FC.model_dirs(a):
        a.arch = arch
        od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}")
        if os.path.exists(os.path.join(od, "results.csv")):
            print(f"  {arch} seed {s} outer {f}: done, skipping")
            continue
        os.makedirs(od, exist_ok=True)
        net0, mean, std, rows, gids = FC.load_model(d, a.device)
        z = np.load(os.path.join(d, "sel_embeddings.npz"), allow_pickle=True)
        masks = masks_for(arch, f, s, z, net0, a.K, a.pool, a.tau)
        yte, gte = y[rows["test"]], gids["test"]
        res = []
        jobs = [(net0.dim, "full", None)] + [(K, m, masks[(K, m)]) for K in a.K for m in a.methods]
        for K, m, keep in jobs:
            t0 = time.time()
            net = copy.deepcopy(net0) if keep is None else Pruned(copy.deepcopy(net0), keep).to(a.device)
            r = dict(arch=arch, seed=s, outer_fold=f, K=K, method=m, channels=K if keep is None else len(keep),
                     kept=" ".join(map(str, [] if keep is None else keep)))
            p, _ = FC.predict(a, net, images, rows["test"], mean, std)
            r.update(FC.scores(yte, gte, p, "before_test"))
            FC.finetune(a, net, images, rows["train"], y[rows["train"]], mean, std, seed=9000 + 1000 * s + 10 * f + K)
            p, _ = FC.predict(a, net, images, rows["test"], mean, std)
            r.update(FC.scores(yte, gte, p, "after_test"))
            r["seconds"] = time.time() - t0
            res.append(r)
            print(f"  {arch} seed {s} outer {f} K={K:3d} {m:7s}: F1 before {r['before_test_macro_f1']:.3f}  "
                  f"after {r['after_test_macro_f1']:.3f}  ({r['seconds']:.0f}s)", flush=True)
            del net
        pd.DataFrame(res).to_csv(os.path.join(od, "results.csv"), index=False)
        json.dump(dict(vars(a), manifest_sha256=sha, seed=s, outer_fold=f), open(os.path.join(od, "config.json"), "w"),
                  indent=2, default=str)
    report(a.out)


if __name__ == "__main__":
    main()
