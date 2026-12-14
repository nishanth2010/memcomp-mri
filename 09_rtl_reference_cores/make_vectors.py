#!/usr/bin/env python3
"""
Week 13: test vectors for the quant_mlp RTL.

Trains the K -> 32 -> 3 MLP of week 11 on one hold-out model (default ResNet-18, seed 0, outer fold 0),
on the QUBO mask (bit set {1,2,3}, l3 = 0.3, K = 8, tabu) chosen on that model's hold-out fold,
converts it to integers (mlp_int.build) and writes tb/mlp_vectors.npz with
  - the integer parameters,
  - X_rec: the input codes of every recorded image of that model (training, hold-out and test folds),
  - X_rand: random codes (plus all-zero and all-maximum vectors),
  - float vs integer test-fold macro-F1 and agreement.

Usage: python 09_rtl_reference_cores/make_vectors.py [--emb runs_holdout/resnet18/seed0/outer0/sel_embeddings.npz]
"""
import argparse
import json
import os

import numpy as np

import _paths  # noqa: F401
import mlp_int as MI
from common import metrics
from mp_select import Fold, decode, solve
from run_selection import features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", default="runs_holdout/resnet18/seed0/outer0/sel_embeddings.npz")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--acc-bits", type=int, default=24)
    ap.add_argument("--random", type=int, default=10000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tb", "mlp_vectors.npz"))
    a = ap.parse_args()
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    arch = a.arch or a.emb.split(os.sep)[-4]
    fold = Fold(a.emb, arch)
    bits_set = (1, 2, 3)
    Q, c, _ = fold.qubo(bits_set, a.K, l3=a.l3)
    ch, bits, _, _ = decode(solve(Q, c, 3, "tabu", a.K, seed=0), 3, bits_set, fold.pool)
    Xtr = features(fold.tr["emb"], ch, bits, fold.lo_t, fold.hi_t)
    sc = StandardScaler().fit(Xtr)
    mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(sc.transform(Xtr), fold.tr["y"])
    P = MI.build(mlp, sc, ch, bits, fold.lo_t, fold.hi_t, fold.tr["emb"], a.acc_bits)
    z = np.load(a.emb, allow_pickle=True)
    emb_all = np.concatenate([z["train_emb"], z["holdout_emb"], z["test_emb"]])
    X_rec = MI.codes(emb_all, ch, bits, fold.lo_t, fold.hi_t)
    X_te = MI.codes(fold.te["emb"], ch, bits, fold.lo_t, fold.hi_t)
    rng = np.random.default_rng(0)
    top = (2 ** np.asarray(bits)) - 1
    X_rand = np.vstack([np.zeros((1, len(ch)), np.int64), top[None, :],
                        rng.integers(0, top + 1, size=(a.random, len(ch)))])
    pf = mlp.predict_proba(sc.transform(features(fold.te["emb"], ch, bits, fold.lo_t, fold.hi_t)))
    ci, _, _ = MI.infer(P, X_te)
    res = dict(f1_float=metrics(fold.te["y"], pf)["macro_f1"],
               f1_int=metrics(fold.te["y"], np.eye(3)[ci])["macro_f1"],
               acc_agreement=float((pf.argmax(1) == ci).mean()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, W1=P["W1"], B1=P["B1"], W2=P["W2"], B2=P["B2"], MQ=P["MQ"], S=P["S"], acc_bits=P["acc_bits"],
             K=P["K"], channels=np.asarray(ch), bits=np.asarray(bits), X_rec=X_rec, X_rand=X_rand, **res)
    print(json.dumps(dict(model=a.emb, K=len(ch), mask=" ".join(f"{x}:{b}" for x, b in zip(ch, bits)),
                          S=P["S"], recorded_vectors=len(X_rec), random_vectors=len(X_rand), **res), indent=1))


if __name__ == "__main__":
    main()
