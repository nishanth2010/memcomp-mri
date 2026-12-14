"""
Mixed-precision channel selection with any bit set B (weeks 10-12).

Same QUBO as week 3 (build_qubo is already general in the number of bit-widths): variable
u = nb*i + k means channel i at bit-width B[k]; the penalty P on every pair of variables of
one channel allows at most one bit-width per channel.
  R[i,k]  Miller-Madow mutual information of channel i quantised to B[k] bits, from the
          selection hold-out fold, normalised by the largest value over all (i, k)
  C[i,k]  last-stage MAC + memory cost at B[k] bits, relative to one 8-bit channel
"""
import os

import numpy as np

import _paths  # noqa: F401
from qubo import LAST_STAGE, build_qubo, energy, mutual_info_mm, quant_ranges, quantise_codes, redundancy
from run_selection import features
from solvers import solve_tabu
from greedy import swap_descent


def relevance_b(F, y, lo, hi, bits):
    R = np.zeros((F.shape[1], len(bits)))
    for k, b in enumerate(bits):
        codes = quantise_codes(F, lo, hi, b)
        for i in range(F.shape[1]):
            R[i, k] = mutual_info_mm(codes[:, i], y)
    m = R.max()
    return R / m if m > 0 else R


def cost_b(arch, N, bits, alpha_mac=1.0, alpha_mem=1.0, b_a=8, h1=32):
    s = LAST_STAGE[arch]
    mac = np.array([s["c_in"] * s["k"] ** 2 * s["hw"] * b * b_a for b in bits], float)
    mem = np.array([(s["c_in"] * s["k"] ** 2 + h1) * b for b in bits], float)
    mac8 = s["c_in"] * s["k"] ** 2 * s["hw"] * 8 * b_a
    mem8 = (s["c_in"] * s["k"] ** 2 + h1) * 8
    return np.tile(alpha_mac * mac / mac8 + alpha_mem * mem / mem8, (N, 1))


def repair_b(Q, c, x, nb):
    """At most one bit-width per channel: keep the one that gives the lowest energy."""
    x = np.asarray(x, np.int8).copy()
    for i in range(len(x) // nb):
        on = np.flatnonzero(x[nb * i: nb * i + nb])
        if len(on) > 1:
            best = None
            for k in on:
                t = x.copy()
                t[nb * i: nb * i + nb] = 0
                t[nb * i + k] = 1
                e = energy(Q, c, t)
                if best is None or e < best[0]:
                    best = (e, t)
            x = best[1]
    return x


def decode(x, nb, bits, pool):
    X = np.asarray(x).reshape(-1, nb)
    sel = np.flatnonzero(X.any(1))
    return pool[sel], [bits[int(X[i].argmax())] for i in sel], sel, [int(X[i].argmax()) for i in sel]


def onehot(sel, kidx, N, nb):
    x = np.zeros(N * nb, np.int8)
    x[nb * np.asarray(sel, int) + np.asarray(kidx, int)] = 1
    return x


def mrmr_b(R, Dfull, K, k):
    rel = R[:, k]
    S = [int(np.argmax(rel))]
    while len(S) < K:
        score = rel - Dfull[:, S].mean(1)
        score[S] = -np.inf
        S.append(int(np.argmax(score)))
    return np.array(S)


class Fold:
    """Selection statistics of one hold-out model (pool of the most relevant channels)."""

    def __init__(self, path, arch, pool=128):
        z = np.load(path, allow_pickle=True)
        self.arch = arch
        self.F, self.y = z["holdout_emb"].astype(np.float64), z["holdout_y"]
        self.tr = dict(emb=z["train_emb"], y=z["train_y"])
        self.te = dict(emb=z["test_emb"], y=z["test_y"], group_id=z["test_group_id"], index=z["test_index"])
        self.lo_s, self.hi_s = quant_ranges(self.F)
        self.lo_t, self.hi_t = quant_ranges(self.tr["emb"].astype(np.float64))
        R8 = relevance_b(self.F, self.y, self.lo_s, self.hi_s, (8,))
        self.pool = np.sort(np.argsort(-R8[:, 0], kind="stable")[:min(pool, self.F.shape[1])])
        self._R, self._D = {}, {}

    def R(self, bits):
        if bits not in self._R:
            self._R[bits] = relevance_b(self.F[:, self.pool], self.y, self.lo_s[self.pool], self.hi_s[self.pool], bits)
        return self._R[bits]

    def D(self, tau):
        if tau not in self._D:
            self._D[tau] = redundancy(self.F[:, self.pool], tau)
        return self._D[tau]

    def qubo(self, bits, K, tau=0.3, l1=1.0, l2=1.0, l3=0.1, l4=2.0, P=5.0, alpha_mac=1.0, alpha_mem=1.0):
        C = cost_b(self.arch, len(self.pool), bits, alpha_mac, alpha_mem)
        Q, c = build_qubo(self.R(bits), self.D(tau), C, K, l1=l1, l2=l2, l3=l3, l4=l4, P=P)
        return Q, c, C


def solve(Q, c, nb, method, K, R=None, seed=0):
    """tabu, or greedy = swap descent from the top-K channels at their most relevant bit-width."""
    if method == "tabu":
        x = solve_tabu(Q, c, restarts=2, seed=seed)
    elif method == "greedy":
        top = np.argsort(-R.max(1), kind="stable")[:K]
        x = swap_descent(Q, c, onehot(top, R[top].argmax(1), R.shape[0], nb))
    else:
        raise ValueError(method)
    return repair_b(Q, c, x, nb)


def score(fold, ch, bits, clf="logreg"):
    """Fit on the training folds' embeddings (channels quantised as selected), predict the test fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from common import metrics
    Xtr = features(fold.tr["emb"], ch, bits, fold.lo_t, fold.hi_t)
    Xte = features(fold.te["emb"], ch, bits, fold.lo_t, fold.hi_t)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xtr, fold.tr["y"])
    p = m.predict_proba(Xte)
    r = metrics(fold.te["y"], p)
    return dict(test_macro_f1=r["macro_f1"], test_accuracy=r["accuracy"], test_mcc=r["mcc"],
                test_auc=r["auc_ovr_macro"]), p.astype(np.float32)


def fold_paths(runs, archs, seeds, sub=""):
    out = []
    for arch in archs:
        for s in seeds:
            base = os.path.join(runs, arch, f"seed{s}")
            if not os.path.isdir(base):
                continue
            for d in sorted(os.listdir(base)):
                p = os.path.join(base, d, sub, "sel_embeddings.npz")
                if d.startswith("outer") and os.path.exists(p):
                    out.append((arch, s, int(d[5:]), p))
    return out

