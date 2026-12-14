#!/usr/bin/env python3
"""
Weeks 16-18 (CPU): experiments E7-E10 on the real MRI selection QUBOs, scored with the deployable
integer K -> 32 -> 3 MLP (24-bit accumulators, as in the RTL).

For every hold-out model (arch x seed x outer fold) and embedding source (fp32, and the week-8 QAT
W4A4 network where present), K = 4, 8, 16, the mixed-precision QUBO (B = {1,2,3}, l3 = 0.3, tau = 0.3)
is solved by
  E7   tabu, greedy swap, SA, simulated bifurcation (dSB, new: best of dt 0.25/0.5/1.0, 64 replicas;
       'sb_ls' adds a swap-descent polish), and Gurobi if gurobipy is installed
       with a full licence (free academic licence; the pip size-limited licence is too small for
       these QUBOs and is skipped). Time limit --gurobi-s; 'proven optimal' is recorded
  E8   GA and binary PSO (week 12)
  E9   DMM, float, two variants at the same budget (--dmm-steps):
         dmm_w4      week-4 tuned parameters, 4 restarts
         dmm_noltm   long-term memory off (alpha = 0), 16 restarts (the weeks 13-15 lesson)
  E10  the same two variants on the integer RTL model (dmm_int.py, bit-exact to rtl/dmm_core.v,
       x_l Q10.22). The host reads the voltages every --check steps and takes the K channels with the
       highest voltage (top-K readout, as in week 4), exactly what the host does with the FPGA core.
The DMM runs on the week-4 dynamics QUBO (cardinality term scaled by clause_l4); every mask is repaired
to one bit-width per channel and scored on the full QUBO. Energy gap = above the best of all solvers.
Every distinct mask is scored once with the integer MLP (same training as week 11, mlp_fixed.py).

Usage: python 10_selection_hw_etable/selection_hw.py --jobs 13
Writes selection_hw/<arch>/seed<s>/outer<f>/<source>/results.csv + preds.npz, selection_hw/all_results.csv
       --dump-rtl-case PATH  writes one real selection instance (pool 64, fits the RTL's 16-bit clause
                             address) for the cocotb spot check, then exits
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import dmm_int as DI
from common import metrics
from greedy import swap_descent
from mlp_fixed import int_mlp, sources_for
from mp_select import Fold, decode, fold_paths, repair_b, solve
from qubo import energy, to_ising, to_max2sat
from run_selection import features
from sel_week12 import solve_ga, solve_pso
from solvers import solve_dmm, solve_sa
import solvers

BITS, NB = (1, 2, 3), 3
WEEK4_TUNED = dict(alpha=2.15, beta=43.8, gamma=0.239, delta=0.0, zeta=0.67, dv_max=0.05, clause_l4=0.3)
ACC_BITS = 24


def khot(v, K, nb=NB):
    """Top-K readout: the K channels with the highest voltage, each at its highest-voltage bit-width."""
    V = np.asarray(v, np.float64).reshape(-1, nb)
    ch = np.argsort(-V.max(1), kind="stable")[:K]
    x = np.zeros(V.size)
    x[nb * ch + V[ch].argmax(1)] = 1
    return x


solvers.khot_readout = khot         # week-3 solve_dmm calls this for its top-K readout (2-bit version there)


def solve_sb(Q, c, seed=0, reps=64, steps=2000, dt=0.5):
    """Discrete simulated bifurcation (Goto et al. 2021) on the Ising form, field folded in through
    one auxiliary spin. Returns the best replica (QUBO energy) as a 0/1 vector."""
    J, h, _ = to_ising(Q, c)
    n = len(h)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = J + J.T
    A[:n, n] = A[n, :n] = h                       # E = c' + 0.5 s'A s'  with s'_aux = +1
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.1, 0.1, (n + 1, reps))
    y = rng.uniform(-0.1, 0.1, (n + 1, reps))
    c0 = 0.5 / (np.sqrt(n + 1) * max(np.sqrt((A ** 2).sum() / ((n + 1) * n)), 1e-12))
    for t in range(steps):
        a = t / steps
        y += dt * (-(1.0 - a) * x - c0 * (A @ np.sign(x)))    # minimise: force along -A s
        x += dt * y
        wall = np.abs(x) > 1
        x[wall] = np.sign(x[wall])
        y[wall] = 0
    s = np.sign(x)
    s[s == 0] = 1
    s = s[:n] * s[n]                              # gauge: auxiliary spin = +1
    X = ((s + 1) / 2).T
    E = np.einsum("ri,ij,rj->r", X, Q, X) + c
    return X[np.argmin(E)].astype(np.int8)


def solve_sb_best(Q, c, seed=0, reps=64, steps=2000, dts=(0.25, 0.5, 1.0)):
    """dSB is sensitive to its time step on these penalty-heavy QUBOs: run each dt, keep the best replica."""
    xs = [solve_sb(Q, c, seed, reps, steps, dt) for dt in dts]
    return min(xs, key=lambda x: energy(Q, c, x))


def solve_gurobi(Q, c, time_s, threads=1):
    import gurobipy as gp
    from gurobipy import GRB
    n = Q.shape[0]
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            m.Params.TimeLimit = time_s
            m.Params.Threads = threads
            x = m.addMVar(n, vtype=GRB.BINARY)
            m.setObjective(x @ Q @ x + c, GRB.MINIMIZE)
            try:
                m.optimize()
            except gp.GurobiError as e:            # e.g. the free size-limited pip licence: these QUBOs are too large
                print(f"Gurobi skipped: {e}", flush=True)
                return None, False
            if m.SolCount == 0:
                return None, False
            return np.round(x.X).astype(np.int8), m.Status == GRB.OPTIMAL


def have_gurobi(n=384):
    """True only if gurobipy is installed with a licence that takes a dense QUBO of this size."""
    try:
        import gurobipy  # noqa: F401
    except ImportError:
        return False
    rng = np.random.default_rng(0)
    x, _ = solve_gurobi(np.triu(rng.normal(size=(n, n))), 0.0, 1.0)
    return x is not None


def dmm_params(path):
    p = dict(WEEK4_TUNED)
    if path and os.path.exists(path):
        p.update(json.load(open(path)))
    return p


def dmm_float(Q, c, sat, p, K, steps, restarts, check, seed):
    q = {k: v for k, v in p.items() if k != "clause_l4"}
    return solve_dmm(Q, c, seed=seed, K=K, sat=sat,
                     params=dict(q, steps=max(check, steps // restarts), restarts=restarts, check_every=check, stall=10 ** 9))


def dmm_integer(Q, c, sat, p, K, steps, restarts, check, seed, xf=22):
    """The RTL core (bit-exact model) driven like the FPGA host: run `check` steps, read v, top-K, repeat."""
    prm = DI.quantise_params({k: v for k, v in p.items() if k != "clause_l4"}, xf=xf)
    cl = DI.encode(sat)
    n, M = Q.shape[0], len(cl["WH"])
    rng = np.random.default_rng(seed)
    best_e, best_x = np.inf, None
    for _ in range(restarts):
        st = DI.init_state(n, M, rng, prm)
        for _ in range(max(1, steps // restarts // check)):
            st, _, _, _ = DI.run(cl, prm, n, check, st, check)
            x = khot(st["v"], K)
            e = energy(Q, c, x)
            if e < best_e:
                best_e, best_x = e, x
    return best_x.astype(np.int8)


def int_logits(mlp, sc, ch, b, fold, acc_bits):
    """Week-11 integer MLP (mlp_fixed.int_mlp). If a hidden unit is dead and its bias becomes NaN there,
    fall back to the RTL golden model (mlp_int.py, weeks 13-15), which folds dead units into the bias."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            logits, _, _ = int_mlp(mlp, sc, ch, b, fold.lo_t, fold.hi_t, fold.tr["emb"], fold.te["emb"], acc_bits)
            if np.isfinite(logits).all():
                return logits, "mlp_fixed"
        except ValueError:
            pass
    import mlp_int as MI
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            P = MI.build(mlp, sc, ch, b, fold.lo_t, fold.hi_t, fold.tr["emb"], acc_bits)
            _, out, _ = MI.infer(P, MI.codes(fold.te["emb"], ch, b, fold.lo_t, fold.hi_t))
        logits = out * P["sh"] * P["s2"]
        if np.isfinite(logits).all():
            return logits, "mlp_int"
    except (ValueError, FloatingPointError):
        pass
    print(f"  integer MLP failed for mask {list(zip(ch, b))}: F1 recorded as NaN", flush=True)
    return None, "failed"


def dynamics_sat(fold, K, p, tau, l3):
    Qd, _, _ = fold.qubo(BITS, K, tau=tau, l3=l3, l4=2.0 * p["clause_l4"])
    return to_max2sat(*to_ising(Qd, 0.0))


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
    p = dmm_params(a.dmm_params)
    variants = {"dmm_w4": (p, 4), "dmm_noltm": (dict(p, alpha=0.0), 16)}
    rows, preds, scored = [], {}, {}
    for K in a.K:
        Q, c, C = fold.qubo(BITS, K, tau=a.tau, l3=a.l3)
        sat = dynamics_sat(fold, K, p, a.tau, a.l3)
        R = fold.R(BITS)
        runs = {
            "tabu": lambda: solve(Q, c, NB, "tabu", K, seed=f),
            "greedy": lambda: solve(Q, c, NB, "greedy", K, R=R, seed=f),
            "sa": lambda: solve_sa(Q, c, seed=f),
            "sb": lambda: solve_sb_best(Q, c, seed=f, reps=a.sb_reps, steps=a.sb_steps),
            "sb_ls": lambda: swap_descent(Q, c, repair_b(Q, c, solve_sb_best(Q, c, seed=f, reps=a.sb_reps, steps=a.sb_steps), NB)),
            "ga": lambda: solve_ga(Q, c, NB, K, seed=f),
            "pso": lambda: solve_pso(Q, c, NB, K, seed=f),
        }
        for name, (pv, rs) in variants.items():
            runs[name] = (lambda pv=pv, rs=rs: dmm_float(Q, c, sat, pv, K, a.dmm_steps, rs, a.check, f))
            runs[name + "_int"] = (lambda pv=pv, rs=rs: dmm_integer(Q, c, sat, pv, K, a.dmm_steps, rs, a.check, f))
        if a.gurobi:
            runs["gurobi"] = lambda: solve_gurobi(Q, c, a.gurobi_s)
        exp = dict(tabu="E7", greedy="E7", sa="E7", sb="E7", sb_ls="E7", gurobi="E7", ga="E8", pso="E8",
                   dmm_w4="E9", dmm_noltm="E9", dmm_w4_int="E10", dmm_noltm_int="E10")
        for m, fn in runs.items():
            t = time.perf_counter()
            out = fn()
            secs = time.perf_counter() - t
            optimal = None
            if m == "gurobi":
                out, optimal = out
                if out is None:
                    continue
            x = repair_b(Q, c, np.asarray(out), NB)
            ch, b, sel, kidx = decode(x, NB, BITS, fold.pool)
            mask = " ".join(f"{c_}:{b_}" for c_, b_ in zip(ch, b))
            r = dict(arch=arch, seed=s, outer_fold=f, source=src, K=K, experiment=exp[m], method=m,
                     energy=energy(Q, c, x), time_s=secs, channels=len(ch), mean_bits=float(np.mean(b)) if len(b) else np.nan,
                     hw_cost=float(C[sel, kidx].sum()) if len(sel) else 0.0, gurobi_optimal=optimal, mask=mask)
            if len(ch):
                if mask not in scored:
                    Xtr = features(fold.tr["emb"], ch, b, fold.lo_t, fold.hi_t)
                    sc = StandardScaler().fit(Xtr)
                    mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(
                        sc.transform(Xtr), fold.tr["y"])
                    logits, scorer = int_logits(mlp, sc, ch, b, fold, ACC_BITS)
                    if logits is None:
                        scored[mask] = dict(pred_key=None, scorer=scorer, int_macro_f1=np.nan, int_accuracy=np.nan,
                                            int_mcc=np.nan)
                        r.update(scored[mask])
                        rows.append(r)
                        continue
                    pi = np.exp(logits - logits.max(1, keepdims=True))
                    pi /= pi.sum(1, keepdims=True)
                    key = f"m{len(scored)}"
                    preds[key] = pi.astype(np.float32)
                    mi = metrics(fold.te["y"], pi)
                    scored[mask] = dict(pred_key=key, scorer=scorer, int_macro_f1=mi["macro_f1"], int_accuracy=mi["accuracy"],
                                        int_mcc=mi["mcc"])
                r.update(scored[mask])
            rows.append(r)
    df = pd.DataFrame(rows)
    best = df.groupby("K").energy.transform("min")
    df["gap"] = (df.energy - best) / best.abs()
    df.to_csv(os.path.join(od, "results.csv"), index=False)
    np.savez_compressed(os.path.join(od, "preds.npz"), y=fold.te["y"], group_id=fold.te["group_id"],
                        index=fold.te["index"], **preds)
    return f"{arch} seed {s} outer {f} {src}: {len(rows)} rows ({time.time() - t0:.0f}s)"


def report(out):
    parts = [pd.read_csv(os.path.join(r, "results.csv")) for r, _, fs in os.walk(out) if "results.csv" in fs]
    if not parts:
        return
    df = pd.concat(parts)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    order = ["tabu", "greedy", "sa", "sb", "sb_ls", "gurobi", "ga", "pso", "dmm_w4", "dmm_noltm", "dmm_w4_int", "dmm_noltm_int"]
    L = ["# E7-E10: solvers on the real selection QUBOs (integer MLP scoring)", "",
         "Mean over models. Gap = energy above the best of all solvers on that QUBO; 'best found' = share of "
         "QUBOs where the solver reached that best. F1 = test macro-F1 of the integer MLP (24-bit accumulators).", ""]
    if "gurobi" in set(df.method):
        g = df[df.method == "gurobi"]
        L += [f"Gurobi proved optimality on {g.gurobi_optimal.astype(bool).mean():.0%} of {len(g)} QUBOs.", ""]
    for (arch, src), g in df.groupby(["arch", "source"]):
        L += [f"## {arch}, embeddings: {src}", "", "| K | Solver | Exp. | Median gap | Best found | F1 | Mean bits | Time (s) |",
              "|---|---|---|---|---|---|---|---|"]
        for K, h in g.groupby("K"):
            for m in [x for x in order if x in set(h.method)]:
                t = h[h.method == m]
                L.append(f"| {K} | {m} | {t.experiment.iloc[0]} | {100 * t.gap.median():.2f}% | {(t.gap <= 1e-9).mean():.0%} | "
                         f"{t.int_macro_f1.mean():.3f} | {t.mean_bits.mean():.2f} | {t.time_s.mean():.1f} |")
        L.append("")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def dump_rtl_case(path, a):
    """One real selection instance small enough for the RTL's 16-bit clause address (pool 64, K 8)."""
    jobs = list(fold_paths(a.runs, a.archs, a.seeds))
    arch, s, f, emb = jobs[0]
    fold = Fold(emb, arch, 64)
    p = dmm_params(a.dmm_params)
    sat = dynamics_sat(fold, 8, p, a.tau, a.l3)
    var, q, w, const = sat
    q_params = {k: v for k, v in p.items() if k != "clause_l4"}
    np.savez(path, var=var, q=q, w=w, const=const, n=fold.pool.size * NB, params=json.dumps(q_params),
             source=f"{arch} seed {s} outer {f}, pool 64, K 8")
    print(f"RTL case: {arch} seed {s} outer {f}, n = {fold.pool.size * NB}, clauses = {len(w)} -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--qat-runs", default="runs_qat")
    ap.add_argument("--qat-v2-runs", default="/nonexistent")
    ap.add_argument("--sources", nargs="+", default=["fp32", "qat_w4a4"])
    ap.add_argument("--archs", nargs="+", default=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--K", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--pool", type=int, default=128)
    ap.add_argument("--dmm-params", default="dmm_tuning/best_params.json")
    ap.add_argument("--dmm-steps", type=int, default=10000)
    ap.add_argument("--check", type=int, default=50)
    ap.add_argument("--sb-reps", type=int, default=64)
    ap.add_argument("--sb-steps", type=int, default=2000)
    ap.add_argument("--gurobi-s", type=float, default=60.0)
    ap.add_argument("--no-gurobi", action="store_true")
    ap.add_argument("--out", default="selection_hw")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--dump-rtl-case", default=None)
    a = ap.parse_args()
    if a.dump_rtl_case:
        dump_rtl_case(a.dump_rtl_case, a)
        return
    a.gurobi = (not a.no_gurobi) and have_gurobi()
    print(f"Gurobi: {'yes, ' + str(a.gurobi_s) + ' s limit' if a.gurobi else 'not available (E7 uses tabu/greedy/SA/SB)'}", flush=True)
    print(f"DMM parameters: {dmm_params(a.dmm_params)}", flush=True)
    jobs = []
    for arch, s, f, _ in fold_paths(a.runs, a.archs, a.seeds):
        jobs += [(arch, s, f, src, p, a) for src, p in sources_for(arch, s, f, a) if src in a.sources]
    print(f"{len(jobs)} (model, embedding source) jobs on {a.jobs} processes", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(run_job, jobs):
            print("  " + msg, flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
