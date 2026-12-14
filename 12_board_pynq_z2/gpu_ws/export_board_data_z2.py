#!/usr/bin/env python3
"""
PYNQ-Z2 variant (adds --dmm-pool; everything else as export_board_data.py).
Everything the board run needs, in one file (board_bundle/board_bundle.npz + bundle_info.json):

  * test images of the chosen model (network inputs from prep_inputs.py, float16, z-scored), labels;
  * test embeddings: fp32 (recorded) and, if the Vitis AI step ran, INT8 (q_embeddings.npz);
  * two classifier pipelines, each = feature mask (channels + bit-widths) + per-channel ranges + integer
    MLP parameters (mlp_int.build), trained on the INT8 embeddings when available (that is what the DPU
    delivers), else on fp32:
      tabu128 : pool 128, K = 8, tabu mask (the E-table / weeks 13-15 setting)
      dmm64   : pool 64,  K = 8, mask found by the DMM core's integer model (the instance the board's
                DMM core solves, so the board can run selection -> classification end to end);
  * the DMM selection instance (pool 64, K = 8, 192 variables, 36,864 clauses): QUBO (for the energy of
    the top-K readout), integer parameters, and for every P in --P the lane schedule (slot words, group
    shifts, slot map); golden integer-model runs for every x_l format in --xf: initial states and v after
    every chunk of --check steps, for --restarts restarts of --steps steps.

Usage (the repository root folder, normal conda env, after prep_inputs.py and optionally the Vitis AI step):
  python 11_fpga_parallel_core/export_board_data.py [--work vitis_ai_work] [--out board_bundle]
"""
import argparse
import json
import os
import time

import numpy as np

import _paths  # noqa: F401
import dmm_int as DI
import dmm_par_host as H
import mlp_int as MI
from common import metrics
from mp_select import Fold, decode, solve
from qubo import energy
from selection_hw import BITS, NB, dmm_params, dynamics_sat, khot


def train_mlp(fold, ch, bits, acc_bits):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from run_selection import features
    Xtr = features(fold.tr["emb"], ch, bits, fold.lo_t, fold.hi_t)
    sc = StandardScaler().fit(Xtr)
    mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(sc.transform(Xtr), fold.tr["y"])
    P = MI.build(mlp, sc, ch, bits, fold.lo_t, fold.hi_t, fold.tr["emb"], acc_bits)
    pf = mlp.predict_proba(sc.transform(features(fold.te["emb"], ch, bits, fold.lo_t, fold.hi_t)))
    return P, pf


def golden_dmm(cl, prm, n, Q, c, K, restarts, steps, check, seed):
    """Integer-model reference of the board loop: per restart, run `check` steps, read v, top-K, energy."""
    rng = np.random.default_rng(seed)
    M = len(cl["WH"])
    inits, trace, best_e, best_x = [], [], np.inf, None
    for _ in range(restarts):
        st = DI.init_state(n, M, rng, prm)
        inits.append({k: v.copy() for k, v in st.items()})
        tr = []
        for _ in range(steps // check):
            st, _, _, _ = DI.run(cl, prm, n, check, st, check)
            tr.append(st["v"].copy())
            x = khot(st["v"], K)
            e = energy(Q, c, x)
            if e < best_e:
                best_e, best_x = e, x
        trace.append(np.array(tr))
    return dict(v0=np.array([s["v"] for s in inits]), xs0=np.array([s["xs"] for s in inits]),
                xl0=np.array([s["xl"] for s in inits]), v_trace=np.array(trace), best_e=best_e, best_x=best_x.astype(np.int8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="vitis_ai_work", help="prep_inputs.py / Vitis AI folder")
    ap.add_argument("--dmm-params", default="dmm_tuning/best_params.json")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--l3", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--acc-bits", type=int, default=24)
    ap.add_argument("--P", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--xf", type=int, nargs="+", default=[22, 6])
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=500, help="steps per restart")
    ap.add_argument("--check", type=int, default=50)
    ap.add_argument("--dmm-pool", type=int, default=64, help="pool of the DMM instance (PYNQ-Z2 pilot: 32 -> 96 variables)")
    ap.add_argument("--train-on", choices=["auto", "fp32", "int8"], default="auto")
    ap.add_argument("--out", default="board_bundle")
    a = ap.parse_args()
    t0 = time.time()
    info = json.load(open(os.path.join(a.work, "prep_info.json")))
    arch = info["arch"]
    fp_path = os.path.join(a.work, "sel_embeddings.npz")
    q_path = os.path.join(a.work, "q_embeddings.npz")
    have_q = os.path.exists(q_path)
    src = {"auto": "int8" if have_q else "fp32"}.get(a.train_on, a.train_on)
    if src == "int8" and not have_q:
        raise SystemExit(f"{q_path} missing: run the Vitis AI step or use --train-on fp32")
    emb_path = q_path if src == "int8" else fp_path
    print(f"model {info['model']} ({arch}); pipelines trained on {src} embeddings", flush=True)
    zf = np.load(fp_path, allow_pickle=True)
    te_idx = zf["test_index"]
    B = dict(test_index=te_idx, test_y=zf["test_y"], test_group_id=zf["test_group_id"], test_emb_fp32=zf["test_emb"].astype(np.float32))
    if have_q:
        B["test_emb_int8sim"] = np.load(q_path)["test_emb"].astype(np.float32)
    inputs = np.load(os.path.join(a.work, "inputs_224.npy"), mmap_mode="r")
    B["test_inputs"] = np.asarray(inputs[te_idx], np.float16)
    meta = dict(model=info["model"], arch=arch, train_on=src, have_int8=have_q, K=a.K, l3=a.l3, tau=a.tau, acc_bits=a.acc_bits,
                pipelines={}, dmm={})

    # ---- pipeline 1: tabu mask, pool 128
    f128 = Fold(emb_path, arch, 128)
    Q, c, _ = f128.qubo(BITS, a.K, tau=a.tau, l3=a.l3)
    ch, bits, _, _ = decode(solve(Q, c, NB, "tabu", a.K, seed=0), NB, BITS, f128.pool)
    pipes = {"tabu128": (f128, ch, bits)}

    # ---- DMM instance, pool 64 (what the board's DMM core solves)
    f64 = Fold(emb_path, arch, a.dmm_pool)
    p = dmm_params(a.dmm_params)
    Q64, c64, _ = f64.qubo(BITS, a.K, tau=a.tau, l3=a.l3)
    sat = dynamics_sat(f64, a.K, p, a.tau, a.l3)
    cl = DI.encode(sat)
    n, M = Q64.shape[0], len(cl["WH"])
    B["dmm_Q"], B["dmm_c"], B["dmm_pool"] = Q64, np.float64(c64), f64.pool
    meta["dmm"] = dict(pool=int(a.dmm_pool), n=int(n), M=int(M), K=a.K, nb=NB, bits=list(BITS), params={k: float(v) for k, v in p.items()},
                       restarts=a.restarts, steps=a.steps, check=a.check, P=a.P, xf=a.xf, schedules={}, golden={})
    for P in a.P:
        sch = H.schedule(cl, P)
        H.check_banks(cl, sch, P)
        B[f"sch{P}_words"] = np.array([int(w) for w in H.slot_words(cl, sch)], dtype=np.uint64)
        B[f"sch{P}_D"] = sch["D"].astype(np.int64)
        B[f"sch{P}_slot"] = sch["slot"].ravel().astype(np.int64)
        meta["dmm"]["schedules"][P] = dict(G=int(sch["G"]), util=round(float(sch["util"]), 4),
                                         cycles_per_step=H.cycles_per_step(n, sch["G"], P, k=4))
    dmm_mask = None
    for xf in a.xf:
        prm = DI.quantise_params({k: v for k, v in p.items() if k != "clause_l4"}, xf=xf)
        g = golden_dmm(cl, prm, n, Q64, c64, a.K, a.restarts, a.steps, a.check, seed=0)
        for k, v in g.items():
            B[f"dmm_xf{xf}_{k}"] = v
        B[f"dmm_xf{xf}_prm"] = np.array([prm[k] for k in ("ALPHA", "BETA", "ZETA", "GAMMA", "DELTA", "DVMAX", "EPS", "KMAX")], np.int64)
        chd, bd, _, _ = decode(g["best_x"], NB, BITS, f64.pool)
        meta["dmm"]["golden"][xf] = dict(best_energy=float(g["best_e"]), mask=[[int(x), int(b)] for x, b in zip(chd, bd)])
        if dmm_mask is None:
            dmm_mask = (chd, bd)
        print(f"DMM golden x_l Q10.{xf}: best energy {g['best_e']:.4f}, mask {meta['dmm']['golden'][xf]['mask']}", flush=True)
    pipes[f"dmm{a.dmm_pool}"] = (f64, dmm_mask[0], dmm_mask[1])

    # ---- integer MLPs
    for name, (fold, ch, bits) in pipes.items():
        Pm, pf = train_mlp(fold, ch, bits, a.acc_bits)
        X = MI.codes(fold.te["emb"], ch, bits, fold.lo_t, fold.hi_t)
        ci, logit, _ = MI.infer(Pm, X)
        y = fold.te["y"]
        m = dict(channels=[int(x) for x in ch], bits=[int(b) for b in bits], S=int(Pm["S"]),
                 f1_float=metrics(y, pf)["macro_f1"], f1_int=metrics(y, np.eye(3)[ci])["macro_f1"])
        for e_name in ("fp32", "int8sim"):
            if f"test_emb_{e_name}" in B:
                Xe = MI.codes(B[f"test_emb_{e_name}"], ch, bits, fold.lo_t, fold.hi_t)
                ce, _, _ = MI.infer(Pm, Xe)
                m[f"f1_int_on_{e_name}_emb"] = metrics(y, np.eye(3)[ce])["macro_f1"]
        for k in ("W1", "B1", "W2", "B2", "MQ"):
            B[f"{name}_{k}"] = np.asarray(Pm[k], np.int64)
        B[f"{name}_ch"] = np.asarray(ch, np.int64)
        B[f"{name}_bits"] = np.asarray(bits, np.int64)
        B[f"{name}_lo"] = np.asarray(fold.lo_t[np.asarray(ch)], np.float64)
        B[f"{name}_hi"] = np.asarray(fold.hi_t[np.asarray(ch)], np.float64)
        B[f"{name}_golden_codes"] = X
        B[f"{name}_golden_class"] = ci
        B[f"{name}_golden_logits"] = logit
        meta["pipelines"][name] = m
        print(f"{name}: mask {list(zip(m['channels'], m['bits']))}, F1 float {m['f1_float']:.4f} int {m['f1_int']:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "board_bundle.npz"), **B)
    meta["export_minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(meta, open(os.path.join(a.out, "bundle_info.json"), "w"), indent=1)
    print(f"-> {a.out}/board_bundle.npz ({os.path.getsize(os.path.join(a.out, 'board_bundle.npz')) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
