#!/usr/bin/env python3
"""
PYNQ-Z2 power campaign with an external USB power meter (the Z2 has no on-board power sensors).

Each call keeps ONE workload running for --seconds so the meter settles; at the end it asks you to type
the meter's watts reading, and saves everything to power_z2/<mode>_<run>.json.

  sudo -E python3 z2_power_loop.py --mode idle      --run 1    (overlay loaded, nothing running)
  sudo -E python3 z2_power_loop.py --mode dmm_core  --run 1    (DMM core: chunks of `check` steps, back to back)
  sudo -E python3 z2_power_loop.py --mode dmm_arm   --run 1    (same integer DMM model in numpy on the ARM Cortex-A9)
  sudo -E python3 z2_power_loop.py --mode mlp_core  --run 1    (MLP core, one test image after another)
  sudo -E python3 z2_power_loop.py --mode mlp_arm   --run 1    (same integer MLP in numpy on the ARM)
  sudo -E python3 z2_power_loop.py --summary                   (table of all saved runs -> power_z2/summary.md)

Energy per operation = meter watts x time per operation (total), and (watts - idle watts) x time (dynamic).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dmm_int as DI  # noqa: E402
import mlp_int as MI  # noqa: E402
from run_board import clauses_from_words, codes, read_build_info  # noqa: E402

OUT = os.path.join(HERE, "power_z2")
MODES = ("idle", "dmm_core", "dmm_arm", "mlp_core", "mlp_arm")


def load_everything(use_overlay):
    z = np.load(os.path.join(HERE, "board_bundle.npz"), allow_pickle=True)
    B = {k: z[k] for k in z.files}
    meta = json.load(open(os.path.join(HERE, "bundle_info.json")))
    bi = read_build_info(os.path.join(HERE, "build_info.txt"))
    gen = dict(zip(*[iter(bi.get("dmm_generics", "").split())] * 2))
    P, xf, gmax = int(gen.get("P", 4)), int(gen.get("XF", 22)), int(gen.get("GMAX", 0))
    ov = dmm = mlp = None
    clk = None
    if use_overlay:
        from pynq import Overlay
        from cores import DmmCore, MlpCore, MmioBus
        ov = Overlay(os.path.join(HERE, "memcomp.bit"))
        ips = ov.ip_dict
        base = lambda name, d: next((v["phys_addr"] for k, v in ips.items() if name in k), d)  # noqa: E731
        dmm = DmmCore(MmioBus(base("dmm", 0x43C00000)), P)
        mlp = MlpCore(MmioBus(base("mlp", 0x43C10000)))
        try:
            from pynq import Clocks
            clk = float(Clocks.fclk0_mhz)
        except Exception:  # noqa: BLE001
            clk = None
    return B, meta, bi, P, xf, gmax, ov, dmm, mlp, clk


def run_loop(fn, seconds):
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
        n += 1
    return n, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--watts", type=float, default=None, help="meter reading (asked for if not given)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.summary:
        return summary()
    if not a.mode:
        ap.error("--mode or --summary")
    B, meta, bi, P, xf, gmax, ov, dmm, mlp, clk = load_everything(use_overlay=True)
    d = meta["dmm"]
    n, check = d["n"], d["check"]
    G = d["schedules"][str(P)]["G"]
    if gmax and G > gmax:
        raise SystemExit(f"instance needs G = {G} groups at P = {P}, overlay has GMAX = {gmax}: rebuild or re-export")
    rec = dict(mode=a.mode, run=a.run, seconds=a.seconds, P=P, xf=xf, n=n, G=G, clauses=d["M"],
               pl_clk_mhz_build=float(bi.get("pl_clk_mhz", 0) or 0), pl_clk_mhz_board=clk, time=time.strftime("%F %T"))
    name = next(iter(k for k in meta["pipelines"] if k.startswith("dmm")), list(meta["pipelines"])[0])

    if a.mode == "idle":
        work = lambda: time.sleep(0.1)  # noqa: E731
        unit = None
    elif a.mode.startswith("dmm"):
        slot = B[f"sch{P}_slot"]
        prm_vals = B[f"dmm_xf{xf}_prm"]
        xs0, xl0, v0 = B[f"dmm_xf{xf}_xs0"][0], B[f"dmm_xf{xf}_xl0"][0], B[f"dmm_xf{xf}_v0"][0]
        if a.mode == "dmm_core":
            dmm.load(n, G, B[f"sch{P}_words"], B[f"sch{P}_D"], prm_vals, check, check)
            xs_s = np.where(slot >= 0, xs0[np.maximum(slot, 0)], 0)
            xl_s = np.where(slot >= 0, xl0[np.maximum(slot, 0)], 0)
            dmm.set_state(v0, xs_s, xl_s)

            def work():
                dmm.run()                      # continues from the current state: one chunk of `check` steps
            rec["first_chunk_bit_exact"] = None
        else:
            prm = dict(zip(("ALPHA", "BETA", "ZETA", "GAMMA", "DELTA", "DVMAX", "EPS", "KMAX"), [int(x) for x in prm_vals]))
            prm.update(XF=xf, ONE_XL=1 << xf, XL_MAX=(1 << (10 + xf)) - 1)
            cl = clauses_from_words(B[f"sch{P}_words"], slot, P)
            st = dict(v=v0, xs=xs0, xl=xl0)

            def work():
                DI.run(cl, prm, n, check, dict(st), check)
        unit = ("step", check)
    else:
        ch, bits = B[f"{name}_ch"], B[f"{name}_bits"]
        Pm = dict(W1=B[f"{name}_W1"], B1=B[f"{name}_B1"], W2=B[f"{name}_W2"], B2=B[f"{name}_B2"], MQ=B[f"{name}_MQ"],
                  S=int(meta["pipelines"][name]["S"]), acc_bits=int(meta["acc_bits"]), K=len(ch))
        key = "test_emb_int8sim" if "test_emb_int8sim" in B else "test_emb_fp32"
        X = codes(B[key], B[f"{name}_lo"], B[f"{name}_hi"], ch, bits)
        idx = [0]
        if a.mode == "mlp_core":
            mlp.load(Pm["W1"], Pm["B1"], Pm["W2"], Pm["B2"], Pm["MQ"], Pm["S"])

            def work():
                mlp.infer(X[idx[0] % len(X)])
                idx[0] += 1
        else:
            def work():
                MI.infer(Pm, X[idx[0] % len(X): idx[0] % len(X) + 1])
                idx[0] += 1
        unit = ("image", 1)
        rec["pipeline"] = name

    print(f"{a.mode}: running for {a.seconds:.0f} s. Watch the USB meter; note the steady watts in the LAST 20 s.", flush=True)
    calls, dt = run_loop(work, a.seconds)
    if a.mode == "dmm_core":
        st = dmm.status()
        rec["core_cycles_last_chunk"] = st["cycles"]
        if st["cycles"] and clk:
            rec["us_per_step_core_cycles"] = st["cycles"] / check / clk
    rec["calls"] = calls
    rec["wall_s"] = dt
    if unit:
        ops = calls * unit[1]
        rec["unit"] = unit[0]
        rec["ops"] = ops
        rec["us_per_op_wall"] = 1e6 * dt / ops
    w = a.watts
    while w is None:
        try:
            w = float(input("Type the meter reading in watts (e.g. 2.35): ").strip())
        except ValueError:
            print("a number please")
    rec["meter_W"] = w
    path = os.path.join(OUT, f"{a.mode}_{a.run}.json")
    json.dump(rec, open(path, "w"), indent=1)
    msg = f"saved {path}: {w:.3f} W"
    if unit:
        msg += f", {rec['us_per_op_wall']:.1f} us per {unit[0]}, {w * rec['us_per_op_wall']:.1f} uJ per {unit[0]} (total)"
    print(msg)


def summary():
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "*_*.json")))]
    idle = [r["meter_W"] for r in rows if r["mode"] == "idle"]
    p_idle = float(np.mean(idle)) if idle else None
    L = ["# PYNQ-Z2 power campaign (USB meter)", "",
         f"Idle (overlay loaded): {p_idle:.3f} W over {len(idle)} runs" if p_idle else "No idle run yet.", "",
         "| mode | runs | W mean | W sd | time per op (us) | op | energy/op total (uJ) | energy/op above idle (uJ) |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MODES[1:]:
        rs = [r for r in rows if r["mode"] == m]
        if not rs:
            continue
        W = np.array([r["meter_W"] for r in rs])
        t = np.array([r["us_per_op_wall"] for r in rs])
        e_tot = W * t
        e_dyn = (W - p_idle) * t if p_idle else None
        L.append(f"| {m} | {len(rs)} | {W.mean():.3f} | {W.std():.3f} | {t.mean():.1f} | {rs[0]['unit']} | {e_tot.mean():.1f} | "
                 + (f"{e_dyn.mean():.1f}" if e_dyn is not None else "-") + " |")
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
