#!/usr/bin/env python3
"""
Board run (KV260 or ZCU104 with PYNQ 3 + pynq_dpu): the whole hybrid pipeline on chip, checked against the
golden models, with latency and rail power.

  sudo -E python3 run_board.py --bundle board_bundle.npz --overlay memcomp.bit \
        --dpu-bit dpu.bit --xmodel memcomp_r18.xmodel [--n-images 613]
  python3 run_board.py --bundle board_bundle.npz --emulate      (no board: same flow on the golden models)

Stages
  1. CNN on the DPU (PYNQ-DPU overlay): INT8 ResNet-18 -> 512 embedding per test image (batch 1, timed).
     Compared with the Vitis AI INT8 simulation of the same model (bundle) -> agreement of the MLP codes.
  2. Our overlay (memcomp.bit: DMM core + MLP core behind AXI-Lite) replaces the DPU overlay.
  3. MLP core: for both pipelines (tabu128, dmm64), codes of the DPU embeddings -> core -> class.
     Bit-exact check against mlp_int.infer on the same codes; macro-F1 on the test fold; time per image,
     and the same integer MLP in numpy on the ARM core for comparison.
  4. DMM core: the pool-64 K=8 selection instance, restarts x chunks of `check` steps exactly as the golden
     run in the bundle; v compared with the golden trace after every chunk; core cycles -> time per step;
     the integer model in numpy on the ARM core for comparison; top-K readout + QUBO energy on the ARM.
  5. Power: mean of every PMBus rail PYNQ exposes, idle and during each stage.
Results: <out>/board_results.json and <out>/board_report.md
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dmm_int as DI      # noqa: E402  (copies of the weeks 13-15 golden models, numpy only)
import mlp_int as MI      # noqa: E402
from cores import DmmCore, MlpCore, MmioBus  # noqa: E402

BITS, NB = (1, 2, 3), 3


# ----------------------------------------------------------------------------- helpers
def codes(emb, lo, hi, ch, bits):
    out = []
    for j, (c, b) in enumerate(zip(ch, bits)):
        L = 2 ** int(b) - 1
        out.append(np.clip(np.rint((emb[:, c] - lo[j]) / (hi[j] - lo[j]) * L), 0, L))
    return np.stack(out, 1).astype(np.int64)


def macro_f1(y, pred, k=3):
    f = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        p = tp / max(1, np.sum(pred == c))
        r = tp / max(1, np.sum(y == c))
        f.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(f))


def khot(v, K, nb=NB):
    V = np.asarray(v, np.float64).reshape(-1, nb)
    ch = np.argsort(-V.max(1), kind="stable")[:K]
    x = np.zeros(V.size)
    x[nb * ch + V[ch].argmax(1)] = 1
    return x


class Power:
    """Mean rail power (W) over a code block, from PYNQ's PMBus sensors; no-op if unavailable."""

    def __init__(self, enabled):
        self.ok, self.sensors = False, {}
        if not enabled:
            return
        try:
            import pynq
            rails = pynq.get_rails()
            self.sensors = {n: r.power for n, r in rails.items() if getattr(r, "power", None) is not None}
            self.pynq = pynq
            self.ok = bool(self.sensors)
        except Exception as e:  # noqa: BLE001
            print(f"power monitoring unavailable: {e}")

    def measure(self, fn, interval=0.05):
        if not self.ok:
            t = time.perf_counter()
            r = fn()
            return r, dict(seconds=time.perf_counter() - t)
        rec = self.pynq.DataRecorder(*self.sensors.values())
        t = time.perf_counter()
        with rec.record(interval):
            r = fn()
        dt = time.perf_counter() - t
        fr = rec.frame
        rails = {str(c): float(fr[c].mean()) for c in fr.columns if np.issubdtype(fr[c].dtype, np.number)}
        return r, dict(seconds=dt, samples=int(len(fr)), rails_W=rails, total_W=float(sum(rails.values())))

    def idle(self, seconds=3.0):
        return self.measure(lambda: time.sleep(seconds))[1]


# ----------------------------------------------------------------------------- emulated cores (no board)
class EmuDmm:
    def __init__(self, P, slot, cl, xf_prm):
        self.P, self.slot, self.cl, self.prm = P, slot, cl, xf_prm

    def load(self, n, G, words, D, prm_vals, steps, check):
        self.n, self.G, self.steps, self.check = n, G, steps, check

    def set_steps(self, steps, check):
        self.steps, self.check = steps, check

    def set_state(self, v, xs_slot, xl_slot):
        M = len(self.cl["WH"])
        xs, xl = np.zeros(M, np.int64), np.zeros(M, np.int64)
        m = self.slot >= 0
        xs[self.slot[m]] = np.asarray(xs_slot)[m]
        xl[self.slot[m]] = np.asarray(xl_slot)[m]
        self.st = dict(v=np.asarray(v, np.int64).copy(), xs=xs, xl=xl)

    def run(self):
        self.st, self.best, _, self.k = DI.run(self.cl, self.prm, self.n, self.steps, self.st, self.check)

    def read_v(self):
        return self.st["v"].copy()

    def status(self):
        return dict(best=self.best, best_valid=1, k=self.k, steps=self.steps, cycles=None)


class EmuMlp:
    def load(self, W1, B1, W2, B2, MQ, S):
        self.P = dict(W1=W1, B1=B1, W2=W2, B2=B2, MQ=MQ, S=S, acc_bits=24, K=W1.shape[0])

    def infer(self, x):
        c, out, _ = MI.infer(self.P, np.asarray(x)[None, :])
        return int(c[0]), [int(v) for v in out[0]]


# ----------------------------------------------------------------------------- stages
def run_dpu(a, B, n_img, pw):
    from pynq_dpu import DpuOverlay
    ov = DpuOverlay(a.dpu_bit)
    ov.load_model(a.xmodel)
    dpu = ov.runner
    it, ot = dpu.get_input_tensors()[0], dpu.get_output_tensors()[0]
    shape_in, shape_out = tuple(it.dims), tuple(ot.dims)
    fin, fout = it.get_attr("fix_point"), ot.get_attr("fix_point")
    xin = [np.empty(shape_in, dtype=np.int8, order="C")]
    xout = [np.empty(shape_out, dtype=np.int8, order="C")]
    imgs = B["test_inputs"][:n_img]
    emb = np.zeros((n_img, int(np.prod(shape_out[1:]))), np.float32)
    lat = np.zeros(n_img)

    def loop():
        for i in range(n_img):
            t = time.perf_counter()
            q = np.clip(np.round(imgs[i].astype(np.float32) * (2.0 ** fin)), -128, 127).astype(np.int8)
            xin[0][0] = np.repeat(q[:, :, None], 3, axis=2)              # NHWC, gray -> 3 channels
            job = dpu.execute_async(xin, xout)
            dpu.wait(job)
            emb[i] = xout[0].reshape(-1).astype(np.float32) * (2.0 ** -fout)
            lat[i] = time.perf_counter() - t

    _, p = pw.measure(loop)
    # pure DPU time (no host pre/post) on one prepared input
    t = time.perf_counter()
    for _ in range(50):
        dpu.wait(dpu.execute_async(xin, xout))
    dpu_only = (time.perf_counter() - t) / 50
    del ov
    return emb, dict(source="dpu", fix_in=int(fin), fix_out=int(fout), shape_in=list(shape_in),
                     ms_per_image_mean=1e3 * float(lat.mean()), ms_per_image_p95=1e3 * float(np.percentile(lat, 95)),
                     ms_dpu_only=1e3 * dpu_only, power=p)


def stage_mlp(B, meta, emb, mlp, n_img, pw, y):
    res = {}
    for name in meta["pipelines"]:
        ch, bits = B[f"{name}_ch"], B[f"{name}_bits"]
        lo, hi = B[f"{name}_lo"], B[f"{name}_hi"]
        Pm = dict(W1=B[f"{name}_W1"], B1=B[f"{name}_B1"], W2=B[f"{name}_W2"], B2=B[f"{name}_B2"], MQ=B[f"{name}_MQ"],
                  S=int(meta["pipelines"][name]["S"]), acc_bits=int(meta["acc_bits"]), K=len(ch))
        t = time.perf_counter()
        mlp.load(Pm["W1"], Pm["B1"], Pm["W2"], Pm["B2"], Pm["MQ"], Pm["S"])
        t_load = time.perf_counter() - t
        X = codes(emb, lo, hi, ch, bits)
        ref_c, ref_out, _ = MI.infer(Pm, X)
        cls = np.zeros(n_img, np.int64)
        bad = 0
        lat = np.zeros(n_img)

        def loop():
            nonlocal bad
            for i in range(n_img):
                t0 = time.perf_counter()
                c, lg = mlp.infer(X[i])
                lat[i] = time.perf_counter() - t0
                cls[i] = c
                bad += int(c != ref_c[i] or lg != [int(v) for v in ref_out[i]])

        _, p = pw.measure(loop)
        t = time.perf_counter()
        for i in range(n_img):
            MI.infer(Pm, X[i:i + 1])
        arm = (time.perf_counter() - t) / n_img
        gold = B[f"{name}_golden_codes"][:n_img]
        res[name] = dict(K=len(ch), mismatches_vs_golden_model=bad, bit_exact=bad == 0,
                         codes_equal_to_bundle_frac=float((X == gold).all(1).mean()),
                         class_equal_to_bundle_frac=float((cls == B[f"{name}_golden_class"][:n_img]).mean()),
                         f1_board=macro_f1(y, cls), f1_bundle_int=meta["pipelines"][name]["f1_int"],
                         us_per_image_core_incl_axi=1e6 * float(lat.mean()), us_per_image_arm_numpy=1e6 * arm,
                         core_cycles_per_image=len(ch) * 32 + 32 * 3, load_ms=1e3 * t_load, power=p)
        print(f"MLP {name}: {'BIT-EXACT' if bad == 0 else str(bad) + ' MISMATCHES'}; F1 {res[name]['f1_board']:.4f}; "
              f"{res[name]['us_per_image_core_incl_axi']:.0f} us/image core vs {1e6 * arm:.0f} us numpy", flush=True)
    return res


def stage_dmm(B, meta, dmm, P, xf, clk_mhz, pw):
    d = meta["dmm"]
    n, K, check, steps, R = d["n"], d["K"], d["check"], d["steps"], d["restarts"]
    G = d["schedules"][str(P)]["G"]
    slot = B[f"sch{P}_slot"]
    prm_vals = B[f"dmm_xf{xf}_prm"]
    t = time.perf_counter()
    dmm.load(n, G, B[f"sch{P}_words"], B[f"sch{P}_D"], prm_vals, check, check)
    t_load = time.perf_counter() - t
    trace = B[f"dmm_xf{xf}_v_trace"]
    Q, c = B["dmm_Q"], float(B["dmm_c"])
    bad_chunks, cycles, wall, best_e, best_x = 0, [], [], np.inf, None

    def loop():
        nonlocal bad_chunks, best_e, best_x
        for r in range(R):
            xs0, xl0 = B[f"dmm_xf{xf}_xs0"][r], B[f"dmm_xf{xf}_xl0"][r]
            dmm.set_state(B[f"dmm_xf{xf}_v0"][r], np.where(slot >= 0, xs0[np.maximum(slot, 0)], 0),
                          np.where(slot >= 0, xl0[np.maximum(slot, 0)], 0))
            for ch in range(steps // check):
                t0 = time.perf_counter()
                dmm.run()
                wall.append(time.perf_counter() - t0)
                st = dmm.status()
                if st["cycles"] is not None:
                    cycles.append(st["cycles"])
                v = dmm.read_v()
                bad_chunks += int(not np.array_equal(v, trace[r, ch]))
                x = khot(v, K)
                e = float(x @ Q @ x + c)
                if e < best_e:
                    best_e, best_x = e, x

    _, p = pw.measure(loop)
    # ARM baseline: the same integer model in numpy, one chunk
    prm = dict(zip(("ALPHA", "BETA", "ZETA", "GAMMA", "DELTA", "DVMAX", "EPS", "KMAX"), [int(x) for x in prm_vals]))
    prm.update(XF=xf, ONE_XL=1 << xf, XL_MAX=(1 << (10 + xf)) - 1)
    words = B[f"sch{P}_words"]
    cl = clauses_from_words(words, slot, P)
    st = dict(v=B[f"dmm_xf{xf}_v0"][0], xs=B[f"dmm_xf{xf}_xs0"][0], xl=B[f"dmm_xf{xf}_xl0"][0])
    t = time.perf_counter()
    DI.run(cl, prm, n, check, st, check)
    arm_step = (time.perf_counter() - t) / check
    cyc_step = float(np.mean(cycles)) / check if cycles else None
    gold_e = d["golden"][str(xf)]["best_energy"]
    out = dict(P=P, xf=xf, G=G, n=n, clauses=d["M"], restarts=R, steps_per_restart=steps, check=check,
               chunks_not_bit_exact=bad_chunks, bit_exact=bad_chunks == 0,
               best_energy=best_e, golden_best_energy=gold_e, mask_equal_golden=bool(abs(best_e - gold_e) < 1e-9),
               cycles_per_step=cyc_step, predicted_cycles_per_step=d["schedules"][str(P)]["cycles_per_step"],
               us_per_step_core=(cyc_step / clk_mhz) if cyc_step else None,
               us_per_step_incl_host=1e6 * float(np.mean(wall)) / check, us_per_step_arm_numpy=1e6 * arm_step,
               load_ms=1e3 * t_load, power=p)
    if cyc_step:
        out["speedup_core_vs_arm"] = out["us_per_step_arm_numpy"] / out["us_per_step_core"]
    print(f"DMM P={P} Q10.{xf}: {'BIT-EXACT' if bad_chunks == 0 else str(bad_chunks) + ' chunks differ'}; "
          f"best energy {best_e:.4f} (golden {gold_e:.4f}); "
          f"{out['us_per_step_core'] or float('nan'):.2f} us/step core, {out['us_per_step_arm_numpy']:.0f} us/step ARM", flush=True)
    return out


def clauses_from_words(words, slot, P):
    """Clause arrays (in original clause order) back from the slot words, for the ARM baseline run."""
    m = slot >= 0
    w = np.array([int(x) for x in words[m]], dtype=object)
    order = np.argsort(slot[m])
    w = w[order]
    dec = {1: 1, 3: -1, 0: 0}
    a = np.array([int(x) & 0xFFFF for x in w], np.int64)
    b = np.array([(int(x) >> 16) & 0xFFFF for x in w], np.int64)
    qa = np.array([dec[(int(x) >> 32) & 3] for x in w], np.int64)
    qb = np.array([dec[(int(x) >> 34) & 3] for x in w], np.int64)
    wh = np.array([(int(x) >> 36) & 0xFFFF for x in w], np.int64)
    return dict(va=a, vb=b, qa=qa, qb=qb, WH=wh)


def read_build_info(path):
    info = {}
    if path and os.path.exists(path):
        for line in open(path):
            k, _, v = line.strip().partition(" ")
            info[k] = v
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="board_bundle.npz")
    ap.add_argument("--overlay", default="memcomp.bit")
    ap.add_argument("--build-info", default=None, help="build_info.txt of the overlay (default: next to it)")
    ap.add_argument("--dpu-bit", default="dpu.bit")
    ap.add_argument("--xmodel", default="memcomp_r18.xmodel")
    ap.add_argument("--P", type=int, default=None, help="DMM lanes of the overlay (default: from build_info.txt)")
    ap.add_argument("--xf", type=int, default=None, help="x_l fraction bits of the overlay (default: build_info.txt)")
    ap.add_argument("--clock-mhz", type=float, default=None)
    ap.add_argument("--n-images", type=int, default=None)
    ap.add_argument("--skip-dpu", action="store_true", help="use the bundle's INT8-simulated embeddings")
    ap.add_argument("--emulate", action="store_true", help="no board: golden models instead of the cores")
    ap.add_argument("--out", default="board_results")
    a = ap.parse_args()
    t_start = time.time()
    z = np.load(a.bundle, allow_pickle=True)
    B = {k: z[k] for k in z.files}
    meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.bundle)), "bundle_info.json")))
    bi = read_build_info(a.build_info or os.path.join(os.path.dirname(os.path.abspath(a.overlay)), "build_info.txt"))
    gen = dict(zip(*[iter(bi.get("dmm_generics", "").split())] * 2)) if bi.get("dmm_generics") else {}
    P = a.P or int(gen.get("P", 32))
    xf = a.xf or int(gen.get("XF", 22))
    clk = a.clock_mhz or float(bi.get("pl_clk_mhz", 100))
    y = B["test_y"]
    n_img = min(a.n_images or len(y), len(y))
    y = y[:n_img]
    os.makedirs(a.out, exist_ok=True)
    res = dict(host=platform.node(), machine=platform.machine(), emulate=a.emulate, P=P, xf=xf, pl_clock_mhz=clk,
               n_images=n_img, bundle=meta, build_info=bi)
    pw = Power(not a.emulate)
    res["power_idle"] = pw.idle()

    # 1. CNN
    if a.emulate or a.skip_dpu:
        key = "test_emb_int8sim" if "test_emb_int8sim" in B else "test_emb_fp32"
        emb = B[key][:n_img]
        res["cnn"] = dict(source=key)
    else:
        emb, res["cnn"] = run_dpu(a, B, n_img, pw)
        print(f"DPU: {res['cnn']['ms_per_image_mean']:.2f} ms/image incl. host, {res['cnn']['ms_dpu_only']:.2f} ms DPU only", flush=True)
    if "test_emb_int8sim" in B:
        ref = B["test_emb_int8sim"][:n_img]
        res["cnn"]["vs_int8sim_rel_rmse"] = float(np.sqrt(((emb - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-12))
    np.save(os.path.join(a.out, "embeddings_board.npy"), emb)

    # 2. our overlay
    if a.emulate:
        from_words = clauses_from_words(B[f"sch{P}_words"], B[f"sch{P}_slot"], P)
        prm_vals = [int(x) for x in B[f"dmm_xf{xf}_prm"]]
        prm = dict(zip(DmmCore.PRM, prm_vals))
        prm.update(XF=xf, ONE_XL=1 << xf, XL_MAX=(1 << (10 + xf)) - 1)
        dmm, mlp = EmuDmm(P, B[f"sch{P}_slot"], from_words, prm), EmuMlp()
    else:
        from pynq import Overlay
        ov = Overlay(a.overlay)
        ips = ov.ip_dict
        base = lambda name, dflt: next((v["phys_addr"] for k, v in ips.items() if name in k), dflt)  # noqa: E731
        dmm = DmmCore(MmioBus(base("dmm", 0xA0000000)), P)
        mlp = MlpCore(MmioBus(base("mlp", 0xA0010000)))

    # 3. MLP core
    res["mlp"] = stage_mlp(B, meta, emb, mlp, n_img, pw, y)
    # 4. DMM core
    if str(P) not in meta["dmm"]["schedules"] or str(xf) not in meta["dmm"]["golden"]:
        raise SystemExit(f"bundle has no schedule for P={P} or golden run for x_l Q10.{xf}: re-export with --P {P} --xf {xf}")
    res["dmm"] = stage_dmm(B, meta, dmm, P, xf, clk, pw)
    res["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(res, open(os.path.join(a.out, "board_results.json"), "w"), indent=1, default=float)
    write_report(res, os.path.join(a.out, "board_report.md"))
    print(f"-> {a.out}/board_results.json, board_report.md")


def write_report(r, path):
    L = [f"# Board run ({'EMULATED, no hardware' if r['emulate'] else r['host']})", "",
         f"DMM overlay P = {r['P']}, x_l Q10.{r['xf']}, PL clock {r['pl_clock_mhz']} MHz; {r['n_images']} test images.", ""]
    c = r["cnn"]
    L += ["## CNN", f"- source: {c['source']}"]
    if "ms_per_image_mean" in c:
        L += [f"- {c['ms_per_image_mean']:.2f} ms/image incl. host pre/post (p95 {c['ms_per_image_p95']:.2f}), DPU only {c['ms_dpu_only']:.2f} ms"]
    if "vs_int8sim_rel_rmse" in c:
        L += [f"- embedding vs Vitis AI INT8 simulation: relative RMSE {c['vs_int8sim_rel_rmse']:.4f}"]
    L += ["", "## MLP core", "| pipeline | K | bit-exact | F1 board | F1 bundle (int) | codes = bundle | us/image core+AXI | us/image ARM numpy |",
          "|---|---|---|---|---|---|---|---|"]
    for k, m in r["mlp"].items():
        L.append(f"| {k} | {m['K']} | {m['bit_exact']} ({m['mismatches_vs_golden_model']} mism.) | {m['f1_board']:.4f} | "
                 f"{m['f1_bundle_int']:.4f} | {100 * m['codes_equal_to_bundle_frac']:.1f}% | {m['us_per_image_core_incl_axi']:.0f} | "
                 f"{m['us_per_image_arm_numpy']:.0f} |")
    d = r["dmm"]
    fmt = lambda x, f: (f % x) if isinstance(x, (int, float)) and x is not None else "-"  # noqa: E731
    L += ["", "## DMM core", f"- instance: n = {d['n']}, {d['clauses']} clauses, P = {d['P']}, G = {d['G']} groups",
          f"- bit-exact vs integer model: {d['bit_exact']} ({d['chunks_not_bit_exact']} of {d['restarts'] * d['steps_per_restart'] // d['check']} chunks differ)",
          f"- best QUBO energy {d['best_energy']:.4f} (golden {d['golden_best_energy']:.4f}), same mask: {d['mask_equal_golden']}",
          f"- cycles/step {fmt(d['cycles_per_step'], '%.0f')} (predicted {d['predicted_cycles_per_step']}), "
          f"{fmt(d['us_per_step_core'], '%.2f')} us/step core, {d['us_per_step_incl_host']:.1f} us/step incl. host, "
          f"{d['us_per_step_arm_numpy']:.0f} us/step ARM numpy"
          + (f", speed-up {d['speedup_core_vs_arm']:.0f}x" if d.get("speedup_core_vs_arm") else "")]
    L += ["", "## Power (mean of the PMBus rails, W)"]
    if "total_W" in r.get("power_idle", {}):
        L.append(f"- idle {r['power_idle']['total_W']:.3f}")
        for name, blk in (("DPU", r["cnn"].get("power")), ("DMM", d["power"])):
            if blk and "total_W" in blk:
                L.append(f"- {name} stage {blk['total_W']:.3f} (+{blk['total_W'] - r['power_idle']['total_W']:.3f} over idle)")
        for k, m in r["mlp"].items():
            if "total_W" in m["power"]:
                L.append(f"- MLP {k} {m['power']['total_W']:.3f}")
    else:
        L.append("- not measured")
    L += ["", f"Run time {r['minutes']} min."]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
