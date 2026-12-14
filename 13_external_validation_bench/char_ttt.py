#!/usr/bin/env python3
"""
W1, part 2: time-to-target (TTT) on the standard hard families (3D spin glass, SK, weighted MAX-2-SAT).

Gate 1 asked for 1% of the best known energy on 95% of instances. A characterisation study instead shows, for
targets of 1%, 2% and 5%, how the probability of reaching the target grows with time, per solver:
  sa        simulated annealing (week 3), independent runs at --sa-sweeps budgets
  tabu      tabu search (week 3 rules), one long run, best-so-far recorded at n x --tabu-mult iterations
  dmm       the float DMM with the variant chosen per family on training seeds in weeks 13-15
            (dmm_final/choice.json if present), best-so-far at --checkpoints steps
  dmm_int   the bit-exact integer model of the FPGA core, same variant (kick -> 64 host restarts),
            host reads v every 50 steps (as on the board)
  dmm_hw_*  PROJECTED FPGA time of dmm_int: steps x cycles/step (dmm_par_host.cycles_per_step, the same formula
            that matched the cocotb cycle counts) / clock, for the built overlays: KV260 P=32 at 71.43 MHz
            (NMAX 256, GMAX 2048) and ZCU104 P=64 at 75 MHz (NMAX 512, GMAX 1024); instances that do not fit are
            skipped. Host readout time is NOT included. These are projections to be replaced by board measurements.
CPU solvers are the project's NumPy implementations on one core (not tuned C), so CPU times are upper bounds;
the report says so. Steps/sweeps/iterations are recorded too, so the comparison can be redone in operation counts.
Reference energy = best of week-6 references and every run here.

Usage (the repository root):  python 13_external_validation_bench/char_ttt.py --jobs 14
Writes characterisation/ttt.csv, ttt_report.md, ttt_<family>.png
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
from bench_instances import FAMILIES
from dmm_core import bench_setup, dmm_run, reference
from qubo import energy, to_ising, to_max2sat
from solvers import _sym, solve_sa

DEFAULT_CHOICE = dict(sg3d_6="kick", sg3d_8="r64", sg3d_10="kick_noLTM", sk_128="kick_noLTM",
                      max2sat_200="r64_noLTM", max2sat_400="r64_noLTM")
VARIANTS = {"r1": (1, True, False), "r1_noLTM": (1, False, False), "r64": (64, True, False),
            "r64_noLTM": (64, False, False), "kick": (1, True, True), "kick_noLTM": (1, False, True)}
BOARDS = {"kv260": dict(P=32, NMAX=256, GMAX=2048, mhz=71.43), "zcu104": dict(P=64, NMAX=512, GMAX=1024, mhz=75.0)}
CHECK = 50


def tabu_anytime(Q, c, iters, cps, tenure=None, seed=0):
    """Week-3 tabu (one restart), best-so-far at the iteration checkpoints, with wall time."""
    rng = np.random.default_rng(seed)
    W, d = _sym(Q)
    n = len(d)
    tenure = tenure or max(5, n // 20)
    x = rng.integers(0, 2, n).astype(np.float64)
    g = W @ x
    e = energy(Q, c, x)
    best = e
    tabu_until = np.zeros(n, int)
    out, cps, t0 = [], sorted(cps), time.perf_counter()
    for it in range(1, iters + 1):
        delta = (1 - 2 * x) * (d + g)
        allowed = (tabu_until <= it) | (e + delta < best - 1e-12)
        dm = np.where(allowed, delta, np.inf)
        u = int(np.argmin(dm))
        if np.isfinite(dm[u]):
            s = 1 - 2 * x[u]
            x[u] += s
            g += s * W[:, u]
            e += delta[u]
            tabu_until[u] = it + tenure
            best = min(best, e)
        if it in cps:
            out.append((it, best, time.perf_counter() - t0))
    return out


def dmm_int_anytime(Q, c, sat, p, steps, restarts, cps, seed, xf=22):
    prm = DI.quantise_params(p, xf=xf)
    cl = DI.encode(sat)
    n, M = Q.shape[0], len(cl["WH"])
    rng = np.random.default_rng(seed)
    per = max(CHECK, steps // restarts)
    best, out, t_all, cps = np.inf, [], 0, sorted(cps)
    t0 = time.perf_counter()
    for _ in range(restarts):
        st = DI.init_state(n, M, rng, prm)
        for _ in range(per // CHECK):
            st, _, _, _ = DI.run(cl, prm, n, CHECK, st, CHECK)
            t_all += CHECK
            best = min(best, energy(Q, c, (st["v"] > 0).astype(float)))
            if t_all in cps:
                out.append((t_all, best, time.perf_counter() - t0))
    return out


def hw_seconds(sat, n):
    """Projected seconds per DMM step on each built overlay (None if the instance does not fit)."""
    import dmm_par_host as H
    cl = DI.encode(sat)
    res = {}
    for b, cfg in BOARDS.items():
        if n > cfg["NMAX"]:
            res[b] = None
            continue
        G = H.schedule(cl, cfg["P"])["G"]
        if G > cfg["GMAX"]:
            res[b] = None
            continue
        cyc = ((CHECK - 1) * H.cycles_per_step(n, G, cfg["P"]) + H.cycles_per_step(n, G, cfg["P"], check=True)) / CHECK
        res[b] = dict(sec_per_step=cyc / (cfg["mhz"] * 1e6), G=int(G), cycles_per_step=float(cyc))
    return res


def one(job):
    fam, seed, solver, a_d = job
    a = argparse.Namespace(**a_d)
    Q, c = FAMILIES[fam](seed)
    n = Q.shape[0]
    rows = []
    base = dict(family=fam, seed=seed, solver=solver, n=n)
    if solver == "sa":
        for sw in a.sa_sweeps:
            t = time.perf_counter()
            e = energy(Q, c, solve_sa(Q, c, sweeps=sw, restarts=1, seed=seed + 7))
            rows.append(dict(base, budget=sw, unit="sweeps", energy=e, seconds=time.perf_counter() - t))
    elif solver == "tabu":
        cps = [m * n for m in a.tabu_mult]
        for it, e, s in tabu_anytime(Q, c, max(cps), cps, seed=seed + 7):
            rows.append(dict(base, budget=it, unit="iterations", energy=e, seconds=s))
    else:
        _, refs, params_for = bench_setup(a.bench)
        var = a.choice.get(fam, "r64")
        R, ltm, kick = VARIANTS[var]
        p = dict(params_for(fam))
        if not ltm:
            p["alpha"] = 0.0
        sat = to_max2sat(*to_ising(Q, c))
        if solver == "dmm":
            t = time.perf_counter()
            r = dmm_run(Q, c, sat, p, max(a.checkpoints), seed, restarts=R, checkpoints=a.checkpoints,
                        kick=dict(stall_checks=500, frac=0.1) if kick else None)
            sps = (time.perf_counter() - t) / max(a.checkpoints)
            for k in sorted(r["at"]):
                rows.append(dict(base, variant=var, budget=k, unit="steps", energy=r["at"][k], seconds=k * sps))
        else:
            hw = hw_seconds(sat, n)
            for k, e, s in dmm_int_anytime(Q, c, sat, p, max(a.checkpoints), 64 if kick else R, a.checkpoints, seed):
                rows.append(dict(base, variant=var, budget=k, unit="steps", energy=e, seconds=s))
                for b, h in hw.items():
                    if h:
                        rows.append(dict(base, solver=f"dmm_hw_{b}", variant=var, budget=k, unit="steps", energy=e,
                                         seconds=k * h["sec_per_step"], G=h["G"], cycles_per_step=h["cycles_per_step"],
                                         projected=True))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", default=list(DEFAULT_CHOICE))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[1000, 2500, 5000, 10000, 20000, 40000, 80000, 160000, 320000])
    ap.add_argument("--sa-sweeps", type=int, nargs="+", default=[100, 400, 1600, 6400])
    ap.add_argument("--tabu-mult", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100, 200, 500])
    ap.add_argument("--solvers", nargs="+", default=["sa", "tabu", "dmm", "dmm_int"])
    ap.add_argument("--bench", default="dmm_benchmark")
    ap.add_argument("--choice", default="dmm_final/choice.json")
    ap.add_argument("--out", default="characterisation")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    choice = dict(DEFAULT_CHOICE)
    if os.path.exists(a.choice):
        choice.update(json.load(open(a.choice)))
    print("DMM variant per family:", {f: choice.get(f) for f in a.families}, flush=True)
    d = dict(vars(a), choice=choice)
    path = os.path.join(a.out, "ttt.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["family", "seed", "solver"])
    have = set(zip(old.family, old.seed, old.solver))
    jobs = [(f, s, sv, d) for f in a.families for s in range(a.seeds) for sv in a.solvers if (f, s, sv) not in have]
    cost = dict(sg3d_10=8, max2sat_400=4, sg3d_8=3, sk_128=2)
    jobs.sort(key=lambda j: -(cost.get(j[0], 1) * (3 if j[2].startswith("dmm") else 1)))
    rows = old.to_dict("records")
    print(f"{len(jobs)} runs on {a.jobs} processes", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for k, r in enumerate(ex.map(one, jobs)):
            rows += r
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"  {k + 1}/{len(jobs)} {r[0]['family']} seed {r[0]['seed']} {r[0]['solver']} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows)
    report(df, a)


def report(df, a):
    _, refs, _ = bench_setup(a.bench)
    ref = {}
    for (f, s), g in df.groupby(["family", "seed"]):
        r = refs.get((f, s))
        if r is None:
            Q, c = FAMILIES[f](s)
            r = reference(f, s, Q, c, refs)
        ref[(f, s)] = min(float(r), g.energy.min())
    df["ref"] = [ref[(f, s)] for f, s in zip(df.family, df.seed)]
    df["gap"] = (df.energy - df.ref) / df.ref.abs()
    df.to_csv(os.path.join(a.out, "ttt.csv"), index=False)
    L = ["# Time-to-target on the standard families (W1 characterisation)", "",
         "Per instance, TTT = the first recorded budget whose best energy is within the target of the reference "
         "(best known). Cells: median TTT over instances in seconds (share of instances that reached the target at "
         "the largest budget). CPU solvers: NumPy on one core, upper bounds. dmm_hw_*: PROJECTED from the cycle count "
         "at the built clock, excluding host readout; replace with board measurements.", ""]
    solvers = [s for s in ["sa", "tabu", "dmm", "dmm_int", "dmm_hw_kv260", "dmm_hw_zcu104"] if s in set(df.solver)]
    for tgt in (0.01, 0.02, 0.05):
        L += [f"## Target {tgt:.0%}", "", "| Family | " + " | ".join(solvers) + " |", "|---|" + "---|" * len(solvers)]
        for f, g in df.groupby("family"):
            cells = []
            for sv in solvers:
                h = g[g.solver == sv]
                if h.empty:
                    cells.append("-")
                    continue
                tt = []
                for s, k in h.groupby("seed"):
                    hit = k[k.gap <= tgt + 1e-12].sort_values("seconds")
                    tt.append(hit.seconds.iloc[0] if len(hit) else np.inf)
                tt = np.array(tt)
                ok = np.isfinite(tt).mean()
                med = np.median(tt)
                cells.append(f"{med:.3g} s ({ok:.0%})" if np.isfinite(med) else f"- ({ok:.0%})")
            L.append(f"| {f} | " + " | ".join(cells) + " |")
        L.append("")
    hw = df[df.solver.str.startswith("dmm_hw")].groupby(["family", "solver"])[["G", "cycles_per_step"]].first()
    if len(hw):
        L += ["## FPGA schedule of each instance (projection inputs)", "", "| Family | Overlay | Groups G | Cycles per step (avg, check every 50) |",
              "|---|---|---|---|"]
        for (f, sv), r in hw.iterrows():
            L.append(f"| {f} | {sv[7:]} | {int(r.G)} | {r.cycles_per_step:.0f} |")
        L.append("")
    open(os.path.join(a.out, "ttt_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for f, g in df.groupby("family"):
            fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
            for j, tgt in enumerate((0.01, 0.02, 0.05)):
                for sv in solvers:
                    h = g[g.solver == sv]
                    if h.empty:
                        continue
                    ts = np.sort(h.seconds.unique())
                    prob = [np.mean([(k[k.seconds <= t + 1e-12].gap <= tgt + 1e-12).any() for _, k in h.groupby("seed")]) for t in ts]
                    ax[j].step(ts, prob, where="post", label=sv, ls="--" if sv.startswith("dmm_hw") else "-")
                ax[j].set_xscale("log")
                ax[j].set_title(f"{f}: P(gap <= {tgt:.0%})", fontsize=9)
                ax[j].set_xlabel("seconds (dashed = projected FPGA)")
            ax[0].set_ylabel("share of instances")
            ax[-1].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, f"ttt_{f}.png"), dpi=130)
            plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("figures skipped:", e)


if __name__ == "__main__":
    main()
