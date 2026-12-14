#!/usr/bin/env python3
"""
W2 (part done before the boards arrive): latency, throughput, power and energy of the pipeline's parts on the
GPU workstation's x86 CPU and GPU, with one fixed protocol that will be repeated on the board's ARM cores.

Parts (ResNet-18, seed 0, outer fold 0 hold-out model; the same pipeline as the board bundle):
  cnn      ResNet-18 backbone + head: CPU 1 thread and all threads (fp32), GPU fp32 and fp16, batch 1 and 32
  mlp      integer K -> 32 -> 3 MLP (mlp_int golden model, NumPy), batch 1 and the whole test fold
  select   re-selection of the pool-64, K = 8 QUBO (the board DMM instance): tabu, greedy, DMM float and the
           integer DMM model (10,000 steps, 4 restarts, readout every 50 steps), one CPU core
Protocol: --warmup runs, then repeated runs for at least --seconds; latency per item = median and p99.
Power, sampled in a background thread every 0.1 s:
  CPU  RAPL package energy (/sys/class/powercap/intel-rapl:*/energy_uj; often needs read permission, see the guide)
  GPU  nvidia-smi power.draw
Idle power is measured for --idle seconds first; energy per item is reported as (average - idle) x time / items
('active') and as average x time / items ('total'). Missing sensors are reported as such, never estimated.

Usage (the repository root):  python 13_external_validation_bench/bench_x86_gpu.py
Writes bench/bench_x86_gpu.json and bench/bench_report.md
"""
import argparse
import glob
import json
import os
import platform
import subprocess
import threading
import time

import numpy as np

import _paths  # noqa: F401


class Power:
    """Average CPU (RAPL) and GPU (nvidia-smi) power over a code block."""

    def __init__(self, interval=0.1):
        self.interval = interval
        self.rapl = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:[0-9]")):
            f = os.path.join(d, "energy_uj")
            try:
                int(open(f).read())
                mx = int(open(os.path.join(d, "max_energy_range_uj")).read())
                self.rapl.append((f, mx))
            except (OSError, ValueError):
                pass
        self.has_gpu = False
        try:
            subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True,
                           check=True, timeout=10)
            self.has_gpu = True
        except Exception:  # noqa: BLE001
            pass

    def _rapl(self):
        return [int(open(f).read()) for f, _ in self.rapl]

    def _gpu(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5).stdout.split()
        return sum(float(x) for x in out if x.replace(".", "", 1).isdigit())

    def measure(self, fn):
        """Run fn(); return (result, dict(seconds, cpu_w, gpu_w))."""
        samples, stop = [], threading.Event()

        def poll():
            while not stop.is_set():
                try:
                    samples.append(self._gpu())
                except Exception:  # noqa: BLE001
                    pass
                stop.wait(self.interval)
        th = threading.Thread(target=poll, daemon=True) if self.has_gpu else None
        e0 = self._rapl() if self.rapl else None
        if th:
            th.start()
        t = time.perf_counter()
        res = fn()
        sec = time.perf_counter() - t
        e1 = self._rapl() if self.rapl else None
        stop.set()
        if th:
            th.join()
        cpu_w = None
        if e0 is not None:
            dj = sum(((b - a) % mx) for a, b, (_, mx) in zip(e0, e1, self.rapl)) / 1e6
            cpu_w = dj / sec
        gpu_w = float(np.mean(samples)) if samples else None
        return res, dict(seconds=sec, cpu_w=cpu_w, gpu_w=gpu_w)


def timed_loop(fn, warmup, seconds, min_iter=20, sync=None):
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    lat = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end or len(lat) < min_iter:
        t = time.perf_counter()
        fn()
        if sync:
            sync()
        lat.append(time.perf_counter() - t)
    return np.array(lat)


def summarise(name, lat, items_per_call, pw, idle, extra=None):
    total = lat.sum()
    n_items = len(lat) * items_per_call
    r = dict(name=name, calls=len(lat), items=n_items, ms_per_call_median=1e3 * np.median(lat),
             ms_per_call_p99=1e3 * np.percentile(lat, 99), ms_per_item=1e3 * total / n_items,
             items_per_s=n_items / total)
    for k in ("cpu_w", "gpu_w"):
        if pw.get(k) is not None:
            r[k] = pw[k]
            r[k.replace("_w", "_idle_w")] = idle.get(k)
            r[k.replace("_w", "_mj_per_item_total")] = 1e3 * pw[k] * pw["seconds"] / n_items
            if idle.get(k) is not None:
                r[k.replace("_w", "_mj_per_item_active")] = 1e3 * max(pw[k] - idle[k], 0) * pw["seconds"] / n_items
    if extra:
        r.update(extra)
    print(f"  {name}: {r['ms_per_item']:.3f} ms/item, median call {r['ms_per_call_median']:.3f} ms"
          + (f", CPU {r['cpu_w']:.1f} W" if 'cpu_w' in r else "") + (f", GPU {r['gpu_w']:.1f} W" if 'gpu_w' in r else ""), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs_holdout/resnet18/seed0/outer0")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", default="audit_out_v2/split_manifest.csv")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--idle", type=float, default=10.0)
    ap.add_argument("--dmm-steps", type=int, default=10000)
    ap.add_argument("--dmm-params", default="dmm_tuning/best_params.json")
    ap.add_argument("--parts", nargs="+", default=["cnn", "mlp", "select"])
    ap.add_argument("--out", default="bench")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    import torch.nn.functional as F
    pw = Power()
    info = dict(cpu=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()),
                cores=os.cpu_count(), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                rapl_domains=len(pw.rapl), gpu=None)
    if pw.has_gpu:
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True,
                                     text=True).stdout.strip()
    print(json.dumps(info), flush=True)
    if not pw.rapl:
        print("  RAPL not readable: CPU energy will be missing (see the guide for the one-line permission fix)", flush=True)
    print(f"Idle power ({a.idle:.0f} s)...", flush=True)
    _, idle = pw.measure(lambda: time.sleep(a.idle))
    results = dict(info=info, idle=idle, parts=[])
    R = results["parts"]
    tnum = torch.get_num_threads()

    if "cnn" in a.parts:
        import train_cnn as T
        from common import load_cache, load_manifest
        ck = torch.load(os.path.join(a.model, "model.pt"), map_location="cpu", weights_only=False)
        man, _ = load_manifest(a.manifest)
        imgs = load_cache(a.cache, man)[:64]
        x = torch.from_numpy(np.asarray(imgs, np.float32))[:, None]
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - ck["mean"]) / (ck["std"] + 1e-6)).expand(-1, 3, -1, -1).contiguous()
        net = T.Net(ck["arch"], False)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        cfgs = [("cpu", 1, 1, "fp32"), ("cpu", tnum, 1, "fp32"), ("cpu", tnum, 32, "fp32")]
        if torch.cuda.is_available():
            cfgs += [("cuda", tnum, b, p) for b in (1, 32) for p in ("fp32", "fp16")]
        for dev, th, bs, prec in cfgs:
            torch.set_num_threads(th)
            m = net.to(dev)
            xb = x[:bs].to(dev)
            sync = torch.cuda.synchronize if dev == "cuda" else None

            def run(m=m, xb=xb, dev=dev, prec=prec):
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(prec == "fp16")):
                    m(xb)
            secs = a.seconds if dev == "cuda" or bs == 1 else max(a.seconds, 10)
            lat, p = pw.measure(lambda: timed_loop(run, a.warmup if dev == "cuda" else 5, secs, sync=sync))
            R.append(summarise(f"cnn {dev} {prec} batch {bs} threads {th if dev == 'cpu' else '-'}", lat, bs, p, idle,
                               dict(part="cnn", device=dev, precision=prec, batch=bs, threads=th)))
        torch.set_num_threads(tnum)
        net.to("cpu")

    if "mlp" in a.parts or "select" in a.parts:
        torch.set_num_threads(1)
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)                       # NumPy/BLAS on one core, like one ARM core on the board
        import dmm_int as DI  # noqa: F401
        import mlp_int as MI
        from mp_select import Fold, decode, solve
        from run_selection import features
        from selection_hw import BITS, NB, dmm_float, dmm_integer, dmm_params, dynamics_sat
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        fold = Fold(os.path.join(a.model, "sel_embeddings.npz"), "resnet18", 64)
        Q, c, _ = fold.qubo(BITS, 8, tau=0.3, l3=0.3)
        if "mlp" in a.parts:
            ch, b, _, _ = decode(solve(Q, c, NB, "tabu", 8, seed=0), NB, BITS, fold.pool)
            Xtr = features(fold.tr["emb"], ch, b, fold.lo_t, fold.hi_t)
            sc = StandardScaler().fit(Xtr)
            mlp = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=1000, random_state=0).fit(sc.transform(Xtr), fold.tr["y"])
            P = MI.build(mlp, sc, ch, b, fold.lo_t, fold.hi_t, fold.tr["emb"], 24)
            X = MI.codes(fold.te["emb"], ch, b, fold.lo_t, fold.hi_t)
            for bs in (1, len(X)):
                lat, p = pw.measure(lambda bs=bs: timed_loop(lambda: MI.infer(P, X[:bs]), 20, a.seconds))
                R.append(summarise(f"mlp integer numpy batch {bs}", lat, bs, p, idle, dict(part="mlp", batch=bs)))
        if "select" in a.parts:
            prm = dmm_params(a.dmm_params)
            sat = dynamics_sat(fold, 8, prm, 0.3, 0.3)
            R0 = fold.R(BITS)
            runs = {"tabu": lambda: solve(Q, c, NB, "tabu", 8, seed=0),
                    "greedy": lambda: solve(Q, c, NB, "greedy", 8, R=R0, seed=0),
                    "dmm_float": lambda: dmm_float(Q, c, sat, prm, 8, a.dmm_steps, 4, 50, 0),
                    "dmm_int": lambda: dmm_integer(Q, c, sat, prm, 8, a.dmm_steps, 4, 50, 0)}
            for name, fn in runs.items():
                lat, p = pw.measure(lambda fn=fn: timed_loop(fn, 1, a.seconds if name in ("tabu", "greedy") else 0, min_iter=3 if name in ("tabu", "greedy") else 1))
                R.append(summarise(f"select pool64 K8 {name}", lat, 1, p, idle,
                                   dict(part="select", solver=name, n=int(Q.shape[0]), clauses=int(len(sat[2])),
                                        dmm_steps=a.dmm_steps if name.startswith("dmm") else None)))
    json.dump(results, open(os.path.join(a.out, "bench_x86_gpu.json"), "w"), indent=1, default=float)
    L = ["# x86 CPU and GPU baselines (GPU workstation)", "", f"- CPU: {info['cpu']} ({info['cores']} threads); GPU: {info['gpu']}",
         f"- Idle: CPU {idle.get('cpu_w') or float('nan'):.1f} W (RAPL, package), GPU {idle.get('gpu_w') or float('nan'):.1f} W",
         "- Energy 'active' = (average - idle) power x time / items; 'total' = average power x time / items.", "",
         "| Part | ms per item | median call (ms) | p99 call (ms) | items/s | CPU W | GPU W | mJ/item active (CPU+GPU) | mJ/item total |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in R:
        act = sum(r.get(k, 0) or 0 for k in ("cpu_mj_per_item_active", "gpu_mj_per_item_active"))
        tot = sum(r.get(k, 0) or 0 for k in ("cpu_mj_per_item_total", "gpu_mj_per_item_total"))
        has = any(k in r for k in ("cpu_w", "gpu_w"))
        L.append(f"| {r['name']} | {r['ms_per_item']:.3f} | {r['ms_per_call_median']:.3f} | {r['ms_per_call_p99']:.3f} | {r['items_per_s']:.1f} | "
                 f"{r.get('cpu_w', float('nan')):.1f} | {r.get('gpu_w', float('nan')):.1f} | {act:.3g} | {tot:.3g} |" if has else
                 f"| {r['name']} | {r['ms_per_item']:.3f} | {r['ms_per_call_median']:.3f} | {r['ms_per_call_p99']:.3f} | {r['items_per_s']:.1f} | - | - | - | - |")
    L += ["", "CPU power is the whole package (all cores), also for single-thread runs. Selection runs are single runs "
          "(times in seconds = ms per item / 1000)."]
    open(os.path.join(a.out, "bench_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
