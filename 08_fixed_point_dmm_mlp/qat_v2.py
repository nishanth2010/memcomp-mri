#!/usr/bin/env python3
"""
Week 10 (GPU): fix the MobileNetV3 quantisation (week 8: 8-bit PTQ fell to F1 0.32).

Step 1, layer sensitivity: on the first --sens-models models of each architecture, quantise ONE
layer at a time (W8A8, week-8 quantiser: per-tensor min/max input range), calibrate, and score the
test fold. A layer whose F1 drops on its own is the culprit.

Step 2, QAT with better activation ranges. Config "W:A:mode":
  tensor-pct     per-tensor input range from the 0.01 / 99.99 percentiles (outliers clipped);
                 hardware friendly (one scale per layer, as in week 8)
  channel-minmax per-input-channel min/max range (removes the outlier-channel problem; costs one
                 scale per input channel in hardware)
  tensor-minmax  the week-8 quantiser (for comparison)
Weights: per output channel, symmetric, as in week 8. First conv and head at 8 bits.
Outputs in runs_qat_v2/<arch>/seed<s>/outer<f>/w<W>a<A>_<mode>/ in the week-8 format
(metrics.json, sel_embeddings.npz, model.pt, train_log.csv), then runs_qat_v2/report.md and
runs_qat_v2/sensitivity.csv.

Usage: python 08_fixed_point_dmm_mlp/qat_v2.py
"""
import json
import os
import time

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import ft_common as FC
import qat_train as QT

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CONFIGS = {
    "mobilenet_v3_small": ["8:8:tensor-pct", "8:8:channel-minmax", "4:8:tensor-pct", "4:8:channel-minmax"],
    "resnet18": ["8:8:tensor-pct", "4:8:tensor-pct", "4:4:tensor-pct"],
}


class QWrap2(nn.Module):
    def __init__(self, mod, wbits, abits, mode, momentum=0.1):
        super().__init__()
        self.mod, self.wbits, self.abits, self.momentum = mod, wbits, abits, momentum
        self.gran, self.rng = mode.split("-")
        self.lo = self.hi = None
        self.observe = False
        self.enabled = True

    @torch.no_grad()
    def _update(self, x):
        if self.gran == "channel":
            dims = [d for d in range(x.dim()) if d != 1]
            lo, hi = x.amin(dim=dims, keepdim=True), x.amax(dim=dims, keepdim=True)
        elif self.rng == "pct":
            flat = x.reshape(-1)
            if flat.numel() > 200000:
                flat = flat[torch.randint(0, flat.numel(), (200000,), device=flat.device)]
            lo, hi = torch.quantile(flat, 0.0001), torch.quantile(flat, 0.9999)
        else:
            lo, hi = x.min(), x.max()
        if self.lo is None:
            self.lo, self.hi = lo.clone(), hi.clone()
        else:
            self.lo.lerp_(lo, self.momentum)
            self.hi.lerp_(hi, self.momentum)

    def forward(self, x):
        x = x.float()
        if self.observe:
            self._update(x)
        if self.enabled and self.lo is not None:
            xq = QT.fq_act(x, self.lo, self.hi, self.abits)
            w = QT.fq_weight(self.mod.weight.float(), self.wbits)
        else:
            xq, w = x, self.mod.weight.float()
        b = None if self.mod.bias is None else self.mod.bias.float()
        if isinstance(self.mod, nn.Conv2d):
            return F.conv2d(xq, w, b, self.mod.stride, self.mod.padding, self.mod.dilation, self.mod.groups)
        return F.linear(xq, w, b)


def wrap(net, wbits, abits, mode):
    convs = [(n, m) for n, m in net.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first = convs[0][0]
    wrappers, names, total = [], [], 0
    for name, m in convs:
        wb, ab = (8, 8) if name in (first, "head") else (wbits, abits)
        parent = net.get_submodule(name.rsplit(".", 1)[0]) if "." in name else net
        q = QWrap2(m, wb, ab, mode)
        setattr(parent, name.rsplit(".", 1)[-1], q)
        wrappers.append(q)
        names.append(name)
        total += m.weight.numel() * wb + (0 if m.bias is None else m.bias.numel() * 32)
    return wrappers, names, total


@torch.no_grad()
def calibrate(a, net, wrappers, images, rows, mean, std, batches=20):
    net.eval()
    QT.set_observe(wrappers, True)
    ds = FC.T.SliceDataset(images, rows, np.zeros(len(rows), int), mean, std, a.img, train=False)
    for i, (xb, _) in enumerate(FC.T.loader(ds, a.batch * 2, True, a.workers, 0)):
        net(xb.to(a.device))
        if i + 1 >= batches:
            break
    QT.set_observe(wrappers, False)


def sensitivity(a, images, y, models):
    rows = []
    for arch, s, f, d in models:
        a.arch = arch
        net, mean, std, r, gids = FC.load_model(d, a.device)
        wrappers, names, _ = wrap(net, 8, 8, "tensor-minmax")
        net.to(a.device)
        calibrate(a, net, wrappers, images, r["train"], mean, std)
        for q in wrappers:
            q.enabled = False
        p, _ = FC.predict(a, net, images, r["test"], mean, std, amp=False)
        base = FC.scores(y[r["test"]], gids["test"], p, "t")["t_macro_f1"]
        for q, name in zip(wrappers, names):
            q.enabled = True
            p, _ = FC.predict(a, net, images, r["test"], mean, std, amp=False)
            f1 = FC.scores(y[r["test"]], gids["test"], p, "t")["t_macro_f1"]
            q.enabled = False
            rows.append(dict(arch=arch, seed=s, outer_fold=f, layer=name, kind=type(q.mod).__name__,
                             groups=getattr(q.mod, "groups", 1), in_range=float((q.hi - q.lo).max()),
                             fp32_f1=base, f1_this_layer_8bit=f1, drop=base - f1))
        worst = sorted([x for x in rows if x["seed"] == s and x["outer_fold"] == f and x["arch"] == arch],
                       key=lambda x: -x["drop"])[:3]
        print(f"  sensitivity {arch} seed {s} outer {f}: FP32 F1 {base:.3f}; worst layers: " +
              ", ".join(f"{x['layer']} (-{x['drop']:.3f})" for x in worst), flush=True)
    return pd.DataFrame(rows)


def report(out, sens):
    rows = [json.load(open(os.path.join(r, "metrics.json"))) for r, _, fs in os.walk(out) if "metrics.json" in fs]
    L = ["# Week 10: quantiser fix", ""]
    if sens is not None and len(sens):
        L += ["## Layer sensitivity (W8A8, week-8 quantiser, one layer at a time): 8 worst layers", "",
              "| Arch | Layer | Type | Mean F1 drop | Max input range |", "|---|---|---|---|---|"]
        for arch, g in sens.groupby("arch"):
            t = g.groupby(["layer", "kind"]).agg(drop=("drop", "mean"), rng=("in_range", "max")).reset_index()
            for _, r in t.sort_values("drop", ascending=False).head(8).iterrows():
                L.append(f"| {arch} | {r.layer} | {r.kind} | {r['drop']:.3f} | {r['rng']:.1f} |")
        L.append("")
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, "all_results.csv"), index=False)
        L += ["## QAT with the new activation ranges (mean over models)", "",
              "| Arch | Config | n | Size (MB) | Baseline F1 | PTQ F1 | QAT F1 | QAT patient F1 | QAT MCC |",
              "|---|---|---|---|---|---|---|---|---|"]
        for (arch, cfg), h in df.groupby(["arch", "config"]):
            L.append(f"| {arch} | {cfg} | {len(h)} | {h.size_mb.mean():.2f} | {h.base_test_macro_f1.mean():.3f} | "
                     f"{h.ptq_test_macro_f1.mean():.3f} | {h.qat_test_macro_f1.mean():.3f} | "
                     f"{h.qat_test_patient_macro_f1.mean():.3f} | {h.qat_test_mcc.mean():.3f} |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = FC.base_args(__doc__)
    ap.add_argument("--configs", nargs="+", default=None, help="W:A:mode for every arch (default: per-arch list)")
    ap.add_argument("--sens-models", type=int, default=2, help="models per arch for the sensitivity pass (0 = skip)")
    ap.add_argument("--out", default="runs_qat_v2")
    a = ap.parse_args()
    images, y, sha = FC.setup(a)
    os.makedirs(a.out, exist_ok=True)
    models = list(FC.model_dirs(a))
    sp = os.path.join(a.out, "sensitivity.csv")
    sens = None
    if a.sens_models > 0:
        if os.path.exists(sp):
            sens = pd.read_csv(sp)
        else:
            pick = [m for arch in a.archs for m in [x for x in models if x[0] == arch][:a.sens_models]]
            sens = sensitivity(a, images, y, pick)
            sens.to_csv(sp, index=False)
    for arch, s, f, d in models:
        a.arch = arch
        base_metrics = None
        for cfg in (a.configs or DEFAULT_CONFIGS[arch]):
            wb, ab, mode = cfg.split(":")
            wb, ab = int(wb), int(ab)
            od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}", f"w{wb}a{ab}_{mode}")
            if os.path.exists(os.path.join(od, "metrics.json")):
                continue
            os.makedirs(od, exist_ok=True)
            t0 = time.time()
            net, mean, std, rows, gids = FC.load_model(d, a.device)
            if base_metrics is None:
                p, _ = FC.predict(a, net, images, rows["test"], mean, std)
                base_metrics = FC.scores(y[rows["test"]], gids["test"], p, "base_test")
            fp_bits = QT.fp32_bits(net)
            wrappers, names, bits = wrap(net, wb, ab, mode)
            net.to(a.device)
            calibrate(a, net, wrappers, images, rows["train"], mean, std)
            res = dict(arch=arch, seed=s, outer_fold=f, config=f"W{wb}A{ab} {mode}", wbits=wb, abits=ab, mode=mode,
                       **base_metrics)
            p, _ = FC.predict(a, net, images, rows["test"], mean, std, amp=False)
            res.update(FC.scores(y[rows["test"]], gids["test"], p, "ptq_test"))
            QT.set_observe(wrappers, True)
            log = FC.finetune(a, net, images, rows["train"], y[rows["train"]], mean, std,
                              seed=7000 + 1000 * s + 10 * f + wb, amp=False)
            QT.set_observe(wrappers, False)
            out = {}
            for name in ("train", "holdout", "test"):
                p, e = FC.predict(a, net, images, rows[name], mean, std, amp=False)
                out.update({f"{name}_index": rows[name], f"{name}_y": y[rows[name]], f"{name}_group_id": gids[name],
                            f"{name}_emb": e.astype(np.float32), f"{name}_prob": p.astype(np.float32)})
                if name != "train":
                    res.update(FC.scores(y[rows[name]], gids[name], p, f"qat_{name}"))
            res.update(size_mb=bits / 8 / 2 ** 20, fp32_size_mb=fp_bits / 8 / 2 ** 20, seconds=time.time() - t0,
                       epochs=a.epochs, lr=a.lr, manifest_sha256=sha)
            np.savez_compressed(os.path.join(od, "sel_embeddings.npz"), **out)
            ranges = {n: (q.lo.cpu(), q.hi.cpu()) for n, q in zip(names, wrappers) if q.lo is not None}
            torch.save(dict(state_dict=net.state_dict(), act_ranges=ranges, mean=mean, std=std, arch=arch, wbits=wb, abits=ab,
                            mode=mode),
                       os.path.join(od, "model.pt"))
            pd.DataFrame(log).to_csv(os.path.join(od, "train_log.csv"), index=False)
            json.dump(res, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=float)
            print(f"  {arch} seed {s} outer {f} {res['config']}: baseline {res['base_test_macro_f1']:.3f}  "
                  f"PTQ {res['ptq_test_macro_f1']:.3f}  QAT {res['qat_test_macro_f1']:.3f}  ({res['seconds']:.0f}s)", flush=True)
    report(a.out, sens)


if __name__ == "__main__":
    main()
