#!/usr/bin/env python3
"""
Week 8 (GPU): quantisation-aware training (QAT) of the whole CNN.

Starts from each week-4 hold-out model (runs_holdout/), so the selection statistics of week 4
still refer to the same network. For every precision config "W:A" (weight bits : activation bits):

  1. Every Conv2d and Linear gets fake quantisation (straight-through estimator):
     weights per output channel, symmetric, max-abs scale; inputs per tensor, asymmetric,
     range from a running average of batch min/max. The first conv and the classifier head
     stay at 8 bits (standard practice).
  2. Post-training quantisation (PTQ): ranges calibrated on training images, no training.
  3. QAT: fine-tune for --epochs (default 5) on the same 3 training folds, then refresh BN.
  Config "32:32" fine-tunes the FP32 model with the same recipe (control for the extra epochs).

Metrics on the test fold (slice and patient level) and the hold-out fold go to
runs_qat/<arch>/seed<s>/outer<f>/w<W>a<A>/metrics.json, plus sel_embeddings.npz in the week-4
format (so the selection can be rerun on a quantised network) and model.pt.
Rerunning skips finished configs. At the end runs_qat/report.md summarises everything.

Usage: python 07_models_qat_pruning/qat_train.py --configs 32:32 8:8 4:8 4:4
"""
import json
import os
import time

import numpy as np
import pandas as pd

import _paths  # noqa: F401
import ft_common as FC

import torch
import torch.nn as nn
import torch.nn.functional as F


def fq_weight(w, bits):
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8) / qmax
    return w + ((w / s).round().clamp(-qmax - 1, qmax) * s - w).detach()


def fq_act(x, lo, hi, bits):
    levels = 2 ** bits - 1
    s = (hi - lo).clamp_min(1e-8) / levels
    q = ((x.clamp(lo, hi) - lo) / s).round() * s + lo
    return x + (q - x).detach()


class QWrap(nn.Module):
    """Fake-quantised Conv2d / Linear. observe=True updates the input range (running average)."""

    def __init__(self, mod, wbits, abits, momentum=0.1):
        super().__init__()
        self.mod, self.wbits, self.abits, self.momentum = mod, wbits, abits, momentum
        self.register_buffer("lo", torch.zeros(()))
        self.register_buffer("hi", torch.zeros(()))
        self.register_buffer("seen", torch.zeros((), dtype=torch.bool))
        self.observe = False

    def forward(self, x):
        x = x.float()
        if self.observe:
            with torch.no_grad():
                lo, hi = x.min(), x.max()
                if not bool(self.seen):
                    self.lo.copy_(lo)
                    self.hi.copy_(hi)
                    self.seen.fill_(True)
                else:
                    self.lo.lerp_(lo, self.momentum)
                    self.hi.lerp_(hi, self.momentum)
        xq = fq_act(x, self.lo, self.hi, self.abits)
        w = fq_weight(self.mod.weight.float(), self.wbits)
        b = None if self.mod.bias is None else self.mod.bias.float()
        if isinstance(self.mod, nn.Conv2d):
            return F.conv2d(xq, w, b, self.mod.stride, self.mod.padding, self.mod.dilation, self.mod.groups)
        return F.linear(xq, w, b)


def quantise_net(net, wbits, abits):
    """Wrap every Conv2d/Linear; first conv and the head at 8/8. Returns (wrappers, weight bits total)."""
    convs = [(n, m) for n, m in net.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first = convs[0][0]
    wrappers, total_bits = [], 0
    for name, m in convs:
        wb, ab = (8, 8) if name in (first, "head") else (wbits, abits)
        parent = net.get_submodule(name.rsplit(".", 1)[0]) if "." in name else net
        q = QWrap(m, wb, ab)
        setattr(parent, name.rsplit(".", 1)[-1], q)
        wrappers.append(q)
        total_bits += m.weight.numel() * wb + (0 if m.bias is None else m.bias.numel() * 32)
    return wrappers, total_bits


def set_observe(wrappers, on):
    for q in wrappers:
        q.observe = on


@torch.no_grad()
def calibrate(a, net, wrappers, images, rows, mean, std, batches=20):
    net.eval()
    set_observe(wrappers, True)
    ds = FC.T.SliceDataset(images, rows, np.zeros(len(rows), int), mean, std, a.img, train=False)
    for i, (xb, _) in enumerate(FC.T.loader(ds, a.batch * 2, True, a.workers, 0)):
        net(xb.to(a.device))
        if i + 1 >= batches:
            break
    set_observe(wrappers, False)


def fp32_bits(net):
    return sum(m.weight.numel() * 32 + (0 if m.bias is None else m.bias.numel() * 32)
               for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))


def report(out):
    rows = []
    for root, _, files in os.walk(out):
        if "metrics.json" in files:
            rows.append(json.load(open(os.path.join(root, "metrics.json"))))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    L = ["# Week 8: quantisation-aware training", "",
         "Mean over seeds and outer folds (n = number of models). Baseline = the week-4 FP32 model as trained.",
         "PTQ = quantised without training; QAT = after fine-tuning. Size = weight storage (first conv and head at 8 bits).", ""]
    for arch, g in df.groupby("arch"):
        L += [f"## {arch}", "", "| Config | n | Size (MB) | Baseline F1 | PTQ F1 | QAT F1 | QAT patient F1 | QAT MCC |",
              "|---|---|---|---|---|---|---|---|"]
        for cfg, h in sorted(g.groupby("config"), key=lambda t: -t[1].wbits.iloc[0] * 100 - t[1].abits.iloc[0]):
            L.append(f"| {cfg} | {len(h)} | {h.size_mb.mean():.2f} | {h.base_test_macro_f1.mean():.3f} | "
                     f"{h.ptq_test_macro_f1.mean():.3f} | {h.qat_test_macro_f1.mean():.3f} | "
                     f"{h.qat_test_patient_macro_f1.mean():.3f} | {h.qat_test_mcc.mean():.3f} |")
        L.append("")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = FC.base_args(__doc__)
    ap.add_argument("--configs", nargs="+", default=["32:32", "8:8", "4:8", "4:4"])
    ap.add_argument("--out", default="runs_qat")
    a = ap.parse_args()
    images, y, sha = FC.setup(a)
    for arch, s, f, d in FC.model_dirs(a):
        a.arch = arch
        base_metrics = None
        for cfg in a.configs:
            wb, ab = (int(v) for v in cfg.split(":"))
            od = os.path.join(a.out, arch, f"seed{s}", f"outer{f}", f"w{wb}a{ab}")
            if os.path.exists(os.path.join(od, "metrics.json")):
                print(f"  {arch} seed {s} outer {f} w{wb}a{ab}: done, skipping")
                continue
            os.makedirs(od, exist_ok=True)
            t0 = time.time()
            net, mean, std, rows, gids = FC.load_model(d, a.device)
            if base_metrics is None:
                p, _ = FC.predict(a, net, images, rows["test"], mean, std)
                base_metrics = FC.scores(y[rows["test"]], gids["test"], p, "base_test")
            fp_bits = fp32_bits(net)
            res = dict(arch=arch, seed=s, outer_fold=f, config=f"W{wb}A{ab}", wbits=wb, abits=ab, **base_metrics)
            if wb >= 32:
                wrappers, bits = [], fp_bits
                res.update({k.replace("base_", "ptq_"): v for k, v in base_metrics.items()})
            else:
                wrappers, bits = quantise_net(net, wb, ab)
                net.to(a.device)
                calibrate(a, net, wrappers, images, rows["train"], mean, std)
                p, _ = FC.predict(a, net, images, rows["test"], mean, std, amp=False)
                res.update(FC.scores(y[rows["test"]], gids["test"], p, "ptq_test"))
            set_observe(wrappers, True)
            log = FC.finetune(a, net, images, rows["train"], y[rows["train"]], mean, std,
                              seed=7000 + 1000 * s + 10 * f + wb, amp=not wrappers)
            set_observe(wrappers, False)
            out = {}
            for name in ("train", "holdout", "test"):
                p, e = FC.predict(a, net, images, rows[name], mean, std, amp=not wrappers)
                out.update({f"{name}_index": rows[name], f"{name}_y": y[rows[name]], f"{name}_group_id": gids[name],
                            f"{name}_emb": e.astype(np.float32), f"{name}_prob": p.astype(np.float32)})
                if name != "train":
                    res.update(FC.scores(y[rows[name]], gids[name], p, f"qat_{name}"))
            res.update(size_mb=bits / 8 / 2 ** 20, fp32_size_mb=fp_bits / 8 / 2 ** 20, seconds=time.time() - t0,
                       epochs=a.epochs, lr=a.lr, manifest_sha256=sha)
            np.savez_compressed(os.path.join(od, "sel_embeddings.npz"), **out)
            torch.save(dict(state_dict=net.state_dict(), mean=mean, std=std, arch=arch, wbits=wb, abits=ab),
                       os.path.join(od, "model.pt"))
            pd.DataFrame(log).to_csv(os.path.join(od, "train_log.csv"), index=False)
            json.dump(res, open(os.path.join(od, "metrics.json"), "w"), indent=2, default=float)
            print(f"  {arch} seed {s} outer {f} W{wb}A{ab}: baseline F1 {res['base_test_macro_f1']:.3f}  "
                  f"PTQ {res['ptq_test_macro_f1']:.3f}  QAT {res['qat_test_macro_f1']:.3f}  "
                  f"size {res['size_mb']:.2f} MB  ({res['seconds']:.0f}s)", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
