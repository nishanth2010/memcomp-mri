"""Shared code for weeks 8 and 9: load a week-4 hold-out model and its data rows, fine-tune, predict."""
import argparse
import os

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from common import load_cache, load_manifest, metrics

import torch
import torch.nn.functional as F
import train_cnn as T


def base_args(desc):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", default="audit_out_v2/split_manifest.csv")
    ap.add_argument("--runs", default="runs_holdout")
    ap.add_argument("--archs", nargs="+", default=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    return ap


def setup(a):
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    a.img = 224
    man, sha = load_manifest(a.manifest)
    images = load_cache(a.cache, man)
    y = man["label"].to_numpy().astype(int) - 1
    print(f"Device: {a.device}   manifest {sha[:12]}...", flush=True)
    return images, y, sha


def model_dirs(a):
    for arch in a.archs:
        for s in a.seeds:
            base = os.path.join(a.runs, arch, f"seed{s}")
            if not os.path.isdir(base):
                print(f"  {base} missing, skipped")
                continue
            folds = a.outer_folds if a.outer_folds is not None else sorted(
                int(d[5:]) for d in os.listdir(base) if d.startswith("outer"))
            for f in folds:
                d = os.path.join(base, f"outer{f}")
                if os.path.exists(os.path.join(d, "model.pt")) and os.path.exists(os.path.join(d, "sel_embeddings.npz")):
                    yield arch, s, f, d
                else:
                    print(f"  {d}: model.pt or sel_embeddings.npz missing, skipped")


def load_model(d, device):
    ck = torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=False)
    net = T.Net(ck["arch"], pretrained=False)
    net.load_state_dict(ck["state_dict"])
    z = np.load(os.path.join(d, "sel_embeddings.npz"), allow_pickle=True)
    rows = {k: z[f"{k}_index"] for k in ("train", "holdout", "test")}
    gids = {k: z[f"{k}_group_id"] for k in ("train", "holdout", "test")}
    return net.to(device), float(ck["mean"]), float(ck["std"]), rows, gids


def finetune(a, net, images, rows, y, mean, std, seed, amp=True):
    """Same recipe as week 2 (AdamW, warm-up + cosine, augmentation), shorter and at a lower rate."""
    torch.manual_seed(seed)
    dev = a.device
    ds = T.SliceDataset(images, rows, y, mean, std, a.img, train=True)
    dl = T.loader(ds, a.batch, True, a.workers, seed)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.weight_decay)
    steps = max(1, a.epochs * len(dl))
    warm = min(len(dl), steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    use_amp = amp and dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log = []
    for ep in range(a.epochs):
        net.train()
        tot, correct, n = 0.0, 0, 0
        for xb, yb in dl:
            if len(yb) < 2:          # BatchNorm cannot train on a batch of one
                continue
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = net(xb)
                loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        log.append(dict(epoch=ep + 1, loss=tot / max(n, 1), train_acc=correct / max(n, 1)))
    T.recalibrate_bn(a, net, images, rows, mean, std)
    return log


@torch.no_grad()
def predict(a, net, images, rows, mean, std, amp=True):
    net.eval()
    ds = T.SliceDataset(images, rows, np.zeros(len(rows), int), mean, std, a.img, train=False)
    probs, embs = [], []
    for xb, _ in T.loader(ds, a.batch * 2, False, a.workers, 0):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and a.device.startswith("cuda")):
            logits, e = net(xb.to(a.device))
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        embs.append(e.float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def scores(y, gid, p, prefix):
    """Slice-level and patient-level (mean probability per group_id) metrics."""
    m = metrics(y, p)
    df = pd.DataFrame(dict(g=gid, y=y, p0=p[:, 0], p1=p[:, 1], p2=p[:, 2]))
    pg = df.groupby("g").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    mp = metrics(pg["y"].to_numpy(), pg[["p0", "p1", "p2"]].to_numpy())
    return {f"{prefix}_accuracy": m["accuracy"], f"{prefix}_macro_f1": m["macro_f1"], f"{prefix}_mcc": m["mcc"],
            f"{prefix}_patient_macro_f1": mp["macro_f1"]}
