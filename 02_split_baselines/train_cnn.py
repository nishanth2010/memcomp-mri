#!/usr/bin/env python3
"""
Step 3 of week 2: FP32 CNN baselines (E1 ResNet-18, E2 MobileNetV3-Small) and
out-of-fold (OOF) embeddings, on the frozen split manifest.

For each outer fold f of the chosen seed:
  OUTER  train on the other 4 folds, test once on fold f.
         -> test_pred.csv (slice probabilities), test_embeddings.npz, metrics.json, model.pt
  INNER  for each of the 4 training folds g: train on the other 3, embed fold g.
         Together these give an embedding for every training image from a model that never
         saw it. The QUBO relevance R and redundancy D must be computed from these (plan,
         Phase A step 5), never from embeddings of the CNN's own training images.
         -> oof_embeddings.npz (index, pid, y, inner_fold, emb, prob), inner_metrics.json

Preprocessing (plan, Phase A step 3): each image was scaled to [0, 1] by its own 1-99th
percentiles in prepare_cache.py; here it is resized to 224x224 and z-scored with the mean
and std of the TRAINING images of that run only. Mild augmentation (flip, +/-10 degree
rotation, 5% shift, 0.9-1.1 scale) is applied to training images only.

The embedding is the global-average-pooled output of the last convolutional stage, one value
per channel (ResNet-18: 512, MobileNetV3-Small: 576). The classifier is a single linear
layer on that vector, so each embedding feature is exactly one prunable last-stage channel.

Every finished run is saved; rerunning the same command skips finished parts, so it is safe
to stop with Ctrl+C and start again.

Usage (examples)
  python train_cnn.py --arch resnet18 --seed 0 --outer-folds 0          # one outer fold
  python train_cnn.py --arch mobilenet_v3_small --seed 0                # all 5 outer folds
  python train_cnn.py --arch resnet18 --seed 0 --outer-folds 0 --smoke  # 2-minute test run
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_cache, load_manifest, metrics  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# ----------------------------------------------------------------------------- data
class SliceDataset(torch.utils.data.Dataset):
    def __init__(self, images, rows, y, mean, std, size, train):
        self.images, self.rows, self.y = images, np.asarray(rows), np.asarray(y)
        self.mean, self.std, self.size, self.train = float(mean), float(std), size, train
        from torchvision.transforms import v2
        self.aug = v2.Compose([v2.RandomHorizontalFlip(),
                               v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        x = torch.from_numpy(self.images[self.rows[k]].astype(np.float32))[None, None]
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=True)[0]
        if self.train:
            x = self.aug(x)
        x = (x - self.mean) / (self.std + 1e-6)
        return x.expand(3, -1, -1).contiguous(), int(self.y[k])


def loader(ds, batch, shuffle, workers, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), drop_last=False,
                                       generator=g, persistent_workers=workers > 0)


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """backbone -> GAP embedding (one value per last-stage channel) -> linear classifier."""

    def __init__(self, arch, pretrained, n_classes=3):
        super().__init__()
        import torchvision.models as tvm
        if arch == "resnet18":
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.body = nn.Sequential(*list(m.children())[:-2])
            dim = 512
        elif arch == "mobilenet_v3_small":
            m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            self.body = m.features
            dim = 576
        else:
            raise ValueError(arch)
        self.dim = dim
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(dim, n_classes)

    def embed(self, x):
        return F.adaptive_avg_pool2d(self.body(x), 1).flatten(1)

    def forward(self, x):
        e = self.embed(x)
        return self.head(self.drop(e)), e


# ----------------------------------------------------------------------------- train / predict
def train_model(a, images, rows, y, run_seed, log_path):
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    dev = a.device
    sub = images[rows].astype(np.float32)
    mean, std = float(sub.mean()), float(sub.std())
    del sub
    ds = SliceDataset(images, rows, y, mean, std, a.img, train=True)
    dl = loader(ds, a.batch, True, a.workers, run_seed)
    net = Net(a.arch, not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * len(dl)
    warm = min(len(dl), steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    use_amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log = []
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot, correct, n = 0.0, 0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, _ = net(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        el = time.time() - t0
        log.append(dict(epoch=ep + 1, loss=tot / n, train_acc=correct / n, seconds=round(el, 1)))
        eta = el / (ep + 1) * (a.epochs - ep - 1)
        print(f"    epoch {ep + 1}/{a.epochs}  loss {tot / n:.4f}  train acc {correct / n:.3f}  "
              f"({el / 60:.1f} min so far, about {eta / 60:.1f} min left in this run)", flush=True)
    pd.DataFrame(log).to_csv(log_path, index=False)
    recalibrate_bn(a, net, images, rows, mean, std)
    return net, mean, std


@torch.no_grad()
def recalibrate_bn(a, net, images, rows, mean, std):
    """Recompute BatchNorm running statistics as an exact average over the training images
    (no augmentation). torchvision's MobileNetV3 uses BN momentum 0.01, so its running
    statistics lag far behind the trained weights; without this step eval-mode predictions
    can collapse to one class. Uses training images only, so nothing leaks from the test fold."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    net.train()
    ds = SliceDataset(images, rows, np.zeros(len(rows), int), mean, std, a.img, train=False)
    for xb, _ in loader(ds, a.batch * 2, True, a.workers, 0):
        net(xb.to(a.device))
    net.eval()


@torch.no_grad()
def predict(a, net, images, rows, mean, std):
    net.eval()
    ds = SliceDataset(images, rows, np.zeros(len(rows), int), mean, std, a.img, train=False)
    dl = loader(ds, a.batch * 2, False, a.workers, 0)
    probs, embs = [], []
    for xb, _ in dl:
        xb = xb.to(a.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=a.device.startswith("cuda")):
            logits, e = net(xb)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        embs.append(e.float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", required=True, help="Frozen split_manifest.csv (checked against its .sha256)")
    ap.add_argument("--expect-sha", default=None, help="Expected SHA-256 (default: read split_manifest.sha256)")
    ap.add_argument("--arch", choices=["resnet18", "mobilenet_v3_small"], required=True)
    ap.add_argument("--seed", type=int, default=0, help="Which fold_seed column of the manifest to use")
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None, help="Default: all")
    ap.add_argument("--stage", choices=["outer", "inner", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda, cpu or mps (default: best available)")
    ap.add_argument("--no-pretrained", action="store_true", help="Train from scratch instead of ImageNet weights")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--smoke", action="store_true",
                    help="Quick test: 1 epoch on 10%% of the images, written to runs_smoke/")
    a = ap.parse_args()

    if a.device is None:
        a.device = "cuda" if torch.cuda.is_available() else (
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    if a.smoke:
        a.epochs, a.out = 1, a.out + "_smoke"
    print(f"Device: {a.device}" + ("  (no GPU found: this will be slow, see RUN_WEEK2.md)" if a.device == "cpu" else ""))

    man, sha = load_manifest(a.manifest, a.expect_sha)
    images = load_cache(a.cache, man)
    col = f"fold_seed{a.seed}"
    if col not in man:
        sys.exit(f"The manifest has no column {col}")
    fold = man[col].to_numpy()
    y_all = man["label"].to_numpy().astype(int) - 1
    n_folds = int(fold.max()) + 1
    outer = a.outer_folds if a.outer_folds is not None else list(range(n_folds))

    rng = np.random.default_rng(12345)
    keep = np.ones(len(man), bool)
    if a.smoke:  # 10% of patients, so the test still runs end to end
        gids = man["group_id"].unique()
        keep = man["group_id"].isin(rng.choice(gids, max(10, len(gids) // 10), replace=False)).to_numpy()

    for f in outer:
        od = os.path.join(a.out, a.arch, f"seed{a.seed}", f"outer{f}")
        os.makedirs(od, exist_ok=True)
        cfg = dict(vars(a), manifest_sha256=sha, outer_fold=f, torch=torch.__version__)
        json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=2)
        tr = np.where((fold >= 0) & (fold != f) & keep)[0]
        te = np.where((fold == f) & keep)[0]
        assert not set(man["group_id"].iloc[tr]) & set(man["group_id"].iloc[te]), "group leak between train and test"
        print(f"\n=== {a.arch}  seed {a.seed}  outer fold {f}: train {len(tr)} images, test {len(te)} images ===")

        # ---- outer model
        if a.stage in ("outer", "both"):
            if os.path.exists(os.path.join(od, "metrics.json")):
                print("  outer model already done, skipping")
            else:
                print("  training outer model")
                net, mean, std = train_model(a, images, tr, y_all[tr], 1000 * a.seed + 10 * f, os.path.join(od, "train_log.csv"))
                p, e = predict(a, net, images, te, mean, std)
                df = pd.DataFrame(dict(index=te, file=man["file"].iloc[te].values, pid=man["pid"].iloc[te].values,
                                       group_id=man["group_id"].iloc[te].values, y=y_all[te], p0=p[:, 0], p1=p[:, 1], p2=p[:, 2], pred=p.argmax(1)))
                df.to_csv(os.path.join(od, "test_pred.csv"), index=False)
                np.savez_compressed(os.path.join(od, "test_embeddings.npz"), index=te, pid=df["pid"].values,
                                    group_id=df["group_id"].values,
                                    y=y_all[te], emb=e.astype(np.float32), prob=p.astype(np.float32))
                torch.save(dict(state_dict=net.state_dict(), mean=mean, std=std, arch=a.arch, dim=net.dim),
                           os.path.join(od, "model.pt"))
                m = metrics(y_all[te], p)
                json.dump(m, open(os.path.join(od, "metrics.json"), "w"), indent=2)
                print(f"  OUTER TEST fold {f}: accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
                      f"MCC {m['mcc']:.4f}")

        # ---- inner OOF embeddings
        if a.stage in ("inner", "both"):
            if os.path.exists(os.path.join(od, "oof_embeddings.npz")):
                print("  OOF embeddings already done, skipping")
                continue
            parts = []
            for g in [g for g in range(n_folds) if g != f]:
                part = os.path.join(od, f"inner{g}.npz")
                if os.path.exists(part):
                    print(f"  inner fold {g} already done, skipping")
                    parts.append(part)
                    continue
                itr = np.where((fold >= 0) & (fold != f) & (fold != g) & keep)[0]
                ite = np.where((fold == g) & keep)[0]
                print(f"  inner fold {g}: train {len(itr)}, embed {len(ite)}")
                net, mean, std = train_model(a, images, itr, y_all[itr], 1000 * a.seed + 10 * f + g + 1,
                                             os.path.join(od, f"inner{g}_train_log.csv"))
                p, e = predict(a, net, images, ite, mean, std)
                np.savez_compressed(part, index=ite, inner_fold=np.full(len(ite), g), emb=e.astype(np.float32),
                                    prob=p.astype(np.float32))
                parts.append(part)
                del net
            zs = [np.load(p) for p in parts]
            idx = np.concatenate([z["index"] for z in zs])
            order = np.argsort(idx)
            idx = idx[order]
            emb = np.concatenate([z["emb"] for z in zs])[order]
            prob = np.concatenate([z["prob"] for z in zs])[order]
            inf = np.concatenate([z["inner_fold"] for z in zs])[order]
            assert np.array_equal(idx, np.sort(tr)), "OOF rows do not cover the training part exactly once"
            np.savez_compressed(os.path.join(od, "oof_embeddings.npz"), index=idx, pid=man["pid"].values[idx],
                                group_id=man["group_id"].values[idx],
                                y=y_all[idx], inner_fold=inf, emb=emb, prob=prob)
            m = metrics(y_all[idx], prob)
            json.dump(m, open(os.path.join(od, "inner_metrics.json"), "w"), indent=2)
            for p in parts:
                os.remove(p)
            print(f"  OOF (inner CV) for outer fold {f}: accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}"
                  f"  embeddings {emb.shape}")
    print("\nFinished. Next: python summarize.py --runs " + a.out)


if __name__ == "__main__":
    main()
