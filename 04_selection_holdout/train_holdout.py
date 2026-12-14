#!/usr/bin/env python3
"""
Week 4, step 1: one CNN per outer fold with a patient-grouped SELECTION HOLD-OUT.

Why: week 3 measured that channel i of the inner models is not channel i of the outer model
(median correlation 0.0-0.2), so relevance and redundancy computed on OOF embeddings from
4 inner models cannot be used to pick channels of a different network. The fix makes the
selection statistics come from the SAME network that will be pruned and deployed, while
still being out-of-sample:

  outer fold f = test (untouched until scoring)
  fold g = (f + 1) mod 5 = selection hold-out (patient-grouped, stratified, from the manifest)
  the other 3 folds = training

  1. Train one CNN on the 3 training folds (same recipe as week 2).
  2. Embed the hold-out fold with it: R and D are computed here (out-of-sample, same channels).
  3. Embed the training folds and the test fold with it: the mask is scored by fitting the
     classifier on the training folds and testing on fold f.
  This also replaces 5 trainings per outer fold with 1. Pruning and fine-tuning after selection
  (plan, Phase C) then starts from this very model.

Usage
  python 04_selection_holdout/train_holdout.py --cache cache --manifest audit_out_v2/split_manifest.csv --arch resnet18 --seed 0
Writes runs_holdout/<arch>/seed<s>/outer<f>/: model.pt, sel_embeddings.npz, metrics.json, config.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "02_split_baselines"))
from common import load_cache, load_manifest, metrics  # noqa: E402

import torch  # noqa: E402
import train_cnn as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--arch", required=True, choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="runs_holdout")
    a = ap.parse_args()
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    a.img = 224
    print(f"Device: {a.device}")

    man, sha = load_manifest(a.manifest)
    images = load_cache(a.cache, man)
    fold = man[f"fold_seed{a.seed}"].to_numpy()
    y = man["label"].to_numpy().astype(int) - 1
    gid = man["group_id"].to_numpy()
    nf = int(fold.max()) + 1
    for f in (a.outer_folds if a.outer_folds is not None else range(nf)):
        g = (f + 1) % nf
        od = os.path.join(a.out, a.arch, f"seed{a.seed}", f"outer{f}")
        os.makedirs(od, exist_ok=True)
        if os.path.exists(os.path.join(od, "sel_embeddings.npz")):
            print(f"outer fold {f}: already done, skipping")
            continue
        tr = np.where((fold >= 0) & (fold != f) & (fold != g))[0]
        ho = np.where(fold == g)[0]
        te = np.where(fold == f)[0]
        assert not (set(gid[tr]) & set(gid[te]) or set(gid[tr]) & set(gid[ho]) or set(gid[ho]) & set(gid[te]))
        print(f"\n=== {a.arch} seed {a.seed} outer fold {f}: train {len(tr)}, selection hold-out (fold {g}) "
              f"{len(ho)}, test {len(te)} ===")
        net, mean, std = T.train_model(a, images, tr, y[tr], 5000 + 1000 * a.seed + 10 * f,
                                       os.path.join(od, "train_log.csv"))
        out = {}
        for name, rows in [("train", tr), ("holdout", ho), ("test", te)]:
            p, e = T.predict(a, net, images, rows, mean, std)
            out.update({f"{name}_index": rows, f"{name}_y": y[rows], f"{name}_group_id": gid[rows],
                        f"{name}_emb": e.astype(np.float32), f"{name}_prob": p.astype(np.float32)})
        np.savez_compressed(os.path.join(od, "sel_embeddings.npz"), **out)
        torch.save(dict(state_dict=net.state_dict(), mean=mean, std=std, arch=a.arch, dim=net.dim),
                   os.path.join(od, "model.pt"))
        m = {k: metrics(y[r], out[f"{k}_prob"]) for k, r in [("holdout", ho), ("test", te)]}
        json.dump(m, open(os.path.join(od, "metrics.json"), "w"), indent=2)
        json.dump(dict(vars(a), manifest_sha256=sha, outer_fold=f, holdout_fold=g, torch=torch.__version__),
                  open(os.path.join(od, "config.json"), "w"), indent=2)
        print(f"  hold-out macro-F1 {m['holdout']['macro_f1']:.4f}   test macro-F1 {m['test']['macro_f1']:.4f}")
    print("\nFinished. Next: python 04_selection_holdout/run_selection.py --source holdout ...")


if __name__ == "__main__":
    main()
