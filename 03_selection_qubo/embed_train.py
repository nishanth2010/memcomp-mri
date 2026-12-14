#!/usr/bin/env python3
"""
Step 1 of week 3: embed the TRAINING images with each outer model, and check channel alignment.

Why this is needed
  The out-of-fold (OOF) embeddings come from 4 inner models, while the test embeddings come
  from the outer model. Channel i means the same thing in all of them only if fine-tuning from
  the same ImageNet weights kept channel identity. This script measures that: for every
  training image it has both the OOF embedding and the outer model's embedding, and it reports
  the per-channel correlation between the two. High correlation (median above about 0.7)
  supports using OOF statistics (R, D) to pick channels of the outer model.

  The mask chosen from OOF statistics is then scored by fitting a classifier on the outer
  model's training embeddings (selected channels only) and testing it on the outer test fold:
  the same model on both sides, as in the final pruned network.

Usage
  python 03_selection_qubo/embed_train.py --cache cache --manifest audit_out_v2/split_manifest.csv --runs runs --arch resnet18 --seed 0
Writes runs/<arch>/seed<s>/outer<f>/train_embeddings.npz and channel_alignment.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "02_split_baselines"))
sys.path.insert(0, HERE)
from common import load_cache, load_manifest  # noqa: E402

import torch  # noqa: E402
import train_cnn as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arch", required=True, choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer-folds", type=int, nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    a.img = 224

    man, sha = load_manifest(a.manifest)
    images = load_cache(a.cache, man)
    base = os.path.join(a.runs, a.arch, f"seed{a.seed}")
    folds = a.outer_folds if a.outer_folds is not None else sorted(
        int(d[5:]) for d in os.listdir(base) if d.startswith("outer"))
    for f in folds:
        od = os.path.join(base, f"outer{f}")
        cfg = json.load(open(os.path.join(od, "config.json")))
        if cfg["manifest_sha256"] != sha:
            sys.exit(f"{od} was trained on a different manifest ({cfg['manifest_sha256'][:12]}...)")
        if not (os.path.exists(os.path.join(od, "model.pt")) and os.path.exists(os.path.join(od, "oof_embeddings.npz"))):
            print(f"outer fold {f}: model.pt or oof_embeddings.npz missing (training not finished), skipping")
            continue
        if os.path.exists(os.path.join(od, "train_embeddings.npz")):
            print(f"outer fold {f}: train_embeddings.npz already exists, skipping")
            continue
        ck = torch.load(os.path.join(od, "model.pt"), map_location=a.device, weights_only=False)
        net = T.Net(ck["arch"], pretrained=False).to(a.device)
        net.load_state_dict(ck["state_dict"])
        oof = np.load(os.path.join(od, "oof_embeddings.npz"), allow_pickle=True)
        idx = oof["index"]
        _, emb = T.predict(a, net, images, idx, ck["mean"], ck["std"])
        np.savez_compressed(os.path.join(od, "train_embeddings.npz"), index=idx, y=oof["y"],
                            group_id=oof["group_id"], emb=emb.astype(np.float32))
        A, B = oof["emb"].astype(np.float64), emb.astype(np.float64)
        A = (A - A.mean(0)) / (A.std(0) + 1e-12)
        B = (B - B.mean(0)) / (B.std(0) + 1e-12)
        r = (A * B).mean(0)
        alive = (oof["emb"].std(0) > 1e-8) & (emb.std(0) > 1e-8)
        rep = dict(channels=int(len(r)), dead_channels=int((~alive).sum()),
                   median_corr=float(np.median(r[alive])), frac_corr_above_0_5=float((r[alive] > 0.5).mean()),
                   frac_corr_above_0_8=float((r[alive] > 0.8).mean()))
        json.dump(rep, open(os.path.join(od, "channel_alignment.json"), "w"), indent=2)
        print(f"outer fold {f}: {len(idx)} training images embedded; channel alignment OOF vs outer model: "
              f"median r = {rep['median_corr']:.3f}, {100 * rep['frac_corr_above_0_5']:.0f}% of channels above 0.5")


if __name__ == "__main__":
    main()
