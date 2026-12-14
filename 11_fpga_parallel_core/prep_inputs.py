#!/usr/bin/env python3
"""
Network inputs for the DPU flow: every cached image resized to 224 x 224 and z-scored exactly as in
week-2 training (train_cnn.SliceDataset, evaluation mode), with the mean / std stored in the chosen
model's model.pt. Single channel, float16 (the 3-channel copy is made where the tensor is fed).

Usage (the repository root folder, normal conda env):
  python 11_fpga_parallel_core/prep_inputs.py [--model runs_holdout/resnet18/seed0/outer0] [--out vitis_ai_work]
Writes <out>/inputs_224.npy (3064 x 224 x 224 float16, about 300 MB), <out>/model.pt (copy),
<out>/sel_embeddings.npz (copy) and <out>/prep_info.json.
"""
import argparse
import json
import os
import shutil

import numpy as np

import _paths  # noqa: F401
from common import load_cache, load_manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs_holdout/resnet18/seed0/outer0")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", default="audit_out_v2/split_manifest.csv")
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--out", default="vitis_ai_work")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    ck = torch.load(os.path.join(a.model, "model.pt"), map_location="cpu", weights_only=False)
    mean, std = float(ck["mean"]), float(ck["std"])
    man, _ = load_manifest(a.manifest)
    images = load_cache(a.cache, man)
    os.makedirs(a.out, exist_ok=True)
    out = np.lib.format.open_memmap(os.path.join(a.out, "inputs_224.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(images), a.img, a.img))
    for s in range(0, len(images), 64):
        x = torch.from_numpy(np.asarray(images[s:s + 64], np.float32))[:, None]
        x = F.interpolate(x, size=(a.img, a.img), mode="bilinear", align_corners=False, antialias=True)[:, 0]
        out[s:s + len(x)] = ((x - mean) / (std + 1e-6)).numpy().astype(np.float16)
    out.flush()
    shutil.copy(os.path.join(a.model, "model.pt"), os.path.join(a.out, "model.pt"))
    shutil.copy(os.path.join(a.model, "sel_embeddings.npz"), os.path.join(a.out, "sel_embeddings.npz"))
    info = dict(model=a.model, arch=ck.get("arch"), mean=mean, std=std, n_images=len(images), img=a.img)
    json.dump(info, open(os.path.join(a.out, "prep_info.json"), "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
