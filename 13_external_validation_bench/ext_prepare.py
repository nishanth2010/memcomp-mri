#!/usr/bin/env python3
"""
E12, step 1: read an external brain-tumour MRI set (a zip or a folder of images) into the same 256 x 256
cache format as the Figshare set (week-2 prepare_cache.py).

The class comes from the folder or file name (case-insensitive):
  glioma -> 2,  meningioma -> 1,  pituitary (incl. 'pituitary macroadenoma') -> 3   (Figshare label numbers)
  'no tumor', 'no_tumor', 'notumor', 'healthy', 'normal' -> skipped (not in the Figshare label space)
Images: .jpg .jpeg .png .bmp .tif .tiff (grey or colour; colour is converted to grey). Each image is scaled to
[0, 1] by its own 1st/99th percentiles and resized to 256 x 256, exactly as the Figshare cache.
Byte-identical files inside the set are kept once (counted in the report).

Usage (the repository root):  python 13_external_validation_bench/ext_prepare.py --name bdneuro --input external_raw/bdneuro.zip
Writes external/<name>/images_256.npy, index.csv (file, label, split folder, sha1), prepare_report.json
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from figshare_io import unpack
from prepare_cache import SIZE, resize, scale01

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SKIP = re.compile(r"no[ _-]?tumou?r|notumou?r|healthy|normal")
CLASSES = [(re.compile(r"glioma"), 2), (re.compile(r"meningioma"), 1), (re.compile(r"pituitary"), 3)]


def label_of(rel):
    s = rel.lower().replace("\\", "/")
    for part in reversed(s.split("/")):           # the closest folder (or the file name) decides
        if SKIP.search(part):
            return 0
        hits = [lab for rx, lab in CLASSES if rx.search(part)]
        if len(hits) == 1:
            return hits[0]
    return None


def split_of(rel):
    s = rel.lower()
    for k in ("train", "test", "val"):
        if re.search(rf"(^|/){k}", s):
            return k
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--input", required=True, help="zip file or folder")
    ap.add_argument("--out", default="external")
    a = ap.parse_args()
    od = os.path.join(a.out, a.name)
    os.makedirs(od, exist_ok=True)
    work = os.path.join(od, "_work")
    root = unpack(a.input, work)
    bases = [root] + ([os.path.join(work, "extracted_inner")] if os.path.isdir(os.path.join(work, "extracted_inner")) else [])
    files = []
    for base in bases:
        for d, _, fs in os.walk(base):
            for f in fs:
                if f.lower().endswith(EXT) and not f.startswith("._") and "__macosx" not in d.lower():
                    p = os.path.join(d, f)
                    files.append((p, os.path.relpath(p, base)))
    files.sort(key=lambda t: t[1])
    from PIL import Image
    rows, imgs, seen = [], [], {}
    cnt = dict(skipped_no_tumour=0, skipped_unknown_class=0, byte_duplicates=0, unreadable=0)
    unknown = set()
    for p, rel in files:
        lab = label_of(rel)
        if lab == 0:
            cnt["skipped_no_tumour"] += 1
            continue
        if lab is None:
            cnt["skipped_unknown_class"] += 1
            unknown.add(os.path.dirname(rel))
            continue
        raw = open(p, "rb").read()
        h = hashlib.sha1(raw).hexdigest()
        if h in seen:
            cnt["byte_duplicates"] += 1
            continue
        try:
            im = Image.open(p)
            im = im.convert("I;16") if im.mode in ("I;16", "I;16B", "I") else im.convert("L")
            x = np.asarray(im, np.float32)
        except Exception:
            cnt["unreadable"] += 1
            continue
        seen[h] = rel
        imgs.append(resize(scale01(x), SIZE, 1).astype(np.float16))
        rows.append(dict(index=len(rows), file=rel, label=lab, split=split_of(rel), sha1=h, orig_h=x.shape[0], orig_w=x.shape[1]))
    if not rows:
        sys.exit("No tumour images found. Check the folder names (glioma / meningioma / pituitary).")
    np.save(os.path.join(od, "images_256.npy"), np.stack(imgs))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, "index.csv"), index=False)
    rep = dict(name=a.name, input=a.input, images=len(df), per_class={int(k): int(v) for k, v in df.label.value_counts().items()},
               per_split={str(k): int(v) for k, v in df.split.value_counts().items()}, **cnt,
               unknown_folders=sorted(unknown)[:20])
    json.dump(rep, open(os.path.join(od, "prepare_report.json"), "w"), indent=1)
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
