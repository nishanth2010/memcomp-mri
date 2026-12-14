#!/usr/bin/env python3
"""
E12, step 2: screen an external set against ALL 3,064 Figshare images, and group near-identical images inside
the external set into pseudo-patients.

Why: many public brain-tumour sets re-use Figshare slices (the Kaggle 'Brain Tumor MRI Dataset' is built from
Figshare, SARTAJ and Br35H; BRISC 2025 was collated from public sets). A slice that is also in Figshare is not
external, and a slice of a Figshare patient is patient leakage. Copies are usually re-encoded (JPEG), resized
or cropped, so an exact hash is not enough.

For every image both sides are cropped to the head (foreground bounding box) and resized to 128 x 128. Then
  1. retrieval: the --topk nearest Figshare images by (a) a 32 x 32 thumbnail and (b) the embedding of a
     trained week-4 CNN, each with the external image as is and mirrored left-right;
  2. verification: SSIM and pixel correlation with each candidate (week-2 verify_duplicates.ssim);
  3. an external image is REMOVED when its best SSIM >= --ssim-remove or its best correlation >= --corr-remove.
The thresholds are deliberately conservative (a false removal costs one test image; a missed copy inflates the
external result). The report lists how many were removed, per class, and the SSIM histogram; montages show
the closest pairs around the threshold for a check by eye.
Inside the external set, pairs with SSIM >= --ssim-group are joined (union-find) into pseudo-patients, so the
calibration / test split of E12b never puts two near-identical slices on both sides.

Usage (the repository root):  python 13_external_validation_bench/ext_screen.py --name bdneuro
Writes external/<name>/screen.csv, screen_report.md, screen_pairs_*.png
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import _paths  # noqa: F401
from common import load_cache, load_manifest
from figshare_io import DSU
from verify_duplicates import corr, ssim

LAB = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def head_crop(img, size=128, thr=0.1):
    """Crop to the bounding box of the head (pixels above thr after light smoothing), resize to size x size."""
    from scipy.ndimage import uniform_filter
    from prepare_cache import resize
    x = np.asarray(img, np.float32)
    m = uniform_filter(x, 5) > thr
    if m.sum() < 0.02 * m.size:
        box = x
    else:
        r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        box = x[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    return resize(np.ascontiguousarray(box), size, 1).astype(np.float32)


def crops(images, size=128):
    return np.stack([head_crop(im, size) for im in images])


def thumbs(cr):
    from prepare_cache import resize
    t = np.stack([resize(c, 32, 1) for c in cr]).reshape(len(cr), -1).astype(np.float64)
    t -= t.mean(1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return t


def cnn_embed(model_dir, cr, device):
    import torch
    import torch.nn.functional as F
    import train_cnn as T
    ck = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)
    net = T.Net(ck["arch"], False)
    net.load_state_dict(ck["state_dict"])
    net = net.to(device).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(cr), 64):
            x = torch.from_numpy(cr[s:s + 64])[:, None]
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = ((x - ck["mean"]) / (ck["std"] + 1e-6)).expand(-1, 3, -1, -1).to(device)
            out.append(net.embed(x).float().cpu().numpy())
    e = np.concatenate(out).astype(np.float64)
    e -= e.mean(0, keepdims=True)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def topk(A, B, k):
    """Indices of the k most similar rows of B for every row of A (cosine; rows are unit length)."""
    out = []
    for s in range(0, len(A), 512):
        S = A[s:s + 512] @ B.T
        out.append(np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k])
    return np.concatenate(out)


def montage(rows, ext_cr, fig_cr, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    if n == 0:
        return
    fig, ax = plt.subplots(n, 2, figsize=(4.2, 2.1 * n))
    ax = np.atleast_2d(ax)
    for r, row in enumerate(rows.itertuples(index=False)):
        e = ext_cr[row.index][:, ::-1] if row.flip else ext_cr[row.index]
        ax[r, 0].imshow(e, cmap="gray", vmin=0, vmax=1)
        ax[r, 1].imshow(fig_cr[row.fig_index], cmap="gray", vmin=0, vmax=1)
        ax[r, 0].set_title(f"ext {row.index} ({LAB[row.label]})", fontsize=7)
        ax[r, 1].set_title(f"figshare {row.fig_file} ({LAB[row.fig_label]}) ssim {row.ssim:.2f} r {row.corr:.2f}", fontsize=7)
        for a_ in ax[r]:
            a_.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ext", default="external")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--manifest", default="audit_out_v2/split_manifest.csv")
    ap.add_argument("--model", default="runs_holdout/resnet18/seed0/outer0", help="CNN used for retrieval only")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ssim-remove", type=float, default=0.75)
    ap.add_argument("--corr-remove", type=float, default=0.97, help="also remove if r >= this and SSIM >= ssim-remove - 0.15")
    ap.add_argument("--ssim-group", type=float, default=0.75)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    od = os.path.join(a.ext, a.name)
    idx = pd.read_csv(os.path.join(od, "index.csv"))
    ext = np.load(os.path.join(od, "images_256.npy"))
    man, _ = load_manifest(a.manifest)
    fig = load_cache(a.cache, man)
    print(f"{a.name}: {len(ext)} external images vs {len(fig)} Figshare images", flush=True)
    fcr, ecr = crops(fig), crops(ext)
    ecr_f = ecr[:, :, ::-1].copy()
    print("crops done; retrieval", flush=True)
    ft, et, etf = thumbs(fcr), thumbs(ecr), thumbs(ecr_f)
    fe = cnn_embed(a.model, fcr, dev)
    ee, eef = cnn_embed(a.model, ecr, dev), cnn_embed(a.model, ecr_f, dev)
    cand = [np.concatenate([topk(et, ft, a.topk), topk(ee, fe, a.topk)], 1),
            np.concatenate([topk(etf, ft, a.topk), topk(eef, fe, a.topk)], 1)]
    rows = []
    for i in range(len(ext)):
        best = (-1.0, -1.0, -1, False)
        for flip, cimg in ((False, ecr[i]), (True, ecr_f[i])):
            for j in np.unique(cand[int(flip)][i]):
                s = ssim(cimg, fcr[j])
                if s > best[0]:
                    best = (s, corr(cimg, fcr[j]), int(j), flip)
        s, r, j, flip = best
        rows.append(dict(index=i, file=idx.file[i], label=int(idx.label[i]), fig_index=j, fig_file=man.file[j],
                         fig_label=int(man.label[j]), fig_group=man.group_id[j], ssim=s, corr=r, flip=flip))
        if (i + 1) % 500 == 0:
            print(f"  screened {i + 1}/{len(ext)}", flush=True)
    df = pd.DataFrame(rows)
    df["removed"] = (df.ssim >= a.ssim_remove) | ((df["corr"] >= a.corr_remove) & (df.ssim >= a.ssim_remove - 0.15))
    # ---- pseudo-patients inside the external set (kept images only)
    keep = np.flatnonzero(~df.removed.to_numpy())
    dsu = DSU(list(keep))
    if len(keep) > 1:
        nb = np.concatenate([topk(et[keep], et[keep], min(a.topk + 1, len(keep))),
                             topk(ee[keep], ee[keep], min(a.topk + 1, len(keep)))], 1)
        for u, i in enumerate(keep):
            for v in np.unique(nb[u]):
                j = keep[v]
                if j > i and ssim(ecr[i], ecr[j]) >= a.ssim_group:
                    dsu.union(i, j)
    df["group"] = -1
    df.loc[keep, "group"] = [dsu.find(i) for i in keep]
    df.to_csv(os.path.join(od, "screen.csv"), index=False)
    # ---- report
    kept = df[~df.removed]
    gs = kept.groupby("group").size()
    L = [f"# Screen of '{a.name}' against Figshare", "",
         f"- External tumour images: {len(df)}",
         f"- **Removed as Figshare copies or near copies: {int(df.removed.sum())}** ({df.removed.mean():.1%}); "
         f"rule SSIM >= {a.ssim_remove}, or r >= {a.corr_remove} with SSIM >= {a.ssim_remove - 0.15:.2f}; head crop, also mirrored",
         f"- Of the removed, label agrees with the Figshare match: {(df[df.removed].label == df[df.removed].fig_label).mean():.0%}"
         if df.removed.any() else "- No copies found",
         f"- Kept: {len(kept)} images in {len(gs)} pseudo-patient groups (near-identical slices joined at SSIM >= {a.ssim_group}; "
         f"largest group {int(gs.max()) if len(gs) else 0})", "",
         "| Class | Images | Removed | Kept | Kept groups |", "|---|---|---|---|---|"]
    for lab, name in LAB.items():
        g = df[df.label == lab]
        L.append(f"| {name} | {len(g)} | {int(g.removed.sum())} | {int((~g.removed).sum())} | "
                 f"{kept[kept.label == lab].group.nunique()} |")
    hist = np.histogram(df.ssim, bins=[-1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.01])[0]
    L += ["", "Best SSIM to any Figshare image (histogram):", "",
          "| <0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.75 | 0.75-0.8 | 0.8-0.9 | 0.9-0.95 | >=0.95 |",
          "|" + "---|" * 10, "| " + " | ".join(str(int(h)) for h in hist) + " |", "",
          "Images that would be removed at other SSIM thresholds (sensitivity):", "",
          "| SSIM >= | " + " | ".join(str(t) for t in (0.6, 0.7, 0.75, 0.8, 0.9)) + " |", "|---|" + "---|" * 5,
          "| removed | " + " | ".join(str(int((df.ssim >= t).sum())) for t in (0.6, 0.7, 0.75, 0.8, 0.9)) + " |", "",
          "Check by eye: screen_pairs_removed_lowest.png (removed pairs closest to the threshold) and "
          "screen_pairs_kept_highest.png (kept pairs closest to the threshold). If kept pairs look like the same slice, "
          "lower --ssim-remove and run this step again."]
    montage(df[df.removed].sort_values("ssim").head(12), ecr, fcr, os.path.join(od, "screen_pairs_removed_lowest.png"),
            "Removed, lowest SSIM (left external, right Figshare)")
    montage(df[~df.removed].sort_values("ssim", ascending=False).head(12), ecr, fcr,
            os.path.join(od, "screen_pairs_kept_highest.png"), "Kept, highest SSIM (left external, right Figshare)")
    open(os.path.join(od, "screen_report.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(removed=int(df.removed.sum()), kept=int(len(kept)), groups=int(len(gs))),
              open(os.path.join(od, "screen_summary.json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
