"""Shared helpers for the week-2 scripts: manifest checks, cache loading and metrics."""
import hashlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

CLASS_NAMES = ["meningioma", "glioma", "pituitary"]  # label 1, 2, 3 -> class 0, 1, 2


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_manifest(path, expect_sha=None):
    """Read the frozen split and refuse to run if it does not match its checksum."""
    got = sha256_of(path)
    if expect_sha is None:
        side = os.path.join(os.path.dirname(os.path.abspath(path)), "split_manifest.sha256")
        if not os.path.exists(side):
            sys.exit(f"No split_manifest.sha256 next to {path}; pass --expect-sha")
        expect_sha = open(side).read().split()[0]
    if got != expect_sha:
        sys.exit(f"Manifest checksum mismatch!\n  file:     {got}\n  expected: {expect_sha}\n"
                 "The split was changed. Do not run experiments on it.")
    man = pd.read_csv(path, dtype={"pid": str, "exclude_reason": str}, keep_default_na=False)
    return man, got


def load_cache(cache_dir, man):
    idx = pd.read_csv(os.path.join(cache_dir, "index.csv"), dtype={"pid": str})
    if idx["file"].tolist() != man["file"].tolist():
        sys.exit("cache/index.csv rows do not match the manifest; rerun prepare_cache.py")
    images = np.load(os.path.join(cache_dir, "images_256.npy"))  # about 400 MB, kept in RAM
    return images


# ----------------------------------------------------------------------------- metrics
def ece_score(y, p, bins=15):
    conf = p.max(1)
    pred = p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(y, p):
    """y: int classes 0..2, p: (n, 3) probabilities."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 matthews_corrcoef, roc_auc_score)
    warnings.filterwarnings("ignore", module="sklearn")
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    pred = p.argmax(1)
    out = dict(n=int(len(y)),
               accuracy=accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
               balanced_accuracy=balanced_accuracy_score(y, pred),
               mcc=matthews_corrcoef(y, pred),
               ece=ece_score(y, p))
    try:
        out["auc_ovr_macro"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        out["auc_ovr_macro"] = float("nan")
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f"sens_{name}"] = tp / (tp + fn) if tp + fn else float("nan")
        out[f"spec_{name}"] = tn / (tn + fp) if tn + fp else float("nan")
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def patient_level(df, unit="group_id"):
    """Average slice probabilities per patient. The patient unit is the manifest's group_id
    (PIDs of one person merged), so a person counts once."""
    g = df.groupby(unit).agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))
    return g.reset_index()


def bootstrap_ci(df, stat_fn, reps=1000, seed=0, unit="group_id"):
    """Patient-level bootstrap: resample patients with replacement, keep all their slices."""
    rng = np.random.default_rng(seed)
    pids = df[unit].unique()
    df = df.reset_index(drop=True)
    rows = {p: np.asarray(ix) for p, ix in df.groupby(unit).indices.items()}
    vals = []
    for _ in range(reps):
        pick = rng.choice(pids, size=len(pids), replace=True)
        vals.append(stat_fn(df.iloc[np.concatenate([rows[p] for p in pick])]))
    vals = pd.DataFrame(vals)
    return vals.quantile(0.025), vals.quantile(0.975)
