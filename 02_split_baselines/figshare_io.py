"""Data-reading helpers copied unchanged from week1/audit_figshare.py, so week-2 scripts
read the .mat files and order them exactly as the audit did."""
import os
import re
import sys
import zipfile

import numpy as np

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


# ----------------------------------------------------------------------------- unpack
def unpack(src, work):
    """Extract src (zip or folder) into work; unzip nested zips. Return the root folder."""
    os.makedirs(work, exist_ok=True)
    if os.path.isfile(src) and src.lower().endswith(".zip"):
        root = os.path.join(work, "extracted")
        _safe_extract(src, root)
    elif os.path.isdir(src):
        root = src
    else:
        sys.exit(f"--input must be a .zip file or a folder: {src}")
    # Unzip any inner archives, repeating until none remain.
    done = set()
    while True:
        inner = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                 if f.lower().endswith(".zip") and os.path.join(d, f) not in done]
        if not inner:
            break
        for z in inner:
            target = os.path.join(work, "extracted_inner", os.path.splitext(os.path.basename(z))[0])
            _safe_extract(z, target)
            done.add(z)
    return root


def _safe_extract(zpath, target):
    os.makedirs(target, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            dest = os.path.realpath(os.path.join(target, m.filename))
            if not dest.startswith(os.path.realpath(target) + os.sep) and dest != os.path.realpath(target):
                raise RuntimeError(f"Unsafe path in {zpath}: {m.filename}")
        z.extractall(target)


def find_files(work, root):
    mats, cvind, readme = [], None, None
    for base in {root, work}:
        for d, _, fs in os.walk(base):
            for f in fs:
                p = os.path.join(d, f)
                fl = f.lower()
                if fl == "cvind.mat":
                    cvind = p
                elif fl.endswith(".mat") and not f.startswith("._"):
                    mats.append(p)
                elif fl.startswith("readme") and fl.endswith(".txt"):
                    readme = p
    # Deduplicate by basename (a folder input plus work dir could list a file twice).
    seen, uniq = set(), []
    for p in sorted(mats, key=_num_key):
        b = os.path.basename(p)
        if b not in seen:
            seen.add(b)
            uniq.append(p)
    return uniq, cvind, readme


def _num_key(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return (int(m.group(1)) if m else 10**9, os.path.basename(p))


# ----------------------------------------------------------------------------- read
def read_mat(path):
    """Return dict(label, pid, image, mask) or raise."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            g = f["cjdata"]
            label = int(np.array(g["label"]).ravel()[0])
            pid_raw = np.array(g["PID"]).ravel()
            pid = "".join(chr(int(c)) for c in pid_raw if int(c) != 0).strip()
            image = np.array(g["image"]).T          # MATLAB is column-major
            mask = np.array(g["tumorMask"]).T if "tumorMask" in g else None
            return dict(label=label, pid=pid, image=image, mask=mask)
    except OSError:
        pass  # not HDF5, so try the older MATLAB formats
    import scipy.io as sio
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    c = d["cjdata"]
    pid = c.PID if isinstance(c.PID, str) else "".join(map(str, np.atleast_1d(c.PID)))
    return dict(label=int(c.label), pid=str(pid).strip(), image=np.asarray(c.image),
                mask=np.asarray(c.tumorMask) if hasattr(c, "tumorMask") else None)


def read_cvind(path):
    try:
        import h5py
        with h5py.File(path, "r") as f:
            key = [k for k in f.keys() if not k.startswith("#")][0]
            return np.array(f[key]).ravel().astype(int)
    except OSError:
        import scipy.io as sio
        d = sio.loadmat(path, squeeze_me=True)
        key = [k for k in d if not k.startswith("__")][0]
        return np.asarray(d[key]).ravel().astype(int)


# ----------------------------------------------------------------------------- union-find
class DSU:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)
