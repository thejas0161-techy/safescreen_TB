"""Build the three simulated clinics + validation + test sets from the downloaded X-rays.

Clinic 1 = Montgomery (small clinic), Clinics 2 and 3 = two halves of Shenzhen.
Labels come from the file name suffix: _0 = normal, _1 = TB.

Usage:  python -m src.data_prep --root data/raw/kaggle_cxr
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

from . import config as C
from .preprocess import load_path


def find(root, key):
    out = []
    for p in glob.glob(os.path.join(str(root), "**", "*.png"), recursive=True):
        n = os.path.basename(p)
        if key in n and "mask" not in p.lower() and len(n) > 5 and n[-5] in "01":
            out.append((p, int(n[-5])))
    return sorted(out)


def split(items, seed=C.SEED):
    """60% train / 10% validation / 10% calibration (for conformal) / 20% test, stratified."""
    lab = lambda it: [l for _, l in it]
    tr, rest = train_test_split(items, test_size=0.40, stratify=lab(items), random_state=seed)
    te, rest2 = train_test_split(rest, test_size=0.50, stratify=lab(rest), random_state=seed)
    va, ca = train_test_split(rest2, test_size=0.50, stratify=lab(rest2), random_state=seed)
    return tr, va, ca, te


def arrays(items, source_id):
    x = np.array([load_path(p) for p, _ in items], dtype=np.uint8)
    y = np.array([l for _, l in items], dtype=np.int64)
    s = np.full(len(items), source_id, dtype=np.int64)
    return x, y, s


def save(name, parts):
    x = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    s = np.concatenate([p[2] for p in parts])
    np.savez_compressed(C.DATA_PROC / f"{name}.npz", x=x, y=y, s=s)
    return len(y), int(y.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.DATA_RAW / "kaggle_cxr"))
    a = ap.parse_args()

    mc, sz = find(a.root, "MCUCXR"), find(a.root, "CHNCXR")
    print(f"Found Montgomery: {len(mc)} (expect about 138) | Shenzhen: {len(sz)} (expect about 662)")
    if len(mc) < 10 or len(sz) < 10:
        raise SystemExit("Too few images found. Check --root points to the unzipped dataset folder.")

    mc_tr, mc_va, mc_ca, mc_te = split(mc)
    sz_tr, sz_va, sz_ca, sz_te = split(sz)
    rng = np.random.default_rng(C.SEED)
    sz_tr = list(sz_tr); rng.shuffle(sz_tr)
    half = len(sz_tr) // 2

    C.DATA_PROC.mkdir(parents=True, exist_ok=True)
    clinics = {"clinic1": [(mc_tr, 0)], "clinic2": [(sz_tr[:half], 1)], "clinic3": [(sz_tr[half:], 1)]}
    sizes = {}
    for name, [(items, sid)] in clinics.items():
        sizes[name] = save(name, [arrays(items, sid)])
    sizes["val"] = save("val", [arrays(mc_va, 0), arrays(sz_va, 1)])
    sizes["cal"] = save("cal", [arrays(mc_ca, 0), arrays(sz_ca, 1)])
    te_items = mc_te + sz_te
    sizes["test"] = save("test", [arrays(mc_te, 0), arrays(sz_te, 1)])

    meta = {
        "root": str(a.root),
        "synthetic": "synthetic" in str(a.root).lower(),
        "sizes_total_and_tb": sizes,
        "test_paths": [p for p, _ in te_items],
        "source_names": ["Montgomery", "Shenzhen"],
    }
    (C.DATA_PROC / "meta.json").write_text(json.dumps(meta, indent=2))
    for k, (n, tb) in sizes.items():
        print(f"  {k:8s} images={n:4d}  TB={tb:4d}  normal={n - tb:4d}")
    print("Saved to", C.DATA_PROC)


if __name__ == "__main__":
    main()
