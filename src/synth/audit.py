"""Shortcut audit: can a simple classifier tell synthetic tumors from real ones?

High AUC on easy features (edge sharpness, intensity histogram) means a segmenter could learn the
artefact instead of the anatomy. Report the AUC, then fix the blending (edge_sigma, intensity) if needed.

  python -m synth.audit --real data/real --synth data/synth
Both folders use the *_img.nii.gz / *_mask.nii.gz layout described in synth.train.
"""
import argparse

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from synth.train import load_pairs


def features(img, mask, channel=0, bins=8):
    """Edge sharpness + intensity histogram of the tumor, relative to surrounding tissue."""
    v = img[..., channel] if img.ndim == 4 else img
    # Crop to the tumor's bounding box (+ margin): the filters below are far too slow on whole volumes.
    idx = np.argwhere(mask > 0)
    lo, hi = np.maximum(idx.min(0) - 6, 0), idx.max(0) + 7
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    v, tumor = v[box], mask[box] > 0
    ring = binary_dilation(tumor, iterations=3) & ~tumor
    inner = tumor & ~binary_erosion(tumor, iterations=2)
    grad = np.sqrt(sum(g ** 2 for g in np.gradient(v.astype(np.float32))))
    ref = v[ring].mean() + 1e-6
    hist = np.histogram(v[tumor] / ref, bins=bins, range=(0, 3), density=True)[0]
    return np.r_[grad[inner].mean() / ref, v[tumor].std() / ref, v[tumor].mean() / ref, hist]


def audit(real, synth, max_per_group=40, seed=0):
    """AUC of a cross-validated classifier; uses at most max_per_group cases per class (loading is the slow part)."""
    rng = np.random.default_rng(seed)
    pick = lambda g: [g[i] for i in rng.permutation(len(g))[:max_per_group]]
    real, synth = pick(real), pick(synth)
    X = []
    for k, (i, m) in enumerate(real + synth):
        img = nib.load(i)
        v = np.asarray(img.dataobj[..., 0] if len(img.shape) == 4 else img.dataobj, dtype=np.float32)  # first channel only
        X.append(features(v, np.asarray(nib.load(m).dataobj)))
        print(f"\rfeatures {k + 1}/{len(real) + len(synth)}", end="", flush=True)
    print()
    X = np.array(X)
    y = np.r_[np.zeros(len(real)), np.ones(len(synth))]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    p = cross_val_predict(LogisticRegression(max_iter=1000, class_weight="balanced"), X, y, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--real", required=True); a.add_argument("--synth", required=True)
    a.add_argument("--max-per-group", type=int, default=40)
    a = a.parse_args(argv)
    auc = audit(load_pairs(a.real), load_pairs(a.synth), a.max_per_group)
    print(f"real-vs-synthetic AUC = {auc:.3f}  (0.5 = indistinguishable, 1.0 = trivially separable)")


if __name__ == "__main__":
    main()
