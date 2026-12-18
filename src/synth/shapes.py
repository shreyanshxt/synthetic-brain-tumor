"""Tumor shapes learned from real tumor masks.

Each real tumor is turned into a radial map: seen from its centre, how far each layer reaches in
every direction (necrotic core, tumor core, whole tumor including edema). Each map is split into
frequencies with spherical harmonics, from degree 0 (overall size) to high degrees (lobes, spikes).
New shapes start from a randomly rotated real tumor and replace part of its coefficients with fresh
random ones that have the same power at every degree as real tumors. The result is a new boundary
with the irregularity of real ones, which insert_tumor paints back into the volume.

Build a bank from real masks (*_mask.nii.gz from synth.prepare_brats):
  python -m synth.shapes --masks data/real --out my_bank.npz
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import label, map_coordinates
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y

DEFAULT_BANK = Path(__file__).with_name("shape_bank.npz")
DEGREE = 10            # highest spherical-harmonic degree kept
LAYERS = ("necrosis", "core", "whole")
GRID = (91, 181)       # (polar, azimuth) lookup grid used to paint a shape into a volume


def fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    polar, azim = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(polar), np.sin(polar) * np.sin(azim), np.sin(polar) * np.cos(azim)], 1)


def sh_basis(dirs, degree=DEGREE):
    """Real spherical harmonics at unit vectors dirs (N, 3) given as (z, y, x). Returns (N, (degree+1)**2)."""
    polar = np.arccos(np.clip(dirs[:, 0], -1, 1))
    azim = np.arctan2(dirs[:, 1], dirs[:, 2])
    cols = []
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), polar, azim)
            cols.append(y.real if m == 0 else np.sqrt(2) * (y.imag if m < 0 else y.real))
    return np.stack(cols, 1)


def degree_of_coef(degree=DEGREE):
    return np.repeat(np.arange(degree + 1), 2 * np.arange(degree + 1) + 1)


def radial_maps(mask, necrosis_labels=(1,), core_labels=(1, 3, 4), n_dirs=642, min_core_voxels=200):
    """Radius of each layer of the largest tumor in mask, in every direction from the core's centre.

    Returns (radii (3, n_dirs) in voxels, dirs) or None when the tumor core is too small to use.
    """
    whole = mask > 0
    comp, n = label(whole)
    if n == 0:
        return None
    biggest = comp == (np.bincount(comp.ravel())[1:].argmax() + 1)
    core = biggest & np.isin(mask, core_labels)
    if core.sum() < min_core_voxels:
        return None
    layers = [biggest & np.isin(mask, necrosis_labels), core, biggest]
    centre = np.argwhere(core).mean(0)
    dirs = fibonacci_sphere(n_dirs)
    t = np.arange(0, np.linalg.norm(mask.shape), 0.5)
    pts = centre[:, None, None] + dirs.T[:, :, None] * t  # (3, n_dirs, steps)
    radii = []
    for layer in layers:
        inside = map_coordinates(layer.astype(np.float32), pts.reshape(3, -1), order=0).reshape(len(dirs), len(t)) > 0
        # Furthest point of the layer along each ray (outer envelope for non-star-shaped tumors).
        radii.append(np.where(inside.any(1), t[len(t) - 1 - np.argmax(inside[:, ::-1], 1)] + 0.5, 0.0))
    return np.array(radii), dirs


def fit_bank(mask_paths, **kw):
    """SH coefficients (n_tumors, 3, n_coef) of every usable tumor, normalised by its core's mean radius."""
    import nibabel as nib
    basis, coefs, sizes = None, [], []
    for p in mask_paths:
        out = radial_maps(np.asarray(nib.load(p).dataobj).astype(np.uint8), **kw)
        if out is None:
            continue
        radii, dirs = out
        if basis is None:
            basis = sh_basis(dirs)
        scale = radii[1].mean()
        coefs.append(np.linalg.lstsq(basis, (radii / scale).T, rcond=None)[0].T)
        sizes.append(scale)
    if not coefs:
        raise ValueError("no usable tumors found in the masks")
    return np.array(coefs, np.float32), np.array(sizes, np.float32)


@lru_cache(maxsize=4)
def load_bank(path):
    with np.load(DEFAULT_BANK if path == "default" else path) as z:
        return z["coefs"]


def renew(coefs, bank, novelty, rng, band=()):
    """Mix a tumor's SH coefficients with fresh random ones that carry the bank's power at every degree.

    band: (lo, hi) inclusive degrees to renew; empty = every degree from 1 up. Degree 0 (size) is always kept,
    and so is every degree outside the band, so band=(1, 3) changes only coarse shape and (7, 10) only fine lobes.
    """
    deg = degree_of_coef(int(np.sqrt(coefs.shape[1])) - 1)
    power = np.stack([(bank[:, :, deg == l] ** 2).mean((0, 2)) for l in range(deg.max() + 1)], 1)[:, deg]
    fresh = rng.standard_normal(coefs.shape) * np.sqrt(power)
    lo, hi = band or (1, deg.max())
    sel = (deg >= max(lo, 1)) & (deg <= hi)
    return np.where(sel, np.sqrt(1 - novelty) * coefs + np.sqrt(novelty) * fresh, coefs)


def sample_shape(rng, bank, mean_radius, novelty, degrees=(1, DEGREE), band=()):
    """Radius lookup grids (3, *GRID) in voxels for a new shape.

    degrees = (lo, hi): keep only those degrees (plus degree 0, the size) and zero the rest, a band-pass filter.
    band: renew only these degrees with shape_novelty, keeping the real tumor's others (see renew).
    """
    coefs = bank[rng.integers(len(bank))].astype(np.float64)
    deg = degree_of_coef(int(np.sqrt(coefs.shape[1])) - 1)
    mix = renew(coefs, bank, novelty, rng, band)
    mix[:, (deg > 0) & ((deg < degrees[0]) | (deg > degrees[1]))] = 0

    polar, azim = np.linspace(0, np.pi, GRID[0]), np.linspace(-np.pi, np.pi, GRID[1])
    p, a = np.meshgrid(polar, azim, indexing="ij")
    dirs = np.stack([np.cos(p), np.sin(p) * np.sin(a), np.sin(p) * np.cos(a)], -1).reshape(-1, 3)
    dirs = Rotation.random(rng=rng).apply(dirs)  # random orientation
    radii = (sh_basis(dirs, int(deg.max())) @ mix.T).T.reshape(3, *GRID)
    radii = np.clip(radii, 0, None) * mean_radius / max(radii[1].mean(), 1e-6)
    radii[0] = np.minimum(radii[0], radii[1])  # keep the layers nested
    radii[2] = np.maximum(radii[2], radii[1])
    return radii


def layer_masks(shape, centre, radii):
    """Boolean (3, *shape) masks: voxel inside a layer when its distance from centre <= that layer's radius."""
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    dz, dy, dx = (g - c for g, c in zip(grid, centre))
    dist = np.sqrt(dz ** 2 + dy ** 2 + dx ** 2)
    pi = np.rint(np.arccos(np.clip(dz / np.maximum(dist, 1e-6), -1, 1)) / np.pi * (GRID[0] - 1)).astype(int)
    ai = np.rint((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * (GRID[1] - 1)).astype(int)
    return dist[None] <= radii[:, pi, ai]


def main(argv=None):
    a = argparse.ArgumentParser(description="Build a tumor shape bank from real tumor masks.")
    a.add_argument("--masks", required=True, help="folder of *_mask.nii.gz files")
    a.add_argument("--out", required=True, help="output .npz")
    a.add_argument("--necrosis-labels", type=int, nargs="+", default=[1], help="BraTS 2021: 1")
    a.add_argument("--core-labels", type=int, nargs="+", default=[1, 3, 4], help="BraTS 2021: 1 4 (3 if remapped)")
    a = a.parse_args(argv)
    paths = sorted(Path(a.masks).glob("*_mask.nii*"))
    coefs, sizes = fit_bank(paths, necrosis_labels=tuple(a.necrosis_labels), core_labels=tuple(a.core_labels))
    np.savez_compressed(a.out, coefs=coefs, core_radius=sizes)
    print(f"fitted {len(coefs)} of {len(paths)} masks; core radius median {np.median(sizes):.1f} voxels -> {a.out}")


if __name__ == "__main__":
    main()
