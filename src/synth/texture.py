"""Tumor appearance learned from real tumors: mean level, contrast and texture spectrum of each layer.

Shapes get their frequencies from real tumors (synth.shapes); this does the same for intensity. From real
BraTS cases it measures, per layer (necrotic core, edema, enhancing tumor), how far the layer's mean sits from
normal brain tissue and how much it varies, both in units of the brain's 99th-percentile intensity, plus the
radially averaged 3D power spectrum of the tumor's intensity texture. insert_tumor then paints each layer at the
real level and adds a random texture with the real spectrum (optionally only one band of it).

  python -m synth.texture --real data/real --out texture_bank.npz --channel 0 --exclude-test 0.2
"""
import argparse
from pathlib import Path

import numpy as np

LAYERS = ((1,), (2,), (3, 4))  # BraTS labels: necrotic core, edema, enhancing tumor (4 in BraTS 2021, 3 if remapped)
N_BINS = 16                    # radial frequency bins over 0..0.5 cycles/voxel


def radial_k(shape):
    """|k| in cycles/voxel for every coefficient of rfftn(shape)."""
    axes = [np.fft.fftfreq(n) for n in shape[:-1]] + [np.fft.rfftfreq(shape[-1])]
    return np.sqrt(sum(g ** 2 for g in np.meshgrid(*axes, indexing="ij")))


def case_stats(img, mask):
    """(shift (3,), contrast (3,), power (N_BINS,)) for one case, or None when it has no tumor."""
    brain = img > 0
    whole = mask > 0
    if not whole.any() or not (brain & ~whole).any():
        return None
    v = img / np.percentile(img[brain], 99)
    normal = np.median(v[brain & ~whole])
    shift, contrast = np.full(3, np.nan), np.full(3, np.nan)
    resid = np.zeros_like(v)
    for i, labs in enumerate(LAYERS):
        layer = np.isin(mask, labs)
        if layer.sum() > 10:
            shift[i], contrast[i] = v[layer].mean() - normal, v[layer].std()
            resid[layer] = v[layer] - v[layer].mean()  # texture only: each layer's own level removed
    box = tuple(slice(a.min(), a.max() + 1) for a in np.nonzero(whole))
    r = resid[box]
    # shortcut: the tumor's outline adds some power; fine for comparing bands, use a windowed estimate for absolute spectra
    p = np.abs(np.fft.rfftn(r)) ** 2
    k = radial_k(r.shape)
    edges = np.linspace(0, 0.5, N_BINS + 1)
    power = np.array([p[(k >= a) & (k < b)].mean() if ((k >= a) & (k < b)).any() else 0 for a, b in zip(edges[:-1], edges[1:])])
    power[0] = 0  # no DC: levels come from shift
    return shift, contrast, power / max(power.sum(), 1e-12)


def fit_texture(pairs, channel=0):
    import nibabel as nib
    rows = []
    for img_p, mask_p in pairs:
        img = np.asarray(nib.load(img_p).dataobj, dtype=np.float32)
        img = img[..., channel] if img.ndim == 4 else img
        out = case_stats(img, np.asarray(nib.load(mask_p).dataobj))
        if out is not None:
            rows.append(out)
    if not rows:
        raise ValueError("no usable tumors found")
    shift, contrast, power = (np.array(x) for x in zip(*rows))
    edges = np.linspace(0, 0.5, N_BINS + 1)
    return dict(shift=np.nanmedian(shift, 0), contrast=np.nanmedian(contrast, 0), power=power.mean(0),
                k=(edges[:-1] + edges[1:]) / 2, n_cases=len(rows))


def random_texture(rng, shape, bank, band=()):
    """Zero-mean, unit-std random field whose radial power spectrum follows bank['power'].

    band: (lo, hi) in cycles/voxel (0..0.5) to keep; empty = all. A band with no power gives a zero field.
    """
    k = radial_k(shape)
    amp = np.sqrt(np.interp(k, bank["k"], bank["power"], left=0, right=0))
    amp.flat[0] = 0
    if band:
        amp[(k < band[0]) | (k > band[1])] = 0
    f = np.fft.irfftn(np.fft.rfftn(rng.standard_normal(shape)) * amp, shape, axes=tuple(range(len(shape))))
    return f / f.std() if f.std() > 0 else f


def load_texture(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main(argv=None):
    from synth.train import load_pairs, split_real
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--real", required=True, help="folder of *_img / *_mask pairs (synth.prepare_brats)")
    a.add_argument("--out", required=True, help="output .npz")
    a.add_argument("--channel", type=int, default=0, help="image channel to measure (the one the healthy scans match)")
    a.add_argument("--exclude-test", type=float, default=0.2,
                   help="leave out synth.train's test split (same fraction as its test_frac); 0 = use every case")
    a.add_argument("--max-cases", type=int, default=None)
    a = a.parse_args(argv)
    pairs = load_pairs(a.real)
    if a.exclude_test:
        pairs = split_real(pairs, a.exclude_test)[1]
    bank = fit_texture(pairs[: a.max_cases], a.channel)
    np.savez(a.out, **bank)
    print(f"fitted {bank['n_cases']} cases -> {a.out}")
    print("level vs normal tissue (necrosis, edema, enhancing):", np.round(bank["shift"], 3))
    print("contrast (std):", np.round(bank["contrast"], 3))


if __name__ == "__main__":
    main()
