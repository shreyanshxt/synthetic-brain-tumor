"""CarveMix baseline (Zhang et al., MICCAI 2021): carve a real tumor with a random margin and paste it into a healthy brain.

Unlike synth.tumor, nothing is generated: the tumor and its surroundings are copied voxel for voxel from a real
training case (at its own location, since both scans are on the BraTS grid) and rescaled to the healthy brain's
intensity. The ROI is the tumor grown or shrunk by a random distance c, as in the paper: c < 0 cuts into the tumor,
c > 0 brings some of the donor's surrounding tissue along. Only the training pool is used, never test cases.

With --blend SIGMA it is instead plain copy-paste with blending: only the tumor is pasted (no margin) and its
boundary is feathered into the healthy tissue with a Gaussian alpha of width SIGMA voxels.

  python -m synth.carvemix --real data/real --healthy data/healthy --n 100 --out data/synth_carvemix --seed 0
  python -m synth.carvemix --real data/real --healthy data/healthy --n 100 --out data/synth_blend --seed 0 --blend 2
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from synth.tumor import brain_mask


def carvemix(healthy, donor_img, donor_mask, rng, max_margin=5.0):
    """healthy, donor_img: (X,Y,Z) on the same grid; donor_mask: BraTS labels. Returns (image, mask)."""
    tumor = donor_mask > 0
    inside, outside = distance_transform_edt(tumor), distance_transform_edt(~tumor)
    c = rng.uniform(-0.5 * inside.max(), max_margin)  # signed distance threshold, as in CarveMix
    brain = brain_mask(healthy)
    roi = (outside - inside <= c) & brain
    scale = np.percentile(healthy[brain], 99) / max(np.percentile(donor_img[brain_mask(donor_img)], 99), 1e-6)
    out = healthy.astype(np.float32).copy()
    out[roi] = donor_img[roi] * scale
    mask = np.where(roi, donor_mask, 0).astype(np.uint8)
    return out, mask


def blend_paste(healthy, donor_img, donor_mask, sigma=2.0):
    """Copy-paste baseline: paste the real tumor alone, feathered over ~sigma voxels outside its boundary."""
    brain = brain_mask(healthy)
    tumor = (donor_mask > 0) & brain
    alpha = np.clip(2 * gaussian_filter(tumor.astype(np.float32), sigma), 0, 1) * brain  # 1 inside, fades outside
    scale = np.percentile(healthy[brain], 99) / max(np.percentile(donor_img[brain_mask(donor_img)], 99), 1e-6)
    out = (1 - alpha) * healthy + alpha * donor_img * scale
    return out.astype(np.float32), np.where(tumor, donor_mask, 0).astype(np.uint8)


def main(argv=None):
    from synth.train import load_pairs, split_real, train_subset
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--real", required=True, help="folder of single-channel BraTS *_img / *_mask pairs")
    a.add_argument("--healthy", required=True, help="folder of healthy scans on the BraTS grid")
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--blend", type=float, default=0, help="copy-paste with Gaussian blending of this width instead of CarveMix")
    a.add_argument("--exclude-test", type=float, default=0.2, help="synth.train's test fraction, left out as donors")
    a.add_argument("--donor-fraction", type=float, default=None,
                   help="use only the real cases that synth.train would give a run with this fraction and --donor-seed")
    a.add_argument("--donor-seed", type=int, default=0)
    a = a.parse_args(argv)
    donors = split_real(load_pairs(a.real), a.exclude_test)[1] if a.exclude_test else load_pairs(a.real)
    if a.donor_fraction is not None:
        donors = train_subset(donors, a.donor_fraction, a.donor_seed)
    healthy = sorted(p for p in Path(a.healthy).glob("*.nii*"))
    assert healthy, f"no healthy scans in {a.healthy}"
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        h = nib.load(healthy[i % len(healthy)])
        d_img, d_msk = donors[rng.integers(len(donors))]
        args = np.squeeze(h.get_fdata()), np.squeeze(nib.load(d_img).get_fdata()), np.asarray(nib.load(d_msk).dataobj)
        vol, mask = blend_paste(*args, a.blend) if a.blend else carvemix(*args, rng)
        stem = healthy[i % len(healthy)].name.split(".")[0]
        nib.save(nib.Nifti1Image(vol, h.affine, h.header), out / f"{stem}_carve{i:03d}_img.nii.gz")
        nib.save(nib.Nifti1Image(mask, h.affine), out / f"{stem}_carve{i:03d}_mask.nii.gz")
    print(f"wrote {a.n} {'blended copy-paste' if a.blend else 'CarveMix'} cases to {out}")


if __name__ == "__main__":
    main()
