"""Turn IXI (or any non-skull-stripped) healthy scans into BraTS-like healthy scans for synth.generate.

For each input scan: (1) skull-strip with HD-BET, (2) affine-register to a BraTS reference image of the
same modality, which also resamples it to the BraTS grid (240x240x155, 1 mm). The output is a single-channel
volume, so run the real data with the same channel:

  pip install hd-bet antspyx   # weights: see synth.hdbet_weights (installed automatically)
  python -m synth.prepare_ixi --input IXI-T1/ --reference data/real/BraTS_case_img.nii.gz --ref-channel 0 --out data/healthy/
  python -m synth.prepare_brats ... --channels t1        # real data: same single channel
  python -m synth.generate --input data/healthy/IXI002-Guys-0828-T1.nii.gz --n 100 --out data/synth ...

--ref-channel is the index of the matching modality in the 4-channel reference (t1=0, t1ce=1, t2=2, flair=3), or
-1 if the reference is already single-channel. Check the first result visually before running a whole folder.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import ants
import nibabel as nib
import numpy as np

from synth.hdbet_weights import ensure_weights


def register_to_reference(moving_path, ref_img, out_path):
    """Affine-register a skull-stripped scan to the reference; the output is on the reference grid."""
    moving = ants.image_read(str(moving_path))
    fixed = ants.from_numpy(ref_img.get_fdata().astype(np.float32), spacing=tuple(ref_img.header.get_zooms()[:3]))
    fwd = ants.registration(fixed=fixed, moving=moving, type_of_transform="Affine")["warpedmovout"]
    data = fwd.numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(data, ref_img.affine), out_path)
    return data


def load_reference(path, channel):
    img = nib.load(path)
    if len(img.shape) == 4:
        data = np.asarray(img.dataobj[..., channel if channel >= 0 else 0], dtype=np.float32)
        return nib.Nifti1Image(data, img.affine)
    return img


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--input", required=True, help="one .nii/.nii.gz scan or a folder of them")
    a.add_argument("--reference", required=True, help="BraTS image (.nii.gz) of the same modality to register onto")
    a.add_argument("--ref-channel", type=int, default=-1)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cuda", help="cuda or cpu for HD-BET")
    a.add_argument("--max-cases", type=int, default=None)
    a = a.parse_args(argv)

    src = Path(a.input)
    files = sorted(src.glob("*.nii*")) if src.is_dir() else [src]
    files = files[: a.max_cases]
    if not files:
        raise FileNotFoundError(f"no NIfTI files in {src}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = load_reference(a.reference, a.ref_channel)
    ensure_weights()  # hd-bet's own download is Zenodo-only and often gets 403 on Colab

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bet_in, bet_out = tmp / "in", tmp / "bet"
        bet_in.mkdir()
        for f in files:  # HD-BET wants .nii.gz inputs
            nib.save(nib.load(f), bet_in / (f.name.split(".")[0] + ".nii.gz"))
        subprocess.run(["hd-bet", "-i", str(bet_in), "-o", str(bet_out), "-device", a.device], check=True)
        for f in sorted(bet_out.glob("*.nii.gz")):
            if f.name.endswith("_bet.nii.gz"):  # skip masks if the HD-BET version writes them next to the images
                continue
            register_to_reference(f, ref, out / f.name)
            print("wrote", out / f.name, flush=True)


if __name__ == "__main__":
    main()
