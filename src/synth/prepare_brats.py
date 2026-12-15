"""Convert BraTS 2021 case folders into the *_img.nii.gz / *_mask.nii.gz layout used by synth.train and synth.audit.

  python -m synth.prepare_brats --brats BraTS2021_Training_Data --out data/real --max-cases 100
  python -m synth.prepare_brats ... --channels flair      # match single-channel healthy scans

Each case folder holds {case_name}_{t1,t1ce,t2,flair,seg} with either .nii or .nii.gz extension.
The image is saved as (X, Y, Z, C); the mask keeps its label values (any value > 0 is tumor).
"""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np

def find_file(case_dir, prefix, ext_options=(".nii.gz", ".nii")):
    for ext in ext_options:
        path = case_dir / f"{prefix}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find file with prefix '{prefix}' and extensions {ext_options} in {case_dir}")

def prepare(brats, out, channels=("t1", "t1ce", "t2", "flair"), max_cases=None):
    cases = sorted(p for p in Path(brats).iterdir() if p.is_dir())[:max_cases]
    if not cases:
        raise FileNotFoundError(f"no case folders in {brats}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        chans = [nib.load(find_file(c, f"{c.name}_{ch}")) for ch in channels]
        img = np.stack([np.asarray(x.dataobj, dtype=np.float32) for x in chans], axis=-1)
        nib.save(nib.Nifti1Image(img, chans[0].affine), out / f"{c.name}_img.nii.gz")
        seg_path = find_file(c, f"{c.name}_seg")
        seg = nib.load(seg_path)
        nib.save(nib.Nifti1Image(np.asarray(seg.dataobj, dtype=np.uint8), seg.affine), out / f"{c.name}_mask.nii.gz")
    return len(cases)

def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--brats", required=True, help="folder of BraTS case folders")
    a.add_argument("--out", required=True)
    a.add_argument("--channels", nargs="+", default=["t1", "t1ce", "t2", "flair"])
    a.add_argument("--max-cases", type=int, default=None)
    a = a.parse_args(argv)
    print(f"wrote {prepare(a.brats, a.out, a.channels, a.max_cases)} cases to {a.out}")

if __name__ == "__main__":
    main()