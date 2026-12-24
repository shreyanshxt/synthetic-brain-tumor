"""Convert BraTS 2021 case folders into the *_img.nii.gz / *_mask.nii.gz layout used by synth.train and synth.audit.

  python -m synth.prepare_brats --brats BraTS2021_Training_Data --out data/real --max-cases 100
  python -m synth.prepare_brats ... --channels flair      # match single-channel healthy scans

Each case folder holds {case_name}_{t1,t1ce,t2,flair,seg} with either .nii or .nii.gz extension.
The image is saved as (X, Y, Z, C); the mask keeps its label values (any value > 0 is tumor).

--exclude FOLDER adds a random sample of cases that are not in FOLDER, for a separate test set. Cases are compared by
name and by tumor mask, because the same patient can appear under two names (FeTS and BraTS share cases).
"""
import argparse
import hashlib
import random
from pathlib import Path
import nibabel as nib
import numpy as np

def find_file(case_dir, prefix, ext_options=(".nii.gz", ".nii")):
    for ext in ext_options:
        path = case_dir / f"{prefix}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find file with prefix '{prefix}' and extensions {ext_options} in {case_dir}")

def mask_id(path):
    return hashlib.md5((np.asarray(nib.load(path).dataobj) > 0).tobytes()).hexdigest()

def prepare(brats, out, channels=("t1", "t1ce", "t2", "flair"), max_cases=None, exclude=None):
    cases = sorted(p for p in Path(brats).iterdir() if p.is_dir())
    if exclude:
        used = sorted(Path(exclude).glob("*_mask.nii.gz"))
        names, seen = {p.name[:-len("_mask.nii.gz")] for p in used}, {mask_id(p) for p in used}
        cases = [c for c in cases if c.name not in names]
        random.Random(0).shuffle(cases)
        fresh = []
        for c in cases:
            if max_cases is not None and len(fresh) == max_cases:
                break
            try:
                seg = [find_file(c, f"{c.name}_{f}") for f in (*channels, "seg")][-1]
            except FileNotFoundError as e:  # e.g. case 355 of BraTS 2020 and FeTS 2021 has a misnamed mask
                print(f"skipping {c.name}: {e}")
                continue
            k = mask_id(seg)
            if k not in seen:
                seen.add(k); fresh.append(c)
        cases = fresh
    else:
        cases = cases[:max_cases]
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
    a.add_argument("--exclude", default=None, help="folder of prepared cases to leave out; samples --max-cases of the rest at random")
    a = a.parse_args(argv)
    print(f"wrote {prepare(a.brats, a.out, a.channels, a.max_cases, a.exclude)} cases to {a.out}")

if __name__ == "__main__":
    main()