"""CLI: python -m synth.generate --input t1.nii.gz --n 50 --out data/synth/"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from synth.tumor import TumorParams, insert_tumor


def main(argv=None):
    p = argparse.ArgumentParser(description="Insert synthetic tumors into a brain MRI volume.")
    p.add_argument("--input", required=True, help="input NIfTI volume (.nii or .nii.gz)")
    p.add_argument("--n", type=int, default=1, help="number of synthetic volumes to write")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--config", default=None, help="YAML file of tumor params (see configs/tumor.yaml)")
    p.add_argument("--seed", type=int, default=None, help="base seed; sample i uses seed+i (overrides config)")
    args = p.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    seed = args.seed if args.seed is not None else cfg.pop("seed", 0)
    cfg.pop("seed", None)
    params = TumorParams.from_dict(cfg)

    img = nib.load(args.input)
    volume = np.squeeze(img.get_fdata())
    multi = volume.ndim == 4  # NIfTI stores channels last: (X, Y, Z, C)
    if multi:
        volume = np.moveaxis(volume, -1, 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).name.split(".")[0]

    for i in range(args.n):
        vol, mask = insert_tumor(volume, seed + i, params)
        if multi:
            vol = np.moveaxis(vol, 0, -1)
        nib.save(nib.Nifti1Image(vol, img.affine, img.header), out / f"{stem}_synth{i:03d}_img.nii.gz")
        nib.save(nib.Nifti1Image(mask, img.affine), out / f"{stem}_synth{i:03d}_mask.nii.gz")
    print(f"wrote {args.n} volumes and masks to {out}")


if __name__ == "__main__":
    main()
