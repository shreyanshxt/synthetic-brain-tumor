"""Prepare UCSF-PDGM (gliomas from one hospital) as a dataset that shares no patient with BraTS 2021.

Part of UCSF-PDGM is also in BraTS 2021. TCIA's metadata CSV names those cases in its "BraTS21 ID" column; every patient
with such an ID on any of their scans is left out, and so is any case the CSV does not list. The rest is rigidly
registered onto the BraTS grid (as BraTS does with its own cases), so healthy scans and tumors line up as before. Tumors
without a usable core (mostly low-grade gliomas) are left out too: synth.shapes cannot learn a shape from them.

  python -m synth.prepare_ucsf --metadata UCSF-PDGM-metadata_v5.csv --list            # the cases that may be used
  python -m synth.prepare_ucsf --metadata ... --ucsf UCSF/ --reference data/healthy/x.nii.gz --out data/ucsf

--ucsf holds one folder per case with <case>_T2.nii.gz and <case>_tumor_segmentation.nii.gz. Finished cases are skipped.
"""
import argparse
import csv
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from synth.shapes import radial_maps


def case_key(name):
    """(patient number, follow-up suffix): the CSV writes UCSF-PDGM-004, the folders UCSF-PDGM-0004 (some with _nifti)."""
    m = re.fullmatch(r"UCSF-PDGM-0*(\d+)(_FU\d+d)?(_nifti)?", name.strip())
    if not m:
        raise ValueError(f"not a UCSF-PDGM case name: {name!r}")
    return int(m[1]), m[2] or ""


def independent_patients(metadata):
    """Numbers of the patients with no scan in BraTS 2021. Only first scans are used, so each patient counts once."""
    with open(metadata, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"ID", "BraTS21 ID"} <= set(rows[0]):
        raise ValueError(f"{metadata} lacks the columns 'ID' and 'BraTS21 ID'")
    keys = [(case_key(r["ID"]), (r["BraTS21 ID"] or "").strip()) for r in rows if (r["ID"] or "").strip()]
    shared = {k[0] for k, brats in keys if brats}
    if not shared:
        raise ValueError(f"{metadata} marks no case as part of BraTS 2021, so the overlap cannot be removed")
    return sorted({k[0] for k, _ in keys if not k[1]} - shared)


def register(t2_path, seg_path, reference):
    """(image, mask, overlap of the two brains) on the reference grid. Rigid, so tumors keep their size and shape."""
    import ants
    fixed, moving, seg = (ants.image_read(str(p)) for p in (reference, t2_path, seg_path))
    coarse = [ants.resample_image(i, (2, 2, 2)) for i in (fixed, moving)]  # 2 mm is enough to find a rigid pose
    tx = ants.registration(fixed=coarse[0], moving=coarse[1], type_of_transform="Rigid", random_seed=0)["fwdtransforms"]
    img = ants.apply_transforms(fixed, moving, tx, interpolator="linear").numpy()
    mask = ants.apply_transforms(fixed, seg, tx, interpolator="nearestNeighbor").numpy()
    a, b = img > 0, fixed.numpy() > 0
    return img.astype(np.float32), mask.round().astype(np.uint8), 2 * (a & b).sum() / (a.sum() + b.sum())


def prepare(ucsf, metadata, reference, out, min_overlap=0.8):
    allowed, out = set(independent_patients(metadata)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    affine, n = nib.load(reference).affine, 0
    for case in sorted(p for p in Path(ucsf).iterdir() if p.is_dir() and p.name.startswith("UCSF-PDGM-")):
        number, follow_up = case_key(case.name)
        if follow_up or number not in allowed:
            continue
        stem = f"UCSF-PDGM-{number:04d}"
        img_out, mask_out = out / f"{stem}_img.nii.gz", out / f"{stem}_mask.nii.gz"
        if not mask_out.exists():  # the mask is renamed into place last, so it marks a finished case
            t2, seg = (next(case.glob(f"*_{s}.nii.gz"), None) for s in ("T2", "tumor_segmentation"))
            if t2 is None or seg is None:
                print(f"left out {stem}: T2 or tumor mask is missing"); continue
            img, mask, overlap = register(t2, seg, reference)
            if overlap < min_overlap:
                print(f"left out {stem}: registration failed ({overlap:.2f})", flush=True); continue
            if radial_maps(mask, core_labels=(1, 4)) is None:
                print(f"left out {stem}: no usable tumor core", flush=True); continue
            for data, path in ((img, img_out), (mask, mask_out)):
                tmp = path.with_name("tmp_" + path.name.replace("_img", "").replace("_mask", ""))
                nib.save(nib.Nifti1Image(data, affine), tmp); os.replace(tmp, path)
            print(f"{stem}: brain overlap {overlap:.2f}, tumor {(mask > 0).sum() / 1000:.0f} ml", flush=True)
        n += 1
    return n


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--metadata", required=True, help="UCSF-PDGM-metadata CSV from TCIA")
    a.add_argument("--list", action="store_true", help="only print the numbers of the patients that may be used")
    a.add_argument("--ucsf"); a.add_argument("--out")
    a.add_argument("--reference", help="skull-stripped healthy T2 scan on the BraTS grid")
    a = a.parse_args(argv)
    if a.list:
        print(*independent_patients(a.metadata))
    else:
        print(f"{prepare(a.ucsf, a.metadata, a.reference, a.out)} cases ready in {a.out}")


if __name__ == "__main__":
    main()
