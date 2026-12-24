"""Synthetic cases for synth.pilot, one set per seed, made only from the real cases that seed's model trains on.

For every seed it writes <out>/blend/seed<s> (real tumors pasted with a feathered edge) and <out>/generated/seed<s>
(generated tumors on the same healthy scans). The generator's shape and texture libraries are refitted on that seed's
own real cases, so no tumor outside the run's training data leaks in. Complete sets are skipped on a re-run.

  python -m synth.fair_data --real data/real --healthy data/healthy --fraction 0.1 --seeds 0 1 --n 40 --config cfg.yaml --out data/fair_synth
"""
import argparse
import os
import shutil
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from synth import carvemix
from synth.shapes import fit_bank
from synth.texture import fit_texture
from synth.train import load_pairs, split_real, train_subset
from synth.tumor import TumorParams, insert_tumor


def make_seed(job):
    a, seed = job
    done = lambda d: len(list(d.glob("*_mask.nii.gz"))) == a.n
    final = {k: Path(a.out) / k / f"seed{seed}" for k in ("blend", "generated")}
    if not done(final["blend"]):
        shutil.rmtree(final["blend"], ignore_errors=True)
        carvemix.main(["--real", a.real, "--healthy", a.healthy, "--n", str(a.n), "--out", str(final["blend"]), "--seed", str(seed),
                       "--blend", str(a.blend), "--donor-fraction", str(a.fraction), "--donor-seed", str(seed)])
    if not done(final["generated"]):
        out = final["generated"]
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        own = train_subset(split_real(load_pairs(a.real))[1], a.fraction, seed)
        coefs, sizes = fit_bank([m for _, m in own], core_labels=tuple(a.core_labels))
        np.savez_compressed(out / "shapes.npz", coefs=coefs, core_radius=sizes)
        np.savez(out / "texture.npz", **fit_texture(own))
        cfg = yaml.safe_load(Path(a.config).read_text())
        cfg.pop("seed", None)
        params = TumorParams.from_dict({**cfg, "shape_bank": str(out / "shapes.npz"), "texture_bank": str(out / "texture.npz")})
        healthy = sorted(Path(a.healthy).glob("*.nii*"))
        for i in range(a.n):  # same healthy scans, in the same order, as the pasted cases
            h = nib.load(healthy[i % len(healthy)])
            vol, mask = insert_tumor(np.squeeze(h.get_fdata()), 10000 * seed + i, params)
            nib.save(nib.Nifti1Image(vol, h.affine, h.header), out / f"gen{i:03d}_img.nii.gz")
            nib.save(nib.Nifti1Image(mask, h.affine), out / f"gen{i:03d}_mask.nii.gz")
        print(f"seed {seed}: {a.n} generated cases, shapes from {len(coefs)} of its {len(own)} real cases", flush=True)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--real", required=True); a.add_argument("--healthy", required=True); a.add_argument("--out", required=True)
    a.add_argument("--fraction", type=float, required=True); a.add_argument("--seeds", type=int, nargs="+", required=True)
    a.add_argument("--n", type=int, required=True, help="cases per seed and kind")
    a.add_argument("--config", required=True, help="YAML of the generated condition; its shape and texture banks are replaced")
    a.add_argument("--blend", type=float, default=2.0)
    a.add_argument("--core-labels", type=int, nargs="+", default=[1, 4])
    a.add_argument("--workers", type=int, default=os.cpu_count())
    a = a.parse_args(argv)
    with get_context("spawn").Pool(min(a.workers, len(a.seeds))) as pool:
        for _ in pool.imap_unordered(make_seed, [(a, s) for s in a.seeds]):
            pass


if __name__ == "__main__":
    main()
