"""Occlusion test: which part of the image does a segmenter rely on?

Trains real-only and pretrained models (synth.train.run), then scores each on test cases where one region is
blanked to the brain's median intensity:
  tumor    - the tumor itself (sanity check: Dice should collapse)
  edge     - a band of --width voxels on both sides of the tumor boundary
  surround - everything further than --width voxels outside the tumor (context removed)
A model that leans on boundaries or context more loses more Dice when that region is gone.

  python -m synth.occlusion --real data/real --synth data/synth_sh_low --fraction 0.25 --seeds 0 1 2 --patch 128 128 128 --steps 1500 --out runs/occlusion.json
"""
import argparse
import json

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

MODES = ("none", "tumor", "edge", "surround")


def occlude(x, m, mode, width=3):
    """x: (C,X,Y,Z) z-scored image, m: (1,X,Y,Z) tumor mask (tensors). Returns a copy with one region blanked."""
    if mode == "none":
        return x
    tumor = m[0].cpu().numpy() > 0
    inside, outside = distance_transform_edt(tumor), distance_transform_edt(~tumor)
    region = {"tumor": tumor,
              "edge": (tumor & (inside <= width)) | (~tumor & (outside <= width)),
              "surround": ~tumor & (outside > width)}[mode]
    brain = x.abs().sum(0) > 0
    x = x.clone()
    r = torch.from_numpy(region).to(x.device) & brain
    x[:, r] = x[:, brain].median(dim=1, keepdim=True).values  # per channel
    return x


def main(argv=None):
    from synth.train import evaluate, load_pairs, run
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--real", required=True); a.add_argument("--synth", required=True)
    a.add_argument("--fraction", type=float, default=0.25)
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--arms", nargs="+", default=["real", "pretrain"], choices=["real", "mix", "pretrain"])
    a.add_argument("--patch", type=int, nargs=3, default=None); a.add_argument("--steps", type=int, default=None)
    a.add_argument("--epochs", type=int, default=100); a.add_argument("--size", type=int, nargs=3, default=[96, 96, 96])
    a.add_argument("--synth-ratio", type=float, default=1.0)
    a.add_argument("--width", type=int, default=3, help="edge band half-width / context margin, in voxels")
    a.add_argument("--out", default="runs/occlusion.json")
    a = a.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > GPU.")
    real, synth = load_pairs(a.real), load_pairs(a.synth)
    patch = tuple(a.patch) if a.patch else None
    rows = []
    for arm in a.arms:
        for s in a.seeds:
            model, test = run(real, synth, a.fraction, arm, s, a.epochs, tuple(a.size), "cuda", synth_ratio=a.synth_ratio,
                              patch=patch, steps=a.steps, return_model=True)
            for mode in MODES:
                d = evaluate(model, [(occlude(x, m, mode, a.width), m) for x, m in test], "cuda", patch)[0]
                rows.append(dict(arm=arm, seed=s, mode=mode, dice=d)); print(rows[-1], flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
