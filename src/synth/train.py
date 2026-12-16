"""Low-data experiment: 3D U-Net whole-tumor segmentation, real-only vs real+synthetic.

Expects NIfTI pairs in two folders, matched by sorted order of  *_img.nii.gz / *_mask.nii.gz:
  --real  data/real   (BraTS cases: 4-channel image saved as (X,Y,Z,C), mask with labels > 0 = tumor)
  --synth data/synth  (output of synth.generate on healthy scans; same layout)
Real cases are split by patient (file), never by slice. Writes results.json with Dice and HD95 per run.

  python -m synth.train --real data/real --synth data/synth --fraction 0.1 --seed 0 --out runs/
"""
import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.nets import UNet


def load_pairs(folder):
    folder = Path(folder)
    imgs, masks = sorted(folder.glob("*_img.nii.gz")), sorted(folder.glob("*_mask.nii.gz"))
    assert len(imgs) == len(masks) > 0, f"need matching *_img/_mask files in {folder}"
    return list(zip(imgs, masks))


def to_tensors(img, msk, size, device):
    """img: (C,X,Y,Z) float array, msk: (X,Y,Z) array (>0 = tumor) -> resized, z-scored tensors on the device."""
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None].to(device)
    m = torch.from_numpy((np.asarray(msk) > 0).astype(np.float32))[None, None].to(device)
    x = torch.nn.functional.interpolate(x, size=size, mode="trilinear")  # shortcut: whole-volume resize, use patches for full-res
    m = torch.nn.functional.interpolate(m, size=size, mode="nearest")
    nz = x[x > 0]
    x = (x - nz.mean()) / (nz.std() + 1e-6) if nz.numel() else x  # per-case z-score
    return x[0], m[0]


@lru_cache(maxsize=None)  # each case is read, resized and moved to the GPU once, then reused by every run in the grid
def load(pair, size, device="cpu"):
    img = np.asarray(nib.load(pair[0]).dataobj, dtype=np.float32)
    img = np.moveaxis(img if img.ndim == 4 else img[..., None], -1, 0)  # (C,X,Y,Z); 3D files are single-channel
    return to_tensors(img, nib.load(pair[1]).dataobj, size, device)


def evaluate(model, cases, device):
    dice, hd = DiceMetric(include_background=True), HausdorffDistanceMetric(percentile=95, include_background=True)
    model.eval()
    with torch.no_grad():
        for x, m in cases:
            p = (model(x[None]).argmax(1, keepdim=True) == 1).float()
            dice(p, m[None]); hd(p, m[None])
    h = hd.get_buffer().flatten()
    ok = torch.isfinite(h)  # HD95 is infinite when the model predicts nothing: report that rate separately instead of an Infinity mean
    return float(dice.aggregate()), float(h[ok].mean()) if ok.any() else float("nan"), float(1 - ok.float().mean())


def fit(data, epochs, device, steps=None):
    """Train a small 3D U-Net on a list of (image, mask) tensors.

    steps: if given, train for exactly this many optimizer steps (cycling through the data) instead of `epochs`,
    so runs with different amounts of data get the same training budget.
    """
    model = UNet(3, data[0][0].shape[0], 2, channels=(16, 32, 64, 128), strides=(2, 2, 2), num_res_units=2).to(device)
    opt, loss_fn = torch.optim.Adam(model.parameters(), 1e-3), DiceCELoss(to_onehot_y=True, softmax=True)
    total = steps or epochs * len(data)
    order = []
    model.train()
    for _ in range(total):
        if not order:
            order = list(np.random.permutation(len(data)))
        x, m = data[order.pop()]
        opt.zero_grad(); loss_fn(model(x[None]), m[None]).backward(); opt.step()
    return model


def run(real, synth, fraction, use_synth, seed, epochs, size, device, test_frac=0.2, synth_ratio=None):
    rng = random.Random(0)  # fixed split across all runs, so every run shares one test set
    real = real[:]; rng.shuffle(real)
    n_test = max(1, int(len(real) * test_frac))
    test, train = real[:n_test], real[n_test:]
    train = random.Random(seed).sample(train, max(1, int(len(train) * fraction)))
    if use_synth and synth_ratio is not None:  # cap synthetic cases at synth_ratio x the real training cases
        synth = random.Random(seed).sample(synth, min(len(synth), max(1, int(synth_ratio * len(train)))))
    pairs = train + (synth if use_synth else [])

    torch.manual_seed(seed); np.random.seed(seed)
    data = [load(p, size, device) for p in pairs]
    test_data = [load(p, size, device) for p in test]
    return evaluate(fit(data, epochs, device), test_data, device)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--real", required=True); a.add_argument("--synth", required=True)
    a.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--epochs", type=int, default=100); a.add_argument("--size", type=int, nargs=3, default=[96, 96, 96])
    a.add_argument("--synth-ratio", type=float, default=None, help="max synthetic cases as a multiple of real training cases (default: use all)")
    a.add_argument("--out", default="runs")
    a = a.parse_args(argv)
    if not torch.cuda.is_available():  # GPU only: a silent CPU fallback would take days
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > GPU, then reconnect and re-run.")
    device = "cuda"
    print("training on", torch.cuda.get_device_name(0), flush=True)
    real, synth = load_pairs(a.real), load_pairs(a.synth)
    rows = []
    for frac in a.fractions:
        for use in (False, True):
            ds = [run(real, synth, frac, use, s, a.epochs, tuple(a.size), device, synth_ratio=a.synth_ratio) for s in a.seeds]
            d, h, e = np.array(ds).T
            rows.append(dict(fraction=frac, synthetic=use, dice_mean=d.mean(), dice_std=d.std(), hd95_mean=np.nanmean(h), hd95_std=np.nanstd(h), empty_pred_rate=e.mean()))
            print(rows[-1], flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
