"""Low-data experiment: 3D U-Net whole-tumor segmentation, real-only vs real+synthetic.

Expects NIfTI pairs in two folders, matched by sorted order of  *_img.nii.gz / *_mask.nii.gz:
  --real  data/real   (BraTS cases: 4-channel image saved as (X,Y,Z,C), mask with labels > 0 = tumor)
  --synth data/synth  (output of synth.generate on healthy scans; same layout)
Real cases are split by patient (file), never by slice. Writes results.json with Dice and HD95 per run.

  python -m synth.train --real data/real --synth data/synth --fraction 0.1 --seed 0 --out runs/

Arms (--arms): real = real cases only; mix = real + synthetic shuffled together; pretrain = train on synthetic
first, then fine-tune on real. --patch trains on random crops at native resolution (half of them centred on
tumor) and predicts whole volumes with a sliding window, instead of resizing every volume to --size.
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
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet

from synth.augment import augment


def load_pairs(folder):
    folder = Path(folder)
    imgs, masks = sorted(folder.glob("*_img.nii.gz")), sorted(folder.glob("*_mask.nii.gz"))
    assert len(imgs) == len(masks) > 0, f"need matching *_img/_mask files in {folder}"
    return list(zip(imgs, masks))


def to_tensors(img, msk, size, device):
    """img: (C,X,Y,Z) float array, msk: (X,Y,Z) array (>0 = tumor) -> z-scored tensors on the device.

    size: resize the whole volume to this; None = keep native resolution, cropped to the brain's bounding box.
    """
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None].to(device)
    m = torch.from_numpy((np.asarray(msk) > 0).astype(np.float32))[None, None].to(device)
    if size is None:
        nzi = torch.nonzero(x[0].abs().sum(0) > 0)
        if len(nzi):
            lo, hi = nzi.min(0).values, nzi.max(0).values + 1
            box = (slice(None), slice(None)) + tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            x, m = x[box], m[box]
    else:
        x = torch.nn.functional.interpolate(x, size=size, mode="trilinear")
        m = torch.nn.functional.interpolate(m, size=size, mode="nearest")
    nz = x[x > 0]
    x = (x - nz.mean()) / (nz.std() + 1e-6) if nz.numel() else x  # per-case z-score
    return x[0], m[0]


@lru_cache(maxsize=None)  # each case is read, resized and moved to the GPU once, then reused by every run in the grid
def load(pair, size, device="cpu"):
    img = np.asarray(nib.load(pair[0]).dataobj, dtype=np.float32)
    img = np.moveaxis(img if img.ndim == 4 else img[..., None], -1, 0)  # (C,X,Y,Z); 3D files are single-channel
    return to_tensors(img, nib.load(pair[1]).dataobj, size, device)


def crop(x, m, patch, rng):
    """Random patch (padded if the volume is smaller); half the time centred on a tumor voxel."""
    pad = [max(0, p - s) for p, s in zip(patch, x.shape[1:])]
    if any(pad):
        spec = [v for d in reversed(pad) for v in (d // 2, d - d // 2)]
        x, m = torch.nn.functional.pad(x, spec), torch.nn.functional.pad(m, spec)
    fg = torch.nonzero(m[0]) if rng.random() < 0.5 else None
    if fg is not None and len(fg):
        c = fg[rng.integers(len(fg))].tolist()
        start = [min(max(ci - p // 2, 0), s - p) for ci, p, s in zip(c, patch, x.shape[1:])]
    else:
        start = [int(rng.integers(s - p + 1)) for p, s in zip(patch, x.shape[1:])]
    box = (slice(None),) + tuple(slice(a, a + p) for a, p in zip(start, patch))
    return x[box], m[box]


def evaluate(model, cases, device, patch=None, per_case=None):
    """per_case: if a list, per-test-case Dice is appended to it (for a case-level bootstrap)."""
    dice, hd = DiceMetric(include_background=True), HausdorffDistanceMetric(percentile=95, include_background=True)
    model.eval()
    with torch.no_grad():
        for x, m in cases:
            x, m = x.to(device), m.to(device)
            logits = sliding_window_inference(x[None], patch, 2, model, overlap=0.25) if patch else model(x[None])
            p = (logits.argmax(1, keepdim=True) == 1).float()
            dice(p, m[None]); hd(p, m[None])
    if per_case is not None:
        per_case.extend(dice.get_buffer().flatten().tolist())
    h = hd.get_buffer().flatten()
    ok = torch.isfinite(h)  # HD95 is infinite when the model predicts nothing: report that rate separately instead of an Infinity mean
    return float(dice.aggregate()), float(h[ok].mean()) if ok.any() else float("nan"), float(1 - ok.float().mean())


def fit(data, epochs, device, steps=None, patch=None, model=None, strong=False):
    """Train a small 3D U-Net on a list of (image, mask) tensors.

    steps: if given, train for exactly this many optimizer steps (cycling through the data) instead of `epochs`,
    so runs with different amounts of data get the same training budget.
    patch: train on random crops of this size. model: continue training this model (fine-tuning).
    strong: nnU-Net-style augmentation (synth.augment) and a polynomial learning-rate decay over this phase.
    """
    model = model or UNet(3, data[0][0].shape[0], 2, channels=(16, 32, 64, 128), strides=(2, 2, 2), num_res_units=2).to(device)
    rng = np.random.default_rng(int(torch.initial_seed()) % 2 ** 32)
    opt, loss_fn = torch.optim.Adam(model.parameters(), 1e-3), DiceCELoss(to_onehot_y=True, softmax=True)
    total = steps or epochs * len(data)
    order = []
    model.train()
    for step in range(total):
        if strong:
            opt.param_groups[0]["lr"] = 1e-3 * (1 - step / total) ** 0.9
        if not order:
            order = list(np.random.permutation(len(data)))
        x, m = data[order.pop()]
        if patch:
            x, m = crop(x, m, patch, rng)
        x, m = x.to(device), m.to(device)
        if strong:
            x, m = augment(x, m, rng)
        opt.zero_grad(); loss_fn(model(x[None]), m[None]).backward(); opt.step()
    return model


def split_real(real, test_frac=0.2):
    """(test, train pool): fixed split across all runs, so every run (and the texture bank) shares one test set."""
    real = real[:]; random.Random(0).shuffle(real)
    n_test = max(1, int(len(real) * test_frac))
    return real[:n_test], real[n_test:]


def train_subset(pool, fraction, seed):
    """The real cases a run with this fraction and seed may use."""
    return random.Random(seed).sample(pool, max(1, int(len(pool) * fraction)))


def run(real, synth, fraction, use_synth, seed, epochs, size, device, test_frac=0.2, synth_ratio=None, patch=None, steps=None,
        return_model=False, per_case=None):
    """use_synth: False / True (same as "mix") / "mix" / "pretrain". Returns (dice, hd95, empty-prediction rate),
    or (model, test cases) with return_model (synth.occlusion)."""
    arm = "mix" if use_synth is True else (use_synth or "real")
    test, train = split_real(real, test_frac)
    train = train_subset(train, fraction, seed)
    if arm != "real" and synth_ratio is not None:  # cap synthetic cases at synth_ratio x the real training cases
        synth = random.Random(seed).sample(synth, min(len(synth), max(1, int(synth_ratio * len(train)))))

    torch.manual_seed(seed); np.random.seed(seed)
    store = "cpu" if patch else device  # native-resolution volumes stay in RAM; only patches go to the GPU
    get = lambda pairs: [load(p, None if patch else size, store) for p in pairs]
    test_data = get(test)
    if arm == "pretrain":
        model = fit(get(synth), epochs, device, steps, patch)
        model = fit(get(train), epochs, device, steps, patch, model=model)
    else:
        model = fit(get(train + (synth if arm == "mix" else [])), epochs, device, steps, patch)
    if return_model:
        return model, test_data
    return evaluate(model, test_data, device, patch, per_case)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--real", required=True); a.add_argument("--synth", required=True)
    a.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a.add_argument("--epochs", type=int, default=100); a.add_argument("--size", type=int, nargs=3, default=[96, 96, 96])
    a.add_argument("--synth-ratio", type=float, default=None, help="max synthetic cases as a multiple of real training cases (default: use all)")
    a.add_argument("--arms", nargs="+", default=["real", "mix"], choices=["real", "mix", "pretrain"])
    a.add_argument("--patch", type=int, nargs=3, default=None, help="train on native-resolution crops of this size (e.g. 128 128 128) instead of resizing")
    a.add_argument("--steps", type=int, default=None, help="optimizer steps per training phase (default: epochs x cases)")
    a.add_argument("--out", default="runs")
    a = a.parse_args(argv)
    if not torch.cuda.is_available():  # GPU only: a silent CPU fallback would take days
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > GPU, then reconnect and re-run.")
    device = "cuda"
    print("training on", torch.cuda.get_device_name(0), flush=True)
    real, synth = load_pairs(a.real), load_pairs(a.synth)
    rows = []
    for frac in a.fractions:
        for arm in a.arms:
            cases = [[] for _ in a.seeds]
            ds = [run(real, synth, frac, arm, s, a.epochs, tuple(a.size), device, synth_ratio=a.synth_ratio,
                      patch=tuple(a.patch) if a.patch else None, steps=a.steps, per_case=pc) for s, pc in zip(a.seeds, cases)]
            d, h, e = np.array(ds).T
            rows.append(dict(fraction=frac, arm=arm, synthetic=arm != "real", seeds=a.seeds, dice=d.tolist(), dice_mean=d.mean(), dice_std=d.std(),
                             dice_cases=cases, hd95=h.tolist(), hd95_mean=np.nanmean(h), hd95_std=np.nanstd(h), empty_pred_rate=e.mean()))
            print(rows[-1], flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
