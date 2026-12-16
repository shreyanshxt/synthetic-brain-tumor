"""Closed loop: tune the tumor generator's settings so that synthetic data maximises VALIDATION Dice.

All arms train for the same number of optimizer steps. Each trial: sample generator params (Optuna TPE) -> make synthetic cases from the healthy scans -> train a
small U-Net on real + synthetic -> score on a validation split. The next trials use what earlier ones learned.
The test set is never touched during tuning; at the end the best params are scored once on it, next to
real-only and the default params. The best params are written as YAML for synth.generate / synth.train.

  python -m synth.autotune --real data/real --healthy data/healthy --fraction 0.1 --trials 20 --out runs/autotune
"""
import argparse
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import optuna
import torch
import yaml

from synth.tumor import TumorParams, insert_tumor
from synth.train import evaluate, fit, load, load_pairs, to_tensors


def sample_params(trial):
    r_lo = trial.suggest_int("radius_lo", 3, 10)
    i_lo = trial.suggest_float("intensity_lo", 0.1, 0.6)
    return TumorParams(
        radius_range=(r_lo, r_lo + trial.suggest_int("radius_extra", 3, 12)),
        intensity_range=(i_lo, i_lo + trial.suggest_float("intensity_extra", 0.05, 0.5)),
        irregularity=trial.suggest_float("irregularity", 0.0, 0.8),
        edge_sigma=trial.suggest_float("edge_sigma", 0.5, 4.0),
        necrosis_fraction=trial.suggest_float("necrosis_fraction", 0.0, 0.7),
        edema_extent=trial.suggest_float("edema_extent", 0.0, 1.0),
        edema_intensity=trial.suggest_float("edema_intensity", 0.0, 0.6),
        tumors_per_scan=(1, trial.suggest_int("tumors_max", 1, 3)),
        channel_gains=(trial.suggest_float("gain", -1.0, 1.0),),  # sign decides bright vs dark tumors
    )


def make_synth(healthy, params, n, seed, size, device):
    out = []
    for i in range(n):
        vol, mask = insert_tumor(healthy[i % len(healthy)], seed + i, params)
        out.append(to_tensors(vol[None], mask, size, device))
    return out


def tune(real, healthy_paths, fraction, trials, epochs, n_synth, size, device, seed=0, out="runs/autotune"):
    assert len(real) >= 10, "need at least 10 real cases to split into train / validation / test"
    rng = random.Random(0)  # same shuffle as synth.train, so the test set is the same one
    cases = real[:]; rng.shuffle(cases)
    n_test = max(1, int(len(cases) * 0.2))
    test, rest = cases[:n_test], cases[n_test:]
    n_val = max(1, len(rest) // 4)
    val, train = rest[:n_val], rest[n_val:]
    train = random.Random(seed).sample(train, max(1, int(len(train) * fraction)))
    tr, va, te = ([load(p, size, device) for p in g] for g in (train, val, test))
    healthy = []
    for p in healthy_paths:
        v = np.squeeze(np.asarray(nib.load(p).dataobj, dtype=np.float32))
        assert v.ndim == 3, f"{p}: tune expects single-channel healthy scans"
        healthy.append(v)

    steps = epochs * (len(tr) + n_synth)  # same training budget for every arm, so extra data is not just extra steps

    def score(params, eval_on, s):
        torch.manual_seed(s); np.random.seed(s)
        data = tr + (make_synth(healthy, params, n_synth, 1000 * s, size, device) if params else [])
        return evaluate(fit(data, epochs, device, steps=steps), eval_on, device)

    def test_score(params):  # mean over 3 seeds: single runs are too noisy to compare arms
        return float(np.mean([score(params, te, seed + k)[0] for k in range(3)]))

    base_val = score(None, va, seed)[0]
    print(f"validation Dice, real only: {base_val:.4f}", flush=True)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(lambda t: score(sample_params(t), va, seed)[0], n_trials=trials)
    best = sample_params(optuna.trial.FixedTrial(study.best_params))
    result = dict(
        val_dice_real_only=base_val, val_dice_best=study.best_value, best_params=study.best_params,
        test_dice_real_only=test_score(None), test_dice_default_params=test_score(TumorParams(channel_gains=(1.0,))),
        test_dice_best_params=test_score(best), train_steps=steps,
        trials=[dict(params=t.params, val_dice=t.value) for t in study.trials],
    )
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "autotune.json").write_text(json.dumps(result, indent=2))
    cfg = {k: list(v) if isinstance(v, tuple) else v for k, v in best.__dict__.items() if k not in ("brain_ref", "gain")}
    (out / "best_tumor.yaml").write_text(yaml.safe_dump(cfg))
    return result


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--real", required=True); a.add_argument("--healthy", required=True, help="folder of prepared single-channel healthy scans")
    a.add_argument("--fraction", type=float, default=0.1); a.add_argument("--trials", type=int, default=20)
    a.add_argument("--epochs", type=int, default=20); a.add_argument("--n-synth", type=int, default=40)
    a.add_argument("--size", type=int, nargs=3, default=[96, 96, 96]); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="runs/autotune")
    a = a.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > GPU, then reconnect and re-run.")
    healthy = sorted(Path(a.healthy).glob("*.nii*"))
    assert healthy, f"no healthy scans in {a.healthy}"
    r = tune(load_pairs(a.real), healthy, a.fraction, a.trials, a.epochs, a.n_synth, tuple(a.size), "cuda", a.seed, a.out)
    print(json.dumps({k: v for k, v in r.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
