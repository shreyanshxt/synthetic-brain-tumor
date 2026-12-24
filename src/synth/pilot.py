"""Fair pilot: does pretraining on pasted real tumors (blend) beat real-only once the comparison is matched?

Every model gets the same two training phases of --steps each and the same recipe (augmentation, learning-rate decay).
Only the data of phase 1 differs:
  real         phase 1 on the run's real cases,             phase 2 on the same real cases
  blend        phase 1 on tumors pasted from ONLY those cases, phase 2 on the real cases
  real_repeat  exactly "real" again, to measure how much Dice moves when nothing changes
Blend cases for seed s are read from <synth>/seed<s> (synth.carvemix --donor-fraction F --donor-seed s).
Each model is written to --out as soon as it is scored, and finished models are skipped on a re-run.

  python -m synth.pilot --real data/real --test data/test --synth data/pilot_blend --out runs/pilot.json
  python -m synth.pilot --out runs/pilot.json --report
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import nct, t as tdist, ttest_rel

ARMS = ("real", "blend", "real_repeat")


def seeds_needed(gain, sd, power=0.8):
    """Smallest number of seeds for a paired t-test (5%, two-sided) to detect `gain` at this seed-to-seed SD."""
    for n in range(3, 1000):
        if 1 - nct.cdf(tdist.ppf(0.975, n - 1), n - 1, gain / sd * np.sqrt(n)) >= power:
            return n


def summarize(rows, boot=10000):
    """Gain of blend over real (primary) and the retraining noise, in Dice points, for all test cases and the old 20."""
    dice = {(r["arm"], r["seed"]): np.array(r["dice_cases"], float) for r in rows}
    old = np.array(rows[0]["old_test"], bool)
    out = []
    for name, keep in (("all test cases", np.ones_like(old)), ("the 20 cases used before", old)):
        if not keep.any():
            continue
        d = {k: 100 * v[keep] for k, v in dice.items()}
        res = dict(test=name, n_cases=int(keep.sum()))
        s = sorted(k[1] for k in d if k[0] == "blend" and ("real", k[1]) in d)
        if len(s) > 1:
            diff = np.stack([d["blend", k] - d["real", k] for k in s])  # seeds x cases
            rng = np.random.default_rng(0)
            i, j = rng.integers(len(s), size=(boot, len(s))), rng.integers(diff.shape[1], size=(boot, diff.shape[1]))
            means = np.array([diff[a][:, b].mean() for a, b in zip(i, j)])
            g = diff.mean(1)
            res.update(seeds=s, real=np.mean([d["real", k].mean() for k in s]), blend=np.mean([d["blend", k].mean() for k in s]),
                       gain=g.mean(), gain_per_seed=g.round(2).tolist(), seeds_improved=int((g > 0).sum()),
                       p=ttest_rel([d["blend", k].mean() for k in s], [d["real", k].mean() for k in s]).pvalue,
                       ci_low=np.percentile(means, 2.5), ci_high=np.percentile(means, 97.5), gain_sd=g.std(ddof=1),
                       seeds_for_1_5_points=seeds_needed(1.5, max(g.std(ddof=1), 1e-6)))
        s = sorted(k[1] for k in d if k[0] == "real_repeat" and ("real", k[1]) in d)
        if s:
            e = np.array([d["real_repeat", k].mean() - d["real", k].mean() for k in s])
            res.update(retrain_noise_sd=np.sqrt((e ** 2).mean() / 2), n_repeats=len(s))
        out.append(res)
    return out


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--real", default="data/real"); a.add_argument("--test", default="data/test", help="new test cases, never used before")
    a.add_argument("--synth", default="data/pilot_blend")
    a.add_argument("--fraction", type=float, default=0.25); a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a.add_argument("--steps", type=int, default=1500, help="steps per phase; every model gets two phases")
    a.add_argument("--patch", type=int, nargs=3, default=[128, 128, 128])
    a.add_argument("--device", default="cuda"); a.add_argument("--out", default="runs/pilot.json")
    a.add_argument("--report", action="store_true", help="only print the summary of --out")
    a = a.parse_args(argv)
    out = Path(a.out)
    done = json.loads(out.read_text()) if out.exists() else dict(rows=[])
    if not a.report:
        import time
        import torch
        from synth.train import evaluate, fit, load, load_pairs, split_real, train_subset
        if a.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > GPU, then reconnect and re-run.")
        old, pool = split_real(load_pairs(a.real))
        test = old + load_pairs(a.test)
        config = dict(fraction=a.fraction, steps=a.steps, patch=a.patch, test=[p.name for p, _ in test])
        if done.setdefault("config", config) != config:
            raise SystemExit(f"{out} was made with other settings or test cases: rename it, or change the settings back")
        out.parent.mkdir(parents=True, exist_ok=True)
        cases = []
        for p in test:  # half precision and boolean masks: 200 whole volumes must fit in Colab's RAM
            x, m = load.__wrapped__(p, None)
            cases.append((x.half(), m.bool()))
        patch = tuple(a.patch)
        for arm in ARMS:  # the main comparison finishes first; the repeats come last
            for seed in a.seeds:
                if any(r["arm"] == arm and r["seed"] == seed for r in done["rows"]):
                    continue
                start = time.time()
                real = [load.__wrapped__(p, None) for p in train_subset(pool, a.fraction, seed)]  # no cache: RAM is for the test cases
                first = real
                if arm == "blend":
                    first = [load.__wrapped__(p, None) for p in load_pairs(Path(a.synth) / f"seed{seed}")]
                torch.manual_seed(seed); np.random.seed(seed)
                model = fit(first, 0, a.device, a.steps, patch, strong=True)
                model = fit(real, 0, a.device, a.steps, patch, model=model, strong=True)
                per_case, trained = [], time.time()
                d, h, e = evaluate(model, ((x.float(), m.float()) for x, m in cases), a.device, patch, per_case)
                done["rows"].append(dict(arm=arm, seed=seed, dice=d, hd95=h, empty_pred_rate=e, dice_cases=per_case,
                                         old_test=[i < len(old) for i in range(len(cases))],
                                         train_min=(trained - start) / 60, test_min=(time.time() - trained) / 60))
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(done)); os.replace(tmp, out)  # never leave a half-written file
                r = done["rows"][-1]
                print(f"{arm} seed {seed}: Dice {d:.4f}, trained in {r['train_min']:.1f} min, tested in {r['test_min']:.1f} min", flush=True)
    for r in summarize(done["rows"]) if done["rows"] else []:
        print("\n" + "\n".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
