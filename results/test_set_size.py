"""Post hoc: what would the matched BraTS tests have concluded with fewer test cases or fewer seeds?

No model is retrained. Test cases are drawn from the 220 without replacement (10,000 draws) and the paired t-test
over seeds is repeated on each draw; for seeds, every subset of the 10 is used. p-values are uncorrected.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

here = Path(__file__).parent


def gains(file, arm):
    """Dice gain over real-only in points, seeds x test cases."""
    d = {(r["arm"], r["seed"]): 100 * np.array(r["dice_cases"], float) for r in json.loads((here / file).read_text())["rows"]}
    return np.stack([d[arm, s] - d["real", s] for a, s in sorted(d) if a == arm])


def report(name, g):
    """g: draws x seeds."""
    p, m = ttest_1samp(g, 0, axis=1).pvalue, g.mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    print(f"{name}: significant gain {100 * ((p < 0.05) & (m > 0)).mean():.1f}%, significant loss {100 * ((p < 0.05) & (m < 0)).mean():.1f}%, "
          f"95% of mean gains in {lo:+.1f} to {hi:+.1f}, all in {m.min():+.1f} to {m.max():+.1f}")


if __name__ == "__main__":
    for file, arm in (("fair_10.json", "generated"), ("fair_10.json", "blend"), ("fair_pilot_25.json", "blend"), ("fair_pilot_25.json", "real_repeat")):
        D, rng = gains(file, arm), np.random.default_rng(0)
        assert D.shape[1] == 220
        for m in (20, 50, 100):
            report(f"{file} {arm}, {m} test cases", np.stack([D[:, rng.choice(220, m, replace=False)].mean(1) for _ in range(10000)]))
        if len(D) == 10:
            for k in (3, 5):
                report(f"{file} {arm}, {k} seeds", np.array([D[list(c)].mean(1) for c in combinations(range(10), k)]))
