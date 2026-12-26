"""Draws fair_tests.png from the matched tests: gain over real-only per seed, with the mean and 95% interval."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as tdist, ttest_1samp

here = Path(__file__).parent
rows = [("fair_10.json", "generated", "Generated tumors, 8 real cases, BraTS"), ("fair_ucsf.json", "generated", "Generated tumors, 8 real cases, UCSF"),
        ("fair_10.json", "blend", "Pasted tumors, 8 real cases, BraTS"), ("fair_ucsf.json", "blend", "Pasted tumors, 8 real cases, UCSF"),
        ("fair_pilot_25.json", "blend", "Pasted tumors, 20 real cases, BraTS"), ("fair_pilot_25.json", "real_repeat", "Real-only again, 20 real cases, BraTS")]
ink, muted, blue = "#0b0b0b", "#52514e", "#2a78d6"
fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
ax.axvline(0, color=muted, lw=1.2, ls="--", zorder=1)
for y, (file, arm, label) in enumerate(rows):
    dice = {(r["arm"], r["seed"]): 100 * np.mean(r["dice_cases"]) for r in json.loads((here / file).read_text())["rows"]}
    g = np.array([dice[arm, s] - dice["real", s] for a, s in dice if a == arm])
    half = tdist.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
    print(f"{label}: {g.mean():+.2f} ({g.mean() - half:+.2f} to {g.mean() + half:+.2f}), p = {ttest_1samp(g, 0).pvalue:.3f}, {len(g)} seeds")
    ax.scatter(g, [y - 0.16] * len(g), s=22, color=blue, alpha=0.4, lw=0, label="One seed" if y == 0 else None)
    ax.errorbar(g.mean(), y + 0.12, xerr=half, fmt="o", ms=8, color=blue, lw=2, label="Mean and 95% t-interval" if y == 0 else None)
ax.set_yticks(range(len(rows)), [r[2] for r in rows], fontsize=9)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlabel("Dice gain over real-only (points); 220 test cases on BraTS, 79 on UCSF", fontsize=9, color=muted)
ax.tick_params(length=0, colors=muted); ax.tick_params(axis="y", colors=ink)
ax.grid(axis="x", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=muted)
ax.set_title("The gain with 8 real cases on BraTS is not confirmed on UCSF", loc="left", fontsize=11, color=ink)
fig.tight_layout()
fig.savefig(here / "fair_tests.png")
