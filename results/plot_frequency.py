"""Does the frequency content of a synthetic tumor change Dice? Prints the tests and draws frequency_vs_dice.png.

frequency_25pct.json: Dice on the 20 original test cases, 25% real data, seeds 0-5, one list per condition.
real_rerun and sh_low_rerun are the same settings trained a second time (the occlusion test's models).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, t as tdist, ttest_rel

here = Path(__file__).parent
d = {k: 100 * np.array(v) for k, v in json.loads((here / "frequency_25pct.json").read_text()).items()}
shape, texture = ["sh_low", "sh_mid", "sh_high"], ["tex_low", "tex_high"]
rows = [("round", "Round (no real shape)"), ("copy", "Real shape, unchanged"), ("sh_low", "Shape: low frequencies"),
        ("sh_mid", "Shape: mid frequencies"), ("sh_high", "Shape: high frequencies"), ("sh_all", "Shape: all frequencies"),
        ("tex_flat", "Texture: none"), ("tex_low", "Texture: low frequencies"), ("tex_high", "Texture: high frequencies"),
        ("tex_all", "Texture: all frequencies")]

print("Do the conditions differ from each other? (Friedman test, all trained for the same number of steps)")
for name, group in (("3 shape bands", shape), ("4 texture conditions", ["tex_flat", "tex_low", "tex_high", "tex_all"]),
                    ("all 10 conditions", [k for k, _ in rows])):
    print(f"  {name}: p = {friedmanchisquare(*[d[k] for k in group]).pvalue:.2f}")
for a, b in (("sh_low", "sh_mid"), ("sh_low", "sh_high"), ("sh_mid", "sh_high"), ("tex_low", "tex_high")):
    g = d[a] - d[b]
    half = tdist.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
    print(f"  {a} - {b}: {g.mean():+.1f} (95% interval {g.mean() - half:+.1f} to {g.mean() + half:+.1f}, p = {ttest_rel(d[a], d[b]).pvalue:.2f})")
print("Gain over real-only, against the first and the second training of the same real-only models")
for k, label in rows:
    print(f"  {label}: " + ", ".join(f"{(d[k] - d[r]).mean():+.1f} (p = {ttest_rel(d[k], d[r]).pvalue:.2f})" for r in ("real", "real_rerun")))
pool = np.mean([d[k] for k, _ in rows], 0)
print("  average of all 10: " + ", ".join(f"{(pool - d[r]).mean():+.1f} (p = {ttest_rel(pool, d[r]).pvalue:.2f})" for r in ("real", "real_rerun")))
g = d["sh_low_rerun"] - d["real_rerun"]
print(f"  low shape frequencies, both models retrained: {g.mean():+.1f} (p = {ttest_rel(d['sh_low_rerun'], d['real_rerun']).pvalue:.2f})")

ink, muted, blue = "#0b0b0b", "#52514e", "#2a78d6"
fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
for r, label, ha, dx in (("real", "Real-only, 1st training", "right", -0.08), ("real_rerun", "Real-only, 2nd training", "left", 0.08)):
    ax.axvline(d[r].mean(), color=muted, lw=1.2, ls="--", zorder=1)
    ax.text(d[r].mean() + dx, -1.0, f"{label}: {d[r].mean():.1f}", ha=ha, va="center", fontsize=8, color=muted)
for y, (k, label) in enumerate(rows):
    ax.scatter(d[k], [y] * len(d[k]), s=22, color=blue, alpha=0.35, lw=0, zorder=2, label="One seed" if y == 0 else None)
    ax.scatter(d[k].mean(), y, s=70, color=blue, edgecolor="white", lw=1.5, zorder=3, label="Mean of 6 seeds" if y == 0 else None)
ax.set_yticks(range(len(rows)), [label for _, label in rows], fontsize=9, color=ink)
ax.set_ylim(len(rows) - 0.4, -1.5)
ax.set_xlabel("Dice (points), 25% real data, 20 test cases", fontsize=9, color=muted)
ax.tick_params(length=0, colors=muted); ax.tick_params(axis="y", colors=ink)
ax.grid(axis="x", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.93), labelcolor=muted)
ax.set_title("No detectable effect of tumor frequency on Dice", loc="left", fontsize=11, color=ink)
fig.tight_layout()
fig.savefig(here / "frequency_vs_dice.png")
