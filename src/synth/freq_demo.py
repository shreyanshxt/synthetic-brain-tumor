"""One-tumor walkthrough of the shape generator: frequencies of a real tumor, its replica, and how alike they are.

Takes one real tumor from the shape bank, mixes its spherical-harmonic coefficients with fresh ones the
same way sample_shape does (but without the random rotation, so the two shapes can be overlaid), and
draws one figure: boundary heatmaps, frequency heatmaps, power per degree and similarity scores.

  PYTHONPATH=src python -m synth.freq_demo --tumor 102 --novelty 0.5 --out results/frequency_demo.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from synth.shapes import DEFAULT_BANK, GRID, degree_of_coef, layer_masks, sh_basis

CORE = 1  # layer shown in the heatmaps: tumor core


def grid_dirs():
    polar, azim = np.linspace(0, np.pi, GRID[0]), np.linspace(-np.pi, np.pi, GRID[1])
    p, a = np.meshgrid(polar, azim, indexing="ij")
    return np.stack([np.cos(p), np.sin(p) * np.sin(a), np.sin(p) * np.cos(a)], -1).reshape(-1, 3)


def replicate(coefs, bank, novelty, rng):
    """Same frequency swap as shapes.sample_shape: keep degree 0, mix the rest with fresh real-power noise."""
    deg = degree_of_coef(int(np.sqrt(coefs.shape[1])) - 1)
    power = np.stack([(bank[:, :, deg == l] ** 2).mean((0, 2)) for l in range(deg.max() + 1)], 1)[:, deg]
    fresh = rng.standard_normal(coefs.shape) * np.sqrt(power)
    return np.where(deg > 0, np.sqrt(1 - novelty) * coefs + np.sqrt(novelty) * fresh, coefs)


def radii_from(coefs, basis, core_radius):
    r = np.clip((basis @ coefs.T).T.reshape(3, *GRID), 0, None)
    r *= core_radius / max(r[1].mean(), 1e-6)
    r[0] = np.minimum(r[0], r[1])
    r[2] = np.maximum(r[2], r[1])
    return r


def degree_power(c):
    deg = degree_of_coef(int(np.sqrt(c.shape[-1])) - 1)
    return np.array([(c[..., deg == l] ** 2).sum(-1) for l in range(deg.max() + 1)])


def lm_grid(c):
    """Coefficient magnitudes laid out as degree (rows) x order m (columns), NaN where |m| > l."""
    L = int(np.sqrt(len(c))) - 1
    g = np.full((L + 1, 2 * L + 1), np.nan)
    i = 0
    for l in range(L + 1):
        for m in range(-l, l + 1):
            g[l, m + L] = abs(c[i])
            i += 1
    return g


def spectrum_similarity(a, b):
    """Cosine similarity of per-degree power of all three layers (degrees 1+, degree 0 is just size). 1 = same mix."""
    pa, pb = degree_power(a)[1:].ravel(), degree_power(b)[1:].ravel()
    return float(pa @ pb / (np.linalg.norm(pa) * np.linalg.norm(pb)))


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))


def sphericity(m):
    """pi^(1/3) (6V)^(2/3) / A on voxels: 1.0 for a sphere, lower for irregular shapes."""
    faces = sum(np.abs(np.diff(np.pad(m, 1).astype(np.int8), axis=ax)).sum() for ax in range(3))
    return float(np.pi ** (1 / 3) * (6 * m.sum()) ** (2 / 3) / faces)


def masks(radii, half):
    """Paint the layers into a cube of side 2*half+1 centred on the tumor."""
    return layer_masks((2 * half + 1,) * 3, (half,) * 3, radii)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--tumor", type=int, default=102, help="index of the real tumor in the bank")
    a.add_argument("--novelty", type=float, default=0.5, help="shape_novelty used for the replica")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--bank", default="default")
    a.add_argument("--out", default="results/frequency_demo.png")
    a = a.parse_args(argv)

    with np.load(DEFAULT_BANK if a.bank == "default" else a.bank) as z:
        bank, core_r = z["coefs"].astype(np.float64), z["core_radius"]
    real = bank[a.tumor]
    rep = replicate(real, bank, a.novelty, np.random.default_rng(a.seed))
    basis = sh_basis(grid_dirs())
    r_real, r_rep = radii_from(real, basis, core_r[a.tumor]), radii_from(rep, basis, core_r[a.tumor])
    half = int(np.ceil(1.3 * max(r_real.max(), r_rep.max())))
    m_real, m_rep = masks(r_real, half), masks(r_rep, half)

    spec = spectrum_similarity(real, rep)
    d_core, d_whole = dice(m_real[1], m_rep[1]), dice(m_real[2], m_rep[2])
    sph_real, sph_rep = sphericity(m_real[1]), sphericity(m_rep[1])
    bank_sph_median = 0.42  # real cores, README

    # Novelty sweep: how the two scores move as the replica keeps less of the real tumor.
    sweep = np.linspace(0, 1, 11)
    sw = np.zeros((len(sweep), 8, 2))
    for i, n in enumerate(sweep):
        for s in range(8):
            x = replicate(real, bank, n, np.random.default_rng(100 + s))
            sw[i, s] = spectrum_similarity(real, x), dice(m_real[1], masks(radii_from(x, basis, core_r[a.tumor]), half)[1])

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.95], hspace=0.45, wspace=0.3)
    fig.suptitle(f"How the tumor shape generator works on one real tumor  (bank tumor #{a.tumor}, "
                 f"shape_novelty = {a.novelty})", fontsize=15, weight="bold")
    vmax = max(r_real[CORE].max(), r_rep[CORE].max())
    cmax = max(np.nanmax(lm_grid(real[CORE])), np.nanmax(lm_grid(rep[CORE])))
    labelcmap = matplotlib.colors.ListedColormap(["black", "#f2d16b", "#e4572e", "#5b2a86"])
    L = int(np.sqrt(real.shape[1])) - 1
    for row, (name, r, c, m) in enumerate([("REAL tumor", r_real, real, m_real), ("SYNTHETIC replica", r_rep, rep, m_rep)]):
        ax = fig.add_subplot(gs[row, 0])
        lab = np.select([m[0], m[1], m[2]], [3, 2, 1], 0)
        ax.imshow(lab[half], cmap=labelcmap, vmin=0, vmax=3, interpolation="nearest")
        ax.set_title(f"{name}\nmid slice: yellow edema, red core, purple necrosis", fontsize=11)
        ax.axis("off")

        ax = fig.add_subplot(gs[row, 1], projection="3d")
        z, y, x = np.argwhere(m[1][::2, ::2, ::2]).T
        ax.scatter(x, y, z, c=z, cmap="magma", s=3, alpha=0.5, linewidths=0)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title("tumor core in 3D", fontsize=11)

        ax = fig.add_subplot(gs[row, 2])
        im = ax.imshow(r[CORE], cmap="viridis", vmin=0, vmax=vmax, aspect="auto",
                       extent=[-180, 180, 180, 0])
        ax.set_title("boundary heatmap: core radius\nin every direction (voxels)", fontsize=11)
        ax.set_xlabel("azimuth (deg)")
        ax.set_ylabel("polar angle (deg)")
        fig.colorbar(im, ax=ax, fraction=0.046)

        ax = fig.add_subplot(gs[row, 3])
        im = ax.imshow(lm_grid(c[CORE]), cmap="inferno", norm=LogNorm(1e-3, cmax), aspect="auto",
                       extent=[-L - 0.5, L + 0.5, L + 0.5, -0.5])
        ax.set_title("frequency heatmap: |SH coefficient|\nlow degree = size/elongation, high = lobes", fontsize=11)
        ax.set_xlabel("order m")
        ax.set_ylabel("degree l (frequency)")
        fig.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[2, 0:2])
    ls = np.arange(L + 1)
    ax.semilogy(ls, degree_power(real[CORE]), "o-", c="#1f77b4", label="real tumor")
    ax.semilogy(ls, degree_power(rep[CORE]), "s-", c="#e4572e", label="synthetic replica")
    ax.semilogy(ls, degree_power(bank[:, CORE]).mean(1), "--", c="grey", label="average of 482 real tumors")
    ax.set_xlabel("degree l (frequency)")
    ax.set_ylabel("power")
    ax.set_title("frequency distribution: power per degree (tumor core)", fontsize=11)
    ax.legend()
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2])
    ax.plot(sweep, sw[:, :, 0].mean(1), "o-", label="spectrum similarity")
    ax.plot(sweep, sw[:, :, 1].mean(1), "s-", label="core Dice overlap")
    ax.axvline(a.novelty, c="grey", ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("shape_novelty")
    ax.set_title("similarity vs novelty (8 seeds)", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 3])
    ax.axis("off")
    ax.text(0, 1, "SIMILARITY SCORE\n(real vs replica)", fontsize=13, weight="bold", va="top")
    ax.text(0, 0.68, f"Frequency spectrum   {spec:.2f}\n"
                     f"Core shape (Dice)    {d_core:.2f}\n"
                     f"Whole tumor (Dice)   {d_whole:.2f}\n\n"
                     f"Sphericity  real {sph_real:.2f}  replica {sph_rep:.2f}\n"
                     f"(1.0 = sphere; real cores median {bank_sph_median})",
            fontsize=11, family="monospace", va="top")
    ax.text(0, -0.08, "Spectrum ~1 = same mix of frequencies (realistic roughness).\n"
                      "Dice < 1 = a genuinely new shape, not a copy.",
            fontsize=9, color="dimgrey", va="top")

    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print(f"spectrum {spec:.3f}  dice core {d_core:.3f} whole {d_whole:.3f}  "
          f"sphericity real {sph_real:.2f} replica {sph_rep:.2f} -> {a.out}")
    return spec, d_core


if __name__ == "__main__":
    main()
