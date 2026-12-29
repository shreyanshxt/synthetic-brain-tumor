#Synthetic Brain Tumor Generation Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-red)
![Status](https://img.shields.io/badge/Status-Research-green)
![Notebook](https://img.shields.io/badge/Format-Jupyter-orange)

> **Turn one real, tumor-free brain MRI into many 3D tumor-affected scans, each with its ground-truth segmentation mask**  
> Designed for **data augmentation, model robustness, and medical AI research**.

---

##Overview

This project provides a **3D synthetic tumor generation framework** for brain MRI scans using:

- Morphological operations  
- Gaussian smoothing & deformation  
- Neuroimaging libraries (ANTs, NiBabel, Nilearn)  
- Interactive visualization with Plotly  

The generated tumors can be seamlessly fused into real MRI volumes, making the dataset suitable for:
- Tumor segmentation
- Tumor detection
- Synthetic data augmentation
- Medical deep learning experiments

---

## 🔬 Key Features

✅ Realistic 3D tumor shape synthesis  
✅ Smooth anatomical blending  
✅ Multi-stage morphological refinement  
✅ NIfTI-compatible medical imaging  
✅ Interactive 3D visualizations  
✅ Plug-and-play with deep learning pipelines  

---
## Quick start

```bash
git clone https://github.com/shreyanshxt/synthetic-brain-tumor.git
cd synthetic-brain-tumor
pip install -r requirements.txt

# From one healthy scan, write 50 different tumor-affected scans plus their masks
PYTHONPATH=src python -m synth.generate --input t1.nii.gz --n 50 --out data/synth/ --config configs/tumor.yaml

# Run the tests
pytest
```

Or from Python:

```python
from synth.tumor import TumorParams, insert_tumor
new_volume, mask = insert_tumor(volume, seed=42, params=TumorParams(radius_range=(5, 15)))
```

Each scan gets 1 to 3 tumors (configurable), each with a necrotic core, an enhancing rim and surrounding edema. Masks use BraTS labels: 0 background, 1 necrotic core, 2 edema, 3 enhancing tumor; whole tumor is `mask > 0`.

### Tumor shapes learned from real tumors

Tumors are not spheres, so shapes come from real ones instead of ellipsoids. [`synth/shapes.py`](src/synth/shapes.py) takes each real tumor mask, measures from its centre how far each layer (necrotic core, tumor core, edema) reaches in every direction, and splits that radial map into frequencies with spherical harmonics (low degrees = overall size and elongation, high degrees = lobes and spikes). A new tumor starts from a randomly rotated real tumor, replaces part of its frequencies with fresh random ones that carry the same power per frequency as real tumors (`shape_novelty`), and is painted back into the scan layer by layer.

The bundled bank (`src/synth/shape_bank.npz`) was fitted on the 482 usable training masks of the Medical Segmentation Decathlon brain tumour task (BraTS 2016/2017 data, CC BY-SA 4.0). Its non-enhancing label is used as the necrotic core. On a voxel sphericity measure (1.0 = sphere), real tumor cores score a median 0.42, the old noisy ellipsoids 0.66 and the learned shapes 0.46.

![Real vs. old vs. learned tumor shapes](results/tumor_shapes.png)

Fit your own bank on BraTS 2021 masks and point the config at it:

```bash
PYTHONPATH=src python -m synth.shapes --masks data/real --out my_bank.npz   # then shape_bank: my_bank.npz
```

Set `shape_bank: ""` to get the old ellipsoid shapes back.

To see how this works on one tumor (boundary and frequency heatmaps of a real tumor and its replica, power per degree, and similarity scores), run `PYTHONPATH=src python -m synth.freq_demo`:

![Frequencies of one real tumor and its synthetic replica](results/frequency_demo.png)

### Frequency controls (shape bands and real texture)

- `novelty_band: [lo, hi]` renews only those spherical-harmonic degrees of a real tumor shape, so `[1, 3]` changes coarse shape and `[7, 10]` only the fine lobes.
- `python -m synth.texture --real data/real --out texture_bank.npz` measures, on the real training cases only, each tumor layer's level against normal tissue, its contrast and the 3D power spectrum of its texture. Set `texture_bank` to use them: layers are painted at the real level with a random texture of the real spectrum, and `texture_band: [lo, hi]` keeps only part of that spectrum.
- `synth.train` now has `--arms real mix pretrain` (pretrain = synthetic first, then fine-tune on real), `--patch 128 128 128` (native-resolution crops instead of resizing) and `--steps` (same training budget for every arm).

[`colab_frequency_paper.ipynb`](colab_frequency_paper.ipynb) runs the whole plan in three stages: baseline fix with the three arms, the shape-band ablation against round and copied-real shapes, and the texture-spectrum conditions, then paired tests against real-only and whether spectral similarity predicts Dice.

[`colab_fair_pilot.ipynb`](colab_fair_pilot.ipynb) is a small matched test of real-only against pasted real tumors: equal training steps, donors limited to each run's own real cases, augmentation, and 200 test cases (`python -m synth.pilot`). [`colab_fair_10.ipynb`](colab_fair_10.ipynb) repeats it at 10% real data with 10 seeds and adds generated tumors whose shape and texture libraries come only from each run's own real cases (`python -m synth.fair_data`).

[`colab_fair_ucsf.ipynb`](colab_fair_ucsf.ipynb) repeats the 10% test on a second dataset, UCSF-PDGM, using only patients that TCIA does not list as BraTS 2021 cases (199) and whose tumor has a core the generator can learn from (119, mostly glioblastomas) (`python -m synth.prepare_ucsf`).

[`colab_fair_nnunet.ipynb`](colab_fair_nnunet.ipynb) repeats the 8-case test on BraTS and UCSF with nnU-Net's network and training recipe instead of the small U-Net (`python -m synth.pilot --net nnunet`). With 10 seeds each, generated tumors gave no detectable gain on BraTS (+0.05 Dice points, 95% interval -1.9 to 2.0, [`results/fair_nnunet_brats.json`](results/fair_nnunet_brats.json)) or UCSF (-0.3, -1.2 to 0.5, [`results/fair_nnunet_ucsf.json`](results/fair_nnunet_ucsf.json)).

Every tumor parameter lives in [`configs/tumor.yaml`](configs/tumor.yaml), and the same seed always gives the same volume and mask. The original exploration is in `synthetic_tumor.ipynb`.

![Tumor Inserted](axial_slice.png)
![Tumor Inserted Section 2](sagittal_slice.png)
## Does it help segmentation? (experiments)

Easiest path: open [`colab_all_in_one.ipynb`](colab_all_in_one.ipynb) in Colab (GPU runtime), set your data paths in one cell and run it top to bottom. It pulls the latest code from this repo, draws the frequency heatmap demo, prepares BraTS, generates synthetic cases with the learned (irregular) and the old round shapes, runs the audit and the training grid for each, and plots Dice vs. real-data fraction for both.

Multi-channel scans work too: pass a 4D NIfTI `(X, Y, Z, C)` (e.g. T1, T1ce, T2, FLAIR) and set `channel_gains` in the config. All channels share one tumor shape and mask.

```bash
# 0. Convert BraTS 2021 folders to the *_img / *_mask layout
PYTHONPATH=src python -m synth.prepare_brats --brats BraTS2021_Training_Data --out data/real --max-cases 100

# 1. Make synthetic cases from healthy scans (writes *_img.nii.gz and *_mask.nii.gz)
PYTHONPATH=src python -m synth.generate --input healthy_4ch.nii.gz --n 100 --out data/synth/ --config configs/tumor.yaml

# 2. Low-data grid: 3D U-Net, real-only vs real+synthetic, 10/25/50% of real cases, 3 seeds, fixed patient-level test set
PYTHONPATH=src python -m synth.train --real data/real --synth data/synth --out runs/

# 3. Shortcut audit: can a classifier tell synthetic tumors from real ones? (AUC near 0.5 is good)
PYTHONPATH=src python -m synth.audit --real data/real --synth data/synth
```

`data/real` holds BraTS cases in the same `*_img.nii.gz` / `*_mask.nii.gz` layout. Results (Dice, HD95 per run) go to `runs/results.json`.

## Results

### Do synthetic tumors help? (matched tests, 26 Dec 2026)

**On BraTS with 8 real cases, yes, by a small margin. A repeat on UCSF did not confirm it, and no gain was seen with 20 real cases.**

![Dice gain over real-only in the matched tests](results/fair_tests.png)

| Real cases per run | Pretrained on | Dice (real-only) | Gain, points (95% t-interval over seeds) | p |
|---|---|---|---|---|
| BraTS, 8 (10%), 10 seeds | Generated tumors | 74.3 (72.3) | **+2.0** (0.6 to 3.4) | 0.017, corrected |
| BraTS, 8 (10%), 10 seeds | Pasted real tumors (`blend`) | 73.7 (72.3) | **+1.5** (0.2 to 2.7) | 0.028, corrected |
| UCSF, 8, 15 seeds | Generated tumors | 80.8 (80.0) | +0.8 (0.02 to 1.52) | 0.088, corrected |
| UCSF, 8, 15 seeds | Pasted real tumors (`blend`) | 80.2 (80.0) | +0.2 (-0.30 to 0.75) | 0.38, corrected |
| BraTS, 20 (25%), 5 seeds | Pasted real tumors (`blend`) | 74.8 (75.6) | -0.8 (-2.5 to 1.0) | 0.28 |

Every model trains for the same number of steps, synthetic tumors are made only from the real cases of the same run, and testing uses 220 cases on BraTS and 79 on UCSF. No significant difference between generated and pasted tumors was found (p = 0.37 on BraTS, 0.07 on UCSF). HD95 does not improve on BraTS.

For generated tumors on UCSF, a bootstrap that also resamples the test cases gives -0.06 to 1.66, which includes zero. `synth.pilot --report` prints this bootstrap interval; the table shows the t-interval. The UCSF cases are patients who are not in BraTS 2021 and whose tumor has a core, mostly glioblastoma.

The two BraTS tests also differ in seeds and in synthetic cases per real case (5 at 10%, 1 at 25%), so they do not prove that the gain disappears because of the extra labels. Two of the 30 models at 10% (seed 0) ran on much slower hardware; without that seed both gains remain.

Data: [`results/fair_10.json`](results/fair_10.json), [`results/fair_ucsf.json`](results/fair_ucsf.json), [`results/fair_pilot_25.json`](results/fair_pilot_25.json). Print all numbers with `PYTHONPATH=src python -m synth.pilot --out results/fair_10.json --report`; redraw the figure with `python results/plot_fair.py`. The paper is in [`paper/`](paper/).

### Do the tumor's frequencies matter?

![Dice for each shape and texture frequency condition](results/frequency_vs_dice.png)

No effect was detected. The three shape bands do not differ from each other (Friedman p = 0.74), and neither do the four texture conditions (p = 0.20). These comparisons are between synthetic conditions that all trained for the same number of steps, so the unequal steps do not bias them. They are small, though (6 seeds, 20 test cases): differences of 1 to 4 points could have been missed, so this is not proof that frequency is irrelevant.

This experiment cannot show a gain over real-only, because real-only trained for half as many steps. Averaged over all 10 it is +1.6 points against the first training of the real-only models and +0.2 (p = 0.51) against a second training of the same models. Data and tests: [`results/frequency_25pct.json`](results/frequency_25pct.json), `python results/plot_frequency.py`.

### First experiment (T1, mixing synthetic with real)

Question: does synthetic tumor augmentation help whole-tumor segmentation when real data is scarce? Setup: 3D U-Net (MONAI) at 96³, 100 BraTS-format cases with 20% held out by patient, T1 only, 3 seeds. Healthy scans are IXI T1, skull-stripped with HD-BET and registered onto the BraTS grid (`synth.prepare_ixi`). Mean ± std over seeds.

| Real data used | Dice, real only | Dice, real + synthetic | HD95 (voxels), real only | HD95, real + synthetic |
|---|---|---|---|---|
| 10% | **0.407 ± 0.018** | 0.308 ± 0.060 | **17.5 ± 4.4** | 23.1 ± 4.4 |
| 25% | **0.573 ± 0.011** | 0.540 ± 0.014 | **10.4 ± 1.5** | 12.7 ± 0.5 |
| 50% | 0.652 ± 0.021 | **0.668 ± 0.024** | 9.3 ± 2.1 | **8.0 ± 1.4** |

![Dice vs. real-data fraction](results/dice_vs_fraction.png)

**Finding:** in this setup synthetic data did not help in the low-data regime (it hurt at 10% and 25%) and gave a small gain at 50% real data (+0.016 Dice, about one standard deviation, so not conclusive). Raw numbers: [`results/results_run2.json`](results/results_run2.json).

Limits: small 3D U-Net on whole-volume 96³ resizing, a test set of about 20 cases, 3 seeds, whole-tumor label only, and procedural tumors that are simple blobs with a core and edema. An earlier run that used a raw (skull-on) IXI scan gave a real-vs-synthetic classifier AUC of 0.997, which is why healthy scans must be registered first. `synth.autotune` can tune the generator on validation Dice; its equal-training-budget comparison has not been re-run yet, so no tuned result is reported.

**Healthy scans matter:** BraTS is skull-stripped and co-registered, so healthy scans from other datasets (e.g. IXI) must be brought into the same space first: `python -m synth.prepare_ixi` skull-strips with HD-BET and registers onto a BraTS reference. HD-BET's weights come from Zenodo, which often answers 403 on Colab; `synth.hdbet_weights` (run automatically) also tries this repo's GitHub release and checks the MD5, and `python -m synth.hdbet_weights --zip release_v1.5.0.zip` installs a zip you downloaded in a browser from [Zenodo](https://zenodo.org/records/14445620). Use one modality (T1 or T2), and the same channel for the real data (`prepare_brats --channels t1`).

**Closed-loop tuning:** `python -m synth.autotune` searches the generator settings (tumor brightness sign, size, edge blur, edema, ...) to maximise validation Dice, scores the best settings once on the held-out test set, and writes `best_tumor.yaml`.

Next experiments: cap synthetic cases relative to real ones (`--synth-ratio`), use several healthy scans, and pretrain on synthetic then fine-tune on real.

## Pipeline Architecture

```text
MRI Volume
   │
   ├── Random Tumor Seed Generation
   │
   ├── Morphological Expansion
   │     ├── Erosion
   │     ├── Closing
   │
   ├── Gaussian Smoothing
   │
   ├── Intensity Blending
   │
   └── Synthetic Tumor MRI + Segmentation Mask
```

## Repository layout

```text
synthetic-brain-tumor/
├── src/synth/tumor.py         # insert_tumor(volume, seed, params) -> (volume, mask)
├── src/synth/generate.py      # CLI: python -m synth.generate
├── src/synth/prepare_brats.py # BraTS folders -> *_img / *_mask NIfTI pairs
├── src/synth/hdbet_weights.py # HD-BET weights with mirrors + MD5 check
├── src/synth/prepare_ixi.py   # IXI scans -> skull-stripped, BraTS-grid healthy scans (HD-BET + ANTs)
├── src/synth/autotune.py      # Optuna loop: tune generator settings on validation Dice
├── src/synth/train.py         # real-only vs real+synthetic 3D U-Net grid (MONAI)
├── src/synth/audit.py         # real-vs-synthetic shortcut audit
├── configs/tumor.yaml         # tumor parameters and seed
├── tests/test_tumor.py        # shape, non-empty mask, determinism, CLI
├── colab_all_in_one.ipynb     # Colab: prepare data, audit, train, plot
├── synthetic_tumor.ipynb      # original exploration notebook
├── autoencoder_vae_skip_grayscale.ipynb  # 2D VAE experiment
└── requirements.txt           # pinned dependencies
```
