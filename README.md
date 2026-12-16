# 🧠 Synthetic Brain Tumor Generation Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-red)
![Status](https://img.shields.io/badge/Status-Research-green)
![Notebook](https://img.shields.io/badge/Format-Jupyter-orange)

> **Turn one real, tumor-free brain MRI into many 3D tumor-affected scans, each with its ground-truth segmentation mask**  
> Designed for **data augmentation, model robustness, and medical AI research**.

---

## ✨ Overview

This project provides a **3D synthetic tumor generation framework** for brain MRI scans using:

- 🧬 Morphological operations  
- 🌊 Gaussian smoothing & deformation  
- 🧠 Neuroimaging libraries (ANTs, NiBabel, Nilearn)  
- 🎨 Interactive visualization with Plotly  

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
## 🚀 Quick start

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

Every tumor parameter lives in [`configs/tumor.yaml`](configs/tumor.yaml), and the same seed always gives the same volume and mask. The original exploration is in `synthetic_tumor.ipynb`.

![Tumor Inserted](axial_slice.png)
![Tumor Inserted Section 2](sagittal_slice.png)
## 🧪 Does it help segmentation? (experiments)

Easiest path: open [`colab_all_in_one.ipynb`](colab_all_in_one.ipynb) in Colab (GPU runtime), set your data paths in one cell and run it top to bottom. It prepares BraTS, generates synthetic cases, runs the audit and the training grid, and plots Dice vs. real-data fraction.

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

`data/real` holds BraTS cases in the same `*_img.nii.gz` / `*_mask.nii.gz` layout. Results (Dice, HD95 per run) go to `runs/results.json`. **No results are reported yet:** the training and audit code is smoke-tested on phantoms only.

## 📊 Results so far (run 1, preliminary, negative)

3D U-Net, whole-tumor segmentation, 100 BraTS-format cases (20% held out by patient), 3 seeds, 100 synthetic cases generated from **one** healthy scan. Mean ± std over seeds.

| Real data used | Dice, real only | Dice, real + synthetic | HD95 (voxels), real only | HD95, real + synthetic |
|---|---|---|---|---|
| 10% | **0.427 ± 0.007** | 0.228 ± 0.074 | **19.0 ± 4.7** | 24.9 ± 1.2 |
| 25% | **0.574 ± 0.014** | 0.538 ± 0.034 | **12.3 ± 1.3** | 16.1 ± 3.6 |
| 50% | **0.634 ± 0.030** | 0.595 ± 0.042 | **7.7 ± 1.9** | 13.7 ± 3.6 |

![Dice vs. real-data fraction](results/dice_vs_fraction_run1.png)

**In this run, adding synthetic cases made segmentation worse at every fraction**, most at 10% real data, where 100 synthetic cases outnumbered about 8 real ones. Raw numbers: [`results/results_run1.json`](results/results_run1.json).

Caveats before drawing conclusions:
- All synthetic cases share the anatomy of one healthy scan, so the model sees a single brain 100 times.
- The healthy scan used for this run has not been verified as tumor-free.
- The test set is about 20 cases and each point is 3 seeds.
- Volumes are resized to 96³ and the U-Net is small, so absolute Dice is low.
- The real-vs-synthetic audit (`synth.audit`) has not been run on this setup yet.

**Healthy scans matter:** BraTS is skull-stripped and co-registered, so healthy scans from other datasets (e.g. IXI) must be brought into the same space first: `python -m synth.prepare_ixi` skull-strips with HD-BET and registers onto a BraTS reference. Use one modality (T1 or T2), and the same channel for the real data (`prepare_brats --channels t1`).

**Closed-loop tuning:** `python -m synth.autotune` searches the generator settings (tumor brightness sign, size, edge blur, edema, ...) to maximise validation Dice, scores the best settings once on the held-out test set, and writes `best_tumor.yaml`.

Next experiments: cap synthetic cases relative to real ones (`--synth-ratio`), use several healthy scans, and pretrain on synthetic then fine-tune on real.

## 🧱 Pipeline Architecture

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

## 📁 Repository layout

```text
synthetic-brain-tumor/
├── src/synth/tumor.py         # insert_tumor(volume, seed, params) -> (volume, mask)
├── src/synth/generate.py      # CLI: python -m synth.generate
├── src/synth/prepare_brats.py # BraTS folders -> *_img / *_mask NIfTI pairs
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
