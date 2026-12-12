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
├── configs/tumor.yaml         # tumor parameters and seed
├── tests/test_tumor.py        # shape, non-empty mask, determinism, CLI
├── synthetic_tumor.ipynb      # original exploration notebook
├── autoencoder_vae_skip_grayscale.ipynb  # 2D VAE experiment
└── requirements.txt           # pinned dependencies
```
