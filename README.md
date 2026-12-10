# 🛰️ Deep Learning Satellite Imagery Change Detection (PyTorch)

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python%203.9+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Computer%20Vision-Remote%20Sensing-brightgreen?style=for-the-badge" alt="Remote Sensing" />
  <img src="https://img.shields.io/badge/Architecture-Siamese%20CNN%20%2F%20UNet-blue?style=for-the-badge" alt="UNet" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

---

## 📌 Overview / Loyiha haqida

### English
This repository contains an end-to-end deep learning research pipeline for **Bitemporal Satellite Image Change Detection** implemented in **PyTorch**. The workflow extracts geospatial sub-patches from high-resolution satellite raster acquisitions (2020 vs 2024), generates binary change masks, and trains a deep convolutional neural network (Siamese feature extractor / UNet-based segmentation) to identify urbanization, land-cover changes, and new infrastructure developments.

### O‘zbekcha
Ushbu loyiha **PyTorch** muhitida yaratilgan, sun'iy yo'ldosh tasvirlaridagi o'zgarishlarni aniqlovchi (**Change Detection**) to'liq Deep Learning tadqiqot platformasidir. Loyiha katta hajmdagi sun'iy yo'ldosh rasmlaridan kichik patchlar (sub-rasmlar) kesib olish, o'zgarish maskalarini (labels) yaratish, ma'lumotlar to'plamini shakllantirish hamda 2020 va 2024 yillar oralig'idagi o'zgarishlarni chuqur o'qitish modellari orqali aniqlashga mo'ljallangan.

---

## 🔬 Pipeline Workflow / Ishlash bosqichlari

1. **Patch Extraction (`Patches.py`):** Cuts massive TIFF satellite rasters into normalized training patches (e.g. 256x256 tiles).
2. **Annotation & Masking (`Label.py`):** Generates binary ground-truth change masks matching multi-temporal coordinates.
3. **PyTorch Dataset (`Dataset.py`):** Custom `torch.utils.data.Dataset` loader supporting data augmentation, normalization, and tensor batching.
4. **Model Training (`Train.py` & `train2.py`):** Trains the deep Siamese / UNet segmentation model with customized Loss functions (BCE + Dice Loss).
5. **Evaluation & Inference (`Test.py`):** Evaluates model precision, recall, F1-score, and IoU (Intersection over Union).

---

## 📁 Repository Structure / Tuzilishi

```text
├── Dataset.py            # PyTorch Dataset & DataLoader implementation
├── Label.py              # Ground-truth binary change mask generator
├── Patches.py            # Sub-patch cutting utility for large TIF rasters
├── Train.py              # Main model training loop with validation
├── train2.py             # Alternative training configuration & optimizer setup
├── Test.py               # Evaluation, metrics calculation (IoU/F1), and inference
├── graphs/               # Training loss and accuracy progression curves
└── patches_stats.json    # Distribution metrics and patch statistics
```

---

## 🛠️ Requirements & Quickstart

1. Clone repository:
   ```bash
   git clone https://github.com/KhumoyunSaydullayev/Satellite-Change-Detection-PyTorch.git
   cd Satellite-Change-Detection-PyTorch
   ```
2. Install requirements:
   ```bash
   pip install torch torchvision numpy opencv-python matplotlib rasterio tqdm
   ```
3. Generate patches from bitemporal satellite rasters:
   ```bash
   python Patches.py
   ```
4. Generate masks:
   ```bash
   python Label.py
   ```
5. Start model training:
   ```bash
   python Train.py
   ```

---

## 👨‍💻 Author
**Khumoyun Saydullayev**  
Master's Degree Research - KIUT  
GitHub: [@KhumoyunSaydullayev](https://github.com/KhumoyunSaydullayev)
