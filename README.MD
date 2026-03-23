# Myocardial Perfusion Segmentation (U-Net)

Proyek ini bertujuan untuk melakukan segmentasi citra SPECT Myocardial Perfusion menggunakan model Deep Learning (U-Net).

# Struktur Project

DataScience3/
│
├── data/
│ ├── dataset3/ # Data asli (DICOM + NIfTI)
│ ├── processed2d/ # Hasil preprocessing (2D slice)
│ ├── split/ # Train / Val / Test
│
├── models/
│ ├── unet_model_best.h5
│ ├── unet_finetune_best.h5
│
├── src/
│ ├── preprocessing.py
│ ├── splitdata.py
│ ├── dataset.py
│ ├── train.py
│ ├── train_finetune.py
│ ├── evaluate.py

# DATASET myocardial-perfusion-scintigraphy-image-database-1.0.0

- Folder Dicom
- Folder Nifti
- Data Description
- Demographics.csv
- extract_dicom.py

# PIPLINE

1. EDA

2. Quality Assurance (QA)

- Matching Data Dicom dan Nifti
- Menyamakan Ukuran
- cek data eror
- slice kosong dibuang

3. Preprocessing

- Load DICOM & NIfTI
- Konversi 3D → 2D slice
- Normalisasi pixel (0–1)
- Resize (default: 64x64)
- Simpan sebagai .npy

4. Split Data

- membagi data dengan persentase 80:10:10
- 80 training
- 10 validation
- 10 test

5. Training

- Model Unet
- Optimizer Adam
- Learning Rate 1e-4
- loss : bce + diceloss
- augmentasi : flip,rotate,
- epoch 100

6. Fine Tuning (Training 2)

- Load Model terbaik
- Learning Rate 1e-5
- epoch 20
- fokus perbaikan dan detail segmentasi

7. Evaluated and Visualisasi

- rata rata dari seluruh test data

# MODEL

- Architecture: U-Net
- Input size: 64x64
- Output: Binary segmentation mask
