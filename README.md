# 🌿 Klasifikasi Penyakit Tanaman — MobileNetV2 (PyTorch)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Proyek *deep learning* untuk mendeteksi **spesies tanaman dan kondisi/penyakitnya** dari citra daun menggunakan **MobileNetV2 pretrained (ImageNet)**. Label diubah ke format **one-hot multi-label**, model dilatih dalam **2 fase** (freeze → fine-tune) dengan **early stopping**, lalu dievaluasi pada data uji dan divisualisasikan sebagai laporan deteksi.

> Notebook asli: `deeplearningT2.ipynb` (di repo ini: `plant_disease_mobilenetv2.ipynb`).

---

## ✨ Fitur

- **Dataset PlantVillage** dari Kaggle ([`arjuntejaswi/plant-village`](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)), diunduh otomatis via `kagglehub`.
- **Format multi-label one-hot** (`pd.get_dummies`) dengan `BCEWithLogitsLoss`.
- **Split data** 70% train / 15% validasi / 15% test.
- **Custom `PlantDataset`** (PyTorch `Dataset`) dengan augmentasi: horizontal flip, rotasi 10°, normalisasi ImageNet, resize 224×224.
- **Arsitektur `CustomMobilenetV2`**:
  - Backbone MobileNetV2 (`IMAGENET1K_V1`) dibekukan pada fase awal.
  - Classifier baru: `Dropout(0.2)` → `Linear(1280, output_size)` (tanpa sigmoid karena memakai `BCEWithLogitsLoss`).
- **Callback early stopping** (`patience=3`) yang otomatis menyimpan model terbaik ke `model_output/best_model.pt` dan merutekan plot loss.
- **2-phase training**:
  - **Phase 1 — Adaptation:** hanya classifier dilatih, Adam `lr=1e-3`, 5 epoch.
  - **Phase 2 — Fine-tuning:** semua layer dilatih, Adam `lr=1e-5`, 5 epoch.
- **Evaluasi test set**: accuracy, loss, classification report, confusion matrix.
- **Visualisasi prediksi multi-label**: probabilitas sigmoid + threshold, grafik batang top-5 probabilitas per gambar.
- **`smart_label_parser`**: memisahkan nama spesies dan penyakit dari label dataset (mis. `Apple___Apple_scab` → *Apple* + *Apple Scab*) untuk ditampilkan dalam kartu laporan deteksi.

---

## 📁 Struktur Repository

```
plant-disease-classification-mobilenetv2/
├── plant_disease_mobilenetv2.ipynb   # Notebook utama (Colab/Jupyter)
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## ⚙️ Alur Notebook

| Sel | Isi |
|-----|-----|
| 1 | Download dataset PlantVillage via `kagglehub` |
| 2 | Membuat DataFrame `filepath` + `label`, one-hot encoding, split train/val/test |
| 3 | `PlantDataset`, transformasi augmentasi, `DataLoader` |
| 4 | Definisi `CustomMobilenetV2`, class `Callback` (early stopping & plot), fungsi `loop_fn` |
| 5 | Training 2 fase (Adaptation → Fine-Tuning) |
| 6 | Evaluasi data test: akurasi, loss, classification report, confusion matrix |
| 7 | Prediksi multi-label dengan threshold & grafik probabilitas top-5 |
| 8 | Visualisasi laporan deteksi (spesies + penyakit) dengan parser label pintar |

---

## 🚀 Cara Menjalankan

1. Clone repo:
   ```bash
   git clone https://github.com/Kawankita/plant-disease-classification-mobilenetv2.git
   cd plant-disease-classification-mobilenetv2
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Siapkan kredensial Kaggle untuk `kagglehub` (file `kaggle.json` dari *Kaggle → Account → Create New API Token*, letakkan di `~/.kaggle/kaggle.json`).
4. Buka notebook di Jupyter/Colab (disarankan GPU), jalankan sel berurutan. Dataset akan otomatis diunduh.

---

## 📦 Kebutuhan

Lihat `requirements.txt`. Library utama: `torch`, `torchvision`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `pillow`, `tqdm`, `kagglehub`.

---

## 📄 Lisensi

MIT © 2026 Rizky Afriansyah
