# 🎓 Prediksi Tingkat Stres Mahasiswa
### Menggunakan K-Nearest Neighbors (KNN)

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📋 Deskripsi Proyek

Proyek ini bertujuan untuk **memprediksi tingkat stres mahasiswa** berdasarkan data survei menggunakan algoritma **K-Nearest Neighbors (KNN)**. Dataset diperoleh dari survei mahasiswa yang mencakup berbagai faktor akademik seperti durasi tidur, jumlah tugas, waktu belajar, beban tugas, dan frekuensi stres yang dirasakan.

---

## 📂 Struktur Proyek

```
📁 Project Statistik/
│
├── 📄 project_Naila_Nurul.py
└── 📊 Survey tingkat stress mahasiswa.csv (1).csv
```

---

## 📊 Dataset

| Keterangan | Detail |
|---|---|
| Sumber | Survei Google Form |
| Jumlah Data | 100 responden |
| Jumlah Fitur | 5 fitur |
| Target | Tingkat stres (skala 1–10) |

### Fitur yang Digunakan

| No | Nama Fitur | Tipe | Keterangan |
|---|---|---|---|
| 1 | Tidur | Numerik | Rata-rata jam tidur per hari |
| 2 | Tugas | Numerik | Jumlah tugas akademik per minggu |
| 3 | Belajar | Numerik | Jam belajar/mengerjakan tugas per hari |
| 4 | Beban | Ordinal | Sangat Ringan → Sangat Berat (skala 1–6) |
| 5 | Frekuensi | Ordinal | Tidak Pernah → Sangat Sering (skala 1–5) |

### Target

Tingkat stres mahasiswa dalam skala **1 hingga 10** berdasarkan persepsi responden.

---

## ⚙️ Alur Pemrosesan Data

```
Dataset CSV
    │
    ▼
Preprocessing
  ├── Ekstrak angka dari teks (regex)
  ├── Ordinal Encoding (Beban & Frekuensi)
  ├── LabelEncoder (Target)
  └── Drop missing values
    │
    ▼
Split Data
  └── 70% Training | 15% Validasi | 15% Testing
    │
    ▼
Normalisasi (StandardScaler)
    │
    ▼
Pencarian K Terbaik (k = 1 hingga 15)
    │
    ▼
Training Model KNN
    │
    ▼
Evaluasi
  ├── Accuracy Score
  ├── Classification Report
  ├── Confusion Matrix
  └── Cross-Validation (5-fold)
```

---

## 🤖 Algoritma: K-Nearest Neighbors (KNN)

### Cara Kerja
KNN memprediksi kelas data baru berdasarkan **K tetangga terdekat** dalam ruang fitur. Jarak dihitung menggunakan Euclidean Distance setelah seluruh fitur dinormalisasi dengan **StandardScaler**.

### Pencarian K Terbaik

Program secara otomatis mencari nilai K terbaik dari rentang **K = 1 hingga 15** berdasarkan akurasi tertinggi pada data testing.

```python
for k in range(1, 16):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
```

## 📊 Visualisasi Hasil

### 🔹 Pencarian Nilai K Terbaik
![Grafik K](grafik_nilai_k.png)

### 🔹 Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### 🔹 Perbandingan Akurasi
![Akurasi](perbandingan_akurasi.png)


### Hasil Evaluasi

| Metrik | Nilai |
|---|---|
| K Terbaik | 3 |
| Akurasi Testing | **55%** |
| Cross-Validation rata-rata (5-fold) | 18.00% |
| Train Size | 80 data (80%) |
| Test Size | 20 data (20%) |

---

## 🛠️ Cara Menjalankan

### 1. Clone Repository
```bash
git clone https://github.com/nayo890/Naila-Nurul-Lathifah-F5212510010
cd prediksi-stres-mahasiswa
```

### 2. Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 3. Jalankan Program
```bash
python project_Naila_Nurul.py
```

---

## 📦 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
matplotlib>=3.6.0
seaborn>=0.12.0
```

## 👤 Author

**Naila Nurul Lathifah**
- 📧 Email: nailanurul098@gmail.com
- 🏫 Universitas: Universitas Tadulako
- 📅 Tahun: 2026

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademik. Bebas digunakan dengan mencantumkan sumber.
  
