# =====================================================
# PREDIKSI TINGKAT STRES MAHASISWA MENGGUNAKAN SVC
# =====================================================

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# MEMBACA DATASET
# =====================================================

df = pd.read_csv("Survey tingkat stress mahasiswa.csv.csv")

print("Jumlah Data :", len(df))

# =====================================================
# FUNGSI EKSTRAK ANGKA DARI TEKS
# =====================================================

def ambil_angka(teks):

    if pd.isna(teks):
        return np.nan

    teks = str(teks).replace(",", ".")

    angka = re.findall(r'\d+\.?\d*', teks)

    if len(angka) > 0:
        return float(angka[0])

    return np.nan

# =====================================================
# SESUAIKAN DENGAN NAMA KOLOM DATASET
# =====================================================

kolom_tidur = df.columns[1]
kolom_tugas = df.columns[2]
kolom_belajar = df.columns[3]
kolom_stress = df.columns[-1]

# =====================================================
# PREPROCESSING
# =====================================================

df["Tidur"] = df[kolom_tidur].apply(ambil_angka)
df["Tugas"] = df[kolom_tugas].apply(ambil_angka)
df["Belajar"] = df[kolom_belajar].apply(ambil_angka)

df["Stress"] = df[kolom_stress]

df = df.dropna()

# =====================================================
# MEMBUAT KATEGORI STRES
# =====================================================

def kategori_stress(nilai):

    nilai = float(nilai)

    if nilai <= 3:
        return "Rendah"

    elif nilai <= 7:
        return "Sedang"

    else:
        return "Tinggi"

df["Kategori_Stress"] = df["Stress"].apply(kategori_stress)

# =====================================================
# FITUR DAN TARGET
# =====================================================

X = df[["Tidur", "Tugas", "Belajar"]]

y = df["Kategori_Stress"]

# =====================================================
# LABEL ENCODING
# =====================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

# =====================================================
# SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# NORMALISASI
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# MODEL SVC
# =====================================================

model = SVC(
    kernel='rbf',
    C=1,
    gamma='scale'
)

model.fit(X_train, y_train)

# =====================================================
# PREDIKSI
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# EVALUASI MODEL
# =====================================================

akurasi = accuracy_score(y_test, y_pred)

print("\n===== HASIL EVALUASI =====")
print("Akurasi :", round(akurasi * 100, 2), "%")

print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix SVC")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.tight_layout()
plt.show()

# =====================================================
# CONTOH PREDIKSI DATA BARU
# =====================================================

print("\n===== CONTOH PREDIKSI =====")

# tidur=5 jam
# tugas=8 tugas
# belajar=4 jam

data_baru = pd.DataFrame({
    "Tidur": [5],
    "Tugas": [8],
    "Belajar": [4]
})

data_baru = scaler.transform(data_baru)

hasil = model.predict(data_baru)

print(
    "Prediksi Tingkat Stress :",
    encoder.inverse_transform(hasil)[0]
)