# =====================================================
# PREDIKSI TINGKAT STRES MAHASISWA MENGGUNAKAN KNN
# =====================================================

import pandas as pd
import numpy as np
import re

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# MEMBACA DATASET
# =====================================================

df = pd.read_csv("Survey tingkat stress mahasiswa.csv (1).csv")

print("=" * 60)
print("JUMLAH DATA :", len(df))
print("=" * 60)

# =====================================================
# FUNGSI EKSTRAK ANGKA
# =====================================================

def ambil_angka(teks):

    if pd.isna(teks):
        return np.nan

    teks = str(teks)

    angka = re.findall(r"\d+", teks)

    if len(angka) > 0:
        return float(angka[0])

    return np.nan

# =====================================================
# FITUR NUMERIK
# =====================================================

df["Tidur"] = df.iloc[:, 1].apply(ambil_angka)
df["Tugas"] = df.iloc[:, 2].apply(ambil_angka)
df["Belajar"] = df.iloc[:, 3].apply(ambil_angka)

# =====================================================
# ENCODING BEBAN TUGAS
# =====================================================

beban_map = {
    "sangat ringan": 1,
    "ringan": 2,
    "lumayan ringan": 3,
    "lumayan berat": 4,
    "berat": 5,
    "sangat berat": 6
}

df["Beban"] = (
    df.iloc[:, 4]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(beban_map)
)

# =====================================================
# ENCODING FREKUENSI STRES
# =====================================================

frekuensi_map = {
    "tidak pernah": 1,
    "jarang": 2,
    "kadang-kadang": 3,
    "sering": 4,
    "sangat sering": 5
}

df["Frekuensi"] = (
    df.iloc[:, 5]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(frekuensi_map)
)

# =====================================================
# TARGET
# =====================================================

df["Target"] = (
    df.iloc[:, 6]
    .astype(str)
    .str.strip()
)

# =====================================================
# DATA FINAL
# =====================================================

df_model = df[
    [
        "Tidur",
        "Tugas",
        "Belajar",
        "Beban",
        "Frekuensi",
        "Target"
    ]
].dropna()

print("\nDistribusi Target:")
print(df_model["Target"].value_counts())

# =====================================================
# FITUR DAN TARGET
# =====================================================

X = df_model[
    [
        "Tidur",
        "Tugas",
        "Belajar",
        "Beban",
        "Frekuensi"
    ]
]

y = df_model["Target"]

# =====================================================
# ENCODING TARGET
# =====================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

# =====================================================
# SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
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
# MENCARI NILAI K TERBAIK
# =====================================================

print("\n" + "=" * 60)
print("PENCARIAN NILAI K TERBAIK")
print("=" * 60)

nilai_k = []
akurasi_k = []

best_k = 1
best_acc = 0

for k in range(1, 16):

    model = KNeighborsClassifier(
        n_neighbors=k
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    nilai_k.append(k)
    akurasi_k.append(acc)

    print(f"k = {k} --> Accuracy = {acc*100:.2f}%")

    if acc > best_acc:
        best_acc = acc
        best_k = k

print("\nK Terbaik :", best_k)
print(f"Akurasi Terbaik : {best_acc*100:.2f}%")

# =====================================================
# VISUALISASI NILAI K
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    nilai_k,
    akurasi_k,
    marker='o'
)

plt.xlabel("Nilai K")
plt.ylabel("Accuracy")
plt.title("Pencarian Nilai K Terbaik")
plt.grid(True)

plt.show()

# =====================================================
# MODEL FINAL
# =====================================================

model = KNeighborsClassifier(
    n_neighbors=best_k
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

print("\n")
print("=" * 60)
print("HASIL MODEL KNN TERBAIK")
print("=" * 60)

print(f"K Terbaik : {best_k}")
print(f"Akurasi   : {akurasi*100:.2f}%")

print("\nClassification Report:\n")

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

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix - KNN")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")

plt.tight_layout()

plt.show()

# =====================================================
# CROSS VALIDATION
# =====================================================

cv_scores = cross_val_score(
    KNeighborsClassifier(n_neighbors=best_k),
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print("\n")
print("=" * 60)
print("HASIL CROSS VALIDATION")
print("=" * 60)

print("Accuracy tiap fold:")
print(cv_scores)

print(
    f"\nRata-rata Accuracy: "
    f"{cv_scores.mean()*100:.2f}%"
)

# =====================================================
# CONTOH PREDIKSI DATA BARU
# =====================================================

print("\n")
print("=" * 60)
print("CONTOH PREDIKSI DATA BARU")
print("=" * 60)

data_baru = pd.DataFrame({
    "Tidur": [6],
    "Tugas": [5],
    "Belajar": [4],
    "Beban": [5],
    "Frekuensi": [4]
})

data_baru = scaler.transform(data_baru)

hasil = model.predict(data_baru)

print(
    "Prediksi Tingkat Stres :",
    encoder.inverse_transform(hasil)[0]
)