# Sistem Skrining Awal Risiko Depresi Mahasiswa (Kelompok 2 — Jangan Depresi)

Aplikasi web interaktif berbasis **Streamlit** untuk mendeteksi dini risiko depresi mahasiswa berdasarkan faktor akademik, sosial, finansial, dan kondisi kesehatan fisik. Proyek Tugas Akhir Mata Kuliah **Analisis Data**, Program Studi Manajemen Informatika — **Politeknik Astra (ASTRATECH)**.

## Tim Kelompok 2 (Kelas 2C)
- **Faris Ardiansyah** (0320250020) — Ketua
- **Risti Nur Isna Putri** (0320250065)
- **Muhammad Farrel Rabbani** (0320250041)
- **Azrilia Fadya Gunawan** (0320250011)

## Fitur Utama Aplikasi
1. **Skrining Individu (`Form Input`):** Prediksi kelas (`Yes` / `No`), persentase probabilitas risiko, kategori tingkat risiko (`Rendah` / `Sedang` / `Tinggi`), penghitungan otomatis `Social_Isolation_Risk`, serta rekomendasi tindak lanjut spesifik.
2. **Prediksi Massal (`Upload CSV`):** Unggah file CSV berisi data banyak mahasiswa sekaligus, unduh template contoh, lihat ringkasan statistik, dan unduh hasil prediksi `.csv`.
3. **Halaman Insight EDA & Model:** Menampilkan metrik performa model (`Accuracy`, `Recall`, `Precision`, `F1-Score`, `ROC-AUC`), ringkasan *Confusion Matrix*, 10 fitur terpenting (*Gini Feature Importance*), serta temuan kunci eksplorasi data (`4.464` mahasiswa).
4. **Simulasi 5 Skenario & Rekomendasi Kampus:** Uji langsung 5 profil mahasiswa berbeda dan 5 rekomendasi strategis untuk Unit BK & Kemahasiswaan.

## Pipeline Model (`model_depresi_final.joblib`)
- **Algoritma:** `RandomForestClassifier` (`n_estimators=100`, `max_depth=None`, `min_samples_split=10`, `class_weight='balanced'`, `random_state=42`)
- **Preprocessing (`ColumnTransformer`):** `SimpleImputer` + `StandardScaler` (fitur numerik), `SimpleImputer` (`Social_Isolation_Risk`), dan `OneHotEncoder(drop='first', handle_unknown='ignore')` (fitur kategorik).

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Cara Deploy ke Streamlit Community Cloud
1. Upload isi folder ini (`app.py`, `predictor.py`, `model_depresi_final.joblib`, `requirements.txt`, `README.md`, `.streamlit/`, dan `data/`) ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/), hubungkan repositori GitHub, pilih branch `main` dan main file `app.py`.
3. Klik **Deploy** hingga tautan publik aktif.

> **Disclaimer:** Aplikasi ini ditujukan sebagai alat bantu skrining awal (*early warning*) untuk pendampingan kampus, **bukan alat diagnosis medis atau psikologis klinis**.
