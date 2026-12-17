# Sistem Skrining Awal Risiko Depresi Mahasiswa (Kelompok 2 — Jangan Depresi)

Aplikasi web interaktif berbasis **Streamlit** untuk mendeteksi dini risiko depresi mahasiswa berdasarkan faktor akademik, sosial, finansial, dan kondisi kesehatan fisik. Proyek Tugas Akhir Mata Kuliah **Analisis Data**, Program Studi Manajemen Informatika — **Politeknik Astra (ASTRATECH)**.

## Tautan Publik Aplikasi
- **Live App:** https://prediksi-depresi-mahasiswa.streamlit.app/

## Tim Kelompok 2 (Kelas 2C)
- **Faris Ardiansyah** (0320250020) — Ketua
- **Risti Nur Isna Putri** (0320250065)
- **Muhammad Farrel Rabbani** (0320250041)
- **Azrilia Fadya Gunawan** (0320250011)

## Fitur Utama Aplikasi
1. **Skrining Individu (`Form Input`):** Mengisi 11 atribut profil mahasiswa dengan penghitungan otomatis `Social_Isolation_Risk`, hasil prediksi kelas (`Yes` / `No`), persentase probabilitas, tingkat risiko (`Rendah` / `Sedang` / `Tinggi`), **Saran Tindak Lanjut Utama**, serta rincian faktor perhatian spesifik.
2. **Prediksi Massal (`Upload CSV`):** Unggah file CSV berisi data banyak mahasiswa sekaligus (kompatibel baik format 11 kolom maupun dataset lama yang masih memiliki `Home_division`), unduh template contoh, lihat ringkasan statistik, dan unduh hasil lengkap berisi `Saran_Tindak_Lanjut` & `Detail_Faktor_Profil`.
3. **Halaman Insight EDA & Model:** Menampilkan metrik performa model 12-fitur inti (`Accuracy`, `Recall`, `Precision`, `F1-Score`, `ROC-AUC`), ringkasan *Confusion Matrix*, 10 fitur terpenting (*Gini Feature Importance*), serta temuan kunci eksplorasi data (`4.464` mahasiswa).
4. **Simulasi 5 Skenario & Rekomendasi Kampus:** Uji langsung 5 profil mahasiswa berbeda dan 5 rekomendasi strategis untuk Unit BK & Kemahasiswaan.

## Pipeline Model (`model_depresi_final.joblib`)
- **Algoritma:** `RandomForestClassifier` (`n_estimators=100`, `max_depth=None`, `min_samples_split=10`, `class_weight='balanced'`, `random_state=42`)
- **12 Fitur Inti:** `Age`, `Current_semester`, `CGPA`, `Cost_without_study`, `Social_Isolation_Risk`, `Gender`, `Family_background`, `Relationship_status`, `Marital_status`, `Living_style`, `friend_circle`, dan `Health_condition` *(kolom geografis `Home_division` dilepas berdasarkan evaluasi review agar relevan bagi konteks Indonesia serta meningkatkan akurasi & recall uji).*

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
