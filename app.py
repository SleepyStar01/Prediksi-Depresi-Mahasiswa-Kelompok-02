"""Aplikasi Web Skrining Risiko Depresi Mahasiswa — Kelompok 2 (Jangan Depresi)."""

import json
import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from predictor import (
    CATEGORY_OPTIONS,
    RAW_SURVEY_COLUMNS,
    TEST_SCENARIOS,
    build_specific_actions,
    classify_risk_band,
    compute_social_isolation,
    predict_batch,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_depresi_final.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "student_depression_clean.csv")
METRICS_PATH = os.path.join(BASE_DIR, "data", "model_metrics.json")

st.set_page_config(
    page_title="Skrining Risiko Depresi Mahasiswa | Kel. 2",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    """Muat pipeline preprocessing dan model Random Forest dari file .joblib."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_eda_data() -> pd.DataFrame:
    """Muat dataset bersih untuk halaman Insight."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    """Muat ringkasan metrik evaluasi model final."""
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_header() -> None:
    """Tampilkan judul utama dan disclaimer etika penggunaan skrining awal."""
    st.title("🎓 Sistem Skrining Awal Risiko Depresi Mahasiswa")
    st.caption(
        "Proyek Tugas Akhir Analisis Data — Kelompok 2 (Jangan Depresi) | "
        "Program Studi Manajemen Informatika, Politeknik Astra"
    )
    st.info(
        "Catatan Penggunaan: Aplikasi ini merupakan **purwarupa alat bantu skrining awal (*early warning*)** "
        "bagi Unit Bimbingan & Konseling (BK) dan Dosen Pembimbing Akademik, **bukan alat diagnosis medis klinis**."
    )


def render_single_prediction_tab(model) -> None:
    """Halaman form input fitur individu dengan opsi skenario uji cepat."""
    st.subheader("Formulir Skrining Individu")
    st.write(
        "Isi 11 data profil mahasiswa di bawah ini (atau pilih salah satu skenario uji cepat untuk simulasi langsung)."
    )

    scenario_names = ["Input Manual"] + [s["nama"] for s in TEST_SCENARIOS]
    selected_preset = st.selectbox("Pilih Skenario Pengisian Cepat:", scenario_names)

    defaults = {
        "Gender": "Male",
        "Age": 20,
        "Family_background": "Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 4,
        "CGPA": 3.25,
        "friend_circle": "Yes",
        "Health_condition": "Normal",
        "Cost_without_study": 9500,
    }
    if selected_preset != "Input Manual":
        for sc in TEST_SCENARIOS:
            if sc["nama"] == selected_preset:
                defaults.update(sc)
                break

    k_suffix = selected_preset

    with st.form("form_skrining"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Profil Pribadi & Akademik**")
            gender = st.selectbox(
                "Jenis Kelamin (`Gender`)",
                CATEGORY_OPTIONS["Gender"],
                index=CATEGORY_OPTIONS["Gender"].index(defaults["Gender"]),
                key=f"gender_{k_suffix}",
            )
            age = st.number_input(
                "Usia (`Age`)",
                min_value=17,
                max_value=35,
                value=int(defaults["Age"]),
                step=1,
                key=f"age_{k_suffix}",
            )
            semester = st.number_input(
                "Semester Berjalan (`Current_semester`)",
                min_value=0,
                max_value=14,
                value=int(defaults["Current_semester"]),
                step=1,
                key=f"sem_{k_suffix}",
            )
            cgpa = st.number_input(
                "IPK Kumulatif (`CGPA`, skala 0.00–4.00)",
                min_value=0.00,
                max_value=4.00,
                value=float(defaults["CGPA"]),
                step=0.05,
                format="%.2f",
                key=f"cgpa_{k_suffix}",
            )

        with col2:
            st.markdown("**2. Lingkungan Sosial & Tempat Tinggal**")
            living = st.selectbox(
                "Tempat Tinggal (`Living_style`)",
                CATEGORY_OPTIONS["Living_style"],
                index=CATEGORY_OPTIONS["Living_style"].index(defaults["Living_style"]),
                help="Bachelor = ngekos / tinggal sendiri; Family = tinggal bersama orang tua/keluarga.",
                key=f"living_{k_suffix}",
            )
            friend = st.selectbox(
                "Punya Lingkaran Teman Akrab (`friend_circle`)",
                CATEGORY_OPTIONS["friend_circle"],
                index=CATEGORY_OPTIONS["friend_circle"].index(defaults["friend_circle"]),
                key=f"friend_{k_suffix}",
            )
            rel_status = st.selectbox(
                "Status Hubungan (`Relationship_status`)",
                CATEGORY_OPTIONS["Relationship_status"],
                index=CATEGORY_OPTIONS["Relationship_status"].index(defaults["Relationship_status"]),
                key=f"rel_{k_suffix}",
            )
            marital = st.selectbox(
                "Status Pernikahan (`Marital_status`)",
                CATEGORY_OPTIONS["Marital_status"],
                index=CATEGORY_OPTIONS["Marital_status"].index(defaults["Marital_status"]),
                key=f"marital_{k_suffix}",
            )

        with col3:
            st.markdown("**3. Kondisi Kesehatan & Ekonomi**")
            health = st.selectbox(
                "Kondisi Kesehatan Fisik (`Health_condition`)",
                CATEGORY_OPTIONS["Health_condition"],
                index=CATEGORY_OPTIONS["Health_condition"].index(defaults["Health_condition"]),
                help="Good = bugar/prima; Normal = sehat biasa; Abnormal = sering sakit/keluhan berulang; Critical = keluhan berat/kronis.",
                key=f"health_{k_suffix}",
            )
            family_bg = st.selectbox(
                "Ekonomi Keluarga (`Family_background`)",
                CATEGORY_OPTIONS["Family_background"],
                index=CATEGORY_OPTIONS["Family_background"].index(defaults["Family_background"]),
                key=f"fam_{k_suffix}",
            )
            cost = st.number_input(
                "Biaya Hidup di Luar Kuliah / Bulan (BDT)",
                min_value=0,
                max_value=50000,
                value=int(defaults["Cost_without_study"]),
                step=500,
                help="Pada dataset asli, satuan berupa Taka Bangladesh (median = 9.500 BDT).",
                key=f"cost_{k_suffix}",
            )

        submitted = st.form_submit_button("🔍 Prediksi Risiko Depresi", width="stretch", type="primary")

    iso_preview = compute_social_isolation(living, friend)
    st.caption(
        f"Fitur turunan otomatis — `Social_Isolation_Risk`: **{'1 (Terisolasi: Kos tanpa teman)' if iso_preview == 1 else '0 (Tidak terisolasi)'}**"
    )

    if submitted:
        df_one = pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Age": age,
                    "Family_background": family_bg,
                    "Relationship_status": rel_status,
                    "Marital_status": marital,
                    "Living_style": living,
                    "Current_semester": semester,
                    "CGPA": cgpa,
                    "friend_circle": friend,
                    "Health_condition": health,
                    "Cost_without_study": cost,
                }
            ]
        )
        res = predict_batch(model, df_one).iloc[0]
        prob_pct = float(res["Probabilitas_Risiko_%"])
        prob_dec = prob_pct / 100.0
        band, _ = classify_risk_band(prob_dec)

        st.divider()
        st.subheader("Hasil Prediksi Skrining")
        m1, m2, m3 = st.columns(3)
        m1.metric("Status Prediksi", res["Prediksi_Depresi"])
        m2.metric("Probabilitas Risiko Depresi", f"{prob_pct:.2f}%")
        m3.metric("Kategori Risiko", band)

        st.progress(min(max(prob_dec, 0.0), 1.0))

        if res["Prediksi_Depresi"].startswith("Yes"):
            st.warning(
                f"Mahasiswa terindikasi **Berisiko Depresi ({prob_pct:.2f}%)** — {res['Saran_Tindak_Lanjut']}"
            )
        elif band == "Sedang":
            st.info(
                f"Prediksi kelas **No (Belum Terindikasi Depresi)**, risiko **Sedang ({prob_pct:.2f}%)** — {res['Saran_Tindak_Lanjut']}"
            )
        else:
            st.success(
                f"Mahasiswa diprediksi **Tidak Berisiko Depresi ({prob_pct:.2f}% risiko)** — {res['Saran_Tindak_Lanjut']}"
            )

        st.markdown(f"**Saran Tindak Lanjut Utama:** {res['Saran_Tindak_Lanjut']}")
        specific_items = build_specific_actions(res)
        if specific_items:
            st.markdown("**Detail Faktor Perhatian Berdasarkan Profil Input:**")
            for item in specific_items:
                st.markdown(f"- {item}")


def render_batch_csv_tab(model) -> None:
    """Halaman upload CSV untuk prediksi massal banyak mahasiswa sekaligus."""
    st.subheader("Prediksi Massal via Upload File CSV")
    st.write(
        "Unggah file CSV yang memuat data beberapa mahasiswa sekaligus untuk membantu Unit BK "
        "melakukan skrining per angkatan atau kelas."
    )

    template_df = pd.DataFrame(TEST_SCENARIOS)[RAW_SURVEY_COLUMNS]
    st.download_button(
        label="⬇️ Download Template CSV Contoh (5 Mahasiswa)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_skrining_mahasiswa.csv",
        mime="text/csv",
    )

    with st.expander("Lihat daftar 11 kolom wajib pada file CSV"):
        st.code(", ".join(RAW_SURVEY_COLUMNS))
        st.caption(
            "Catatan: Jika file CSV lama masih memiliki kolom `Home_division` atau `Depression`, "
            "file tetap bisa diproses dan kolom tersebut tidak dipakai dalam perhitungan prediksi."
        )

    uploaded = st.file_uploader("Pilih file CSV mahasiswa", type=["csv"])
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            df_res = predict_batch(model, df_up)
        except Exception as exc:
            st.error(f"Gagal memproses CSV: {exc}")
            return

        total = len(df_res)
        n_yes = int(df_res["Prediksi_Depresi"].str.startswith("Yes").sum())
        n_no = total - n_yes
        pct_yes = (n_yes / total * 100) if total > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Mahasiswa", total)
        c2.metric("Berisiko (Yes)", n_yes)
        c3.metric("Tidak Berisiko (No)", n_no)
        c4.metric("Persentase Berisiko", f"{pct_yes:.1f}%")

        st.dataframe(df_res, width="stretch")
        st.download_button(
            label="💾 Download Hasil Skrining Lengkap (.csv)",
            data=df_res.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_depresi.csv",
            mime="text/csv",
            type="primary",
        )


def render_insight_tab(df_eda: pd.DataFrame, metrics: dict) -> None:
    """Halaman Insight EDA (Minggu 12) dan Performa Model & Feature Importance (Minggu 14)."""
    st.subheader("Insight Data (EDA) & Performa Model Final")

    st.markdown(f"### 1. Ringkasan Performa Model Random Forest Final ({metrics['n_features']} Fitur Inti, Data Uji = {metrics['n_test']} Mahasiswa)")
    st.caption(
        "Model deployment menggunakan 12 fitur inti relevan (melepas `Home_division` agar bebas bias wilayah Bangladesh), "
        "yang justru meningkatkan seluruh metrik uji."
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{metrics['test_acc']*100:.2f}%", "Target ≥ 83%")
    k2.metric("Recall (Utama)", f"{metrics['test_recall']*100:.2f}%", "Target ≥ 85%")
    k3.metric("Precision", f"{metrics['test_precision']*100:.2f}%")
    k4.metric("F1-Score", f"{metrics['test_f1']*100:.2f}%", "Target ≥ 82%")
    k5.metric("ROC-AUC", f"{metrics['test_roc_auc']:.4f}", "Target ≥ 0.85")

    col_cm, col_fi = st.columns(2)

    with col_cm:
        st.markdown(f"**Ringkasan Confusion Matrix (`{metrics['n_test']}` Data Uji)**")
        cm_df = pd.DataFrame(
            [
                {"Kondisi": "True Negative (Sehat benar ditebak No)", "Jumlah": metrics["tn"]},
                {"Kondisi": "False Positive (Sehat salah ditebak Yes)", "Jumlah": metrics["fp"]},
                {"Kondisi": "False Negative (Depresi terlewat)", "Jumlah": metrics["fn"]},
                {"Kondisi": "True Positive (Depresi tepat terdeteksi)", "Jumlah": metrics["tp"]},
            ]
        )
        st.table(cm_df)
        gap_pts = round((metrics["train_acc"] - metrics["test_acc"]) * 100, 2)
        st.caption(
            f"Cek Overfitting: Train Accuracy = {metrics['train_acc']:.4f} vs Test Accuracy = {metrics['test_acc']:.4f} "
            f"(selisih {gap_pts} poin persen — aman jauh di bawah batas 10 poin)."
        )

    with col_fi:
        st.markdown("**10 Fitur Terpenting (`Gini Feature Importance`)**")
        imp_series = pd.Series(metrics["top_importance"]).sort_values()
        fig_fi, ax_fi = plt.subplots(figsize=(6, 3.8))
        imp_series.plot(kind="barh", color="#1F4E79", ax=ax_fi)
        ax_fi.set_xlabel("Skor Gini Importance")
        ax_fi.set_title("Top 10 Penentu Prediksi Model")
        plt.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    st.divider()
    st.markdown("### 2. Temuan Kunci Eksplorasi Data (`4.464` Mahasiswa)")
    e1, e2 = st.columns(2)

    with e1:
        st.markdown("**Tingkat Depresi per Kondisi Kesehatan (`Health_condition`)**")
        ct_hc = pd.crosstab(df_eda["Health_condition"], df_eda["Depression"], normalize="index") * 100
        ct_hc = ct_hc.reindex(["Good", "Normal", "Abnormal", "Critical"])
        fig_hc, ax_hc = plt.subplots(figsize=(5.5, 3.3))
        ct_hc["Yes"].plot(kind="bar", color="#DC2626", edgecolor="black", ax=ax_hc)
        ax_hc.set_ylabel("% Depresi (Yes)")
        ax_hc.set_xlabel("")
        ax_hc.set_ylim(0, 110)
        ax_hc.tick_params(axis="x", rotation=0)
        plt.tight_layout()
        st.pyplot(fig_hc)
        plt.close(fig_hc)
        st.caption("Good = 0,0% depresi, Normal = 4,6%, Abnormal = 54,9%, dan Critical = 100,0%.")

    with e2:
        st.markdown("**Tingkat Depresi per Status Hubungan & Pertemanan**")
        ct_rel = (pd.crosstab(df_eda["Relationship_status"], df_eda["Depression"], normalize="index") * 100)["Yes"]
        fig_rel, ax_rel = plt.subplots(figsize=(5.5, 3.3))
        ct_rel.plot(kind="bar", color="#2563EB", edgecolor="black", ax=ax_rel)
        ax_rel.set_ylabel("% Depresi (Yes)")
        ax_rel.set_xlabel("")
        ax_rel.set_ylim(0, 50)
        ax_rel.tick_params(axis="x", rotation=0)
        plt.tight_layout()
        st.pyplot(fig_rel)
        plt.close(fig_rel)
        st.caption(
            "Mahasiswa Single (35,9%) dan yang tidak punya teman akrab (34,3% vs 24,0%) menunjukkan kerentanan lebih tinggi."
        )

    st.markdown("**Tren Tingkat Depresi per Semester Berjalan (Pola U-Shape)**")
    sem_pct = (pd.crosstab(df_eda["Current_semester"], df_eda["Depression"], normalize="index") * 100)["Yes"]
    fig_sem, ax_sem = plt.subplots(figsize=(9, 2.8))
    ax_sem.plot(sem_pct.index, sem_pct.values, marker="o", color="#1F4E79", linewidth=2)
    ax_sem.set_xlabel("Semester Berjalan")
    ax_sem.set_ylabel("% Depresi (Yes)")
    ax_sem.set_xticks(sem_pct.index)
    ax_sem.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_sem)
    plt.close(fig_sem)
    st.caption(
        "Risiko tinggi terlihat di semester awal (Sem 1: 34,1%, Sem 2: 30,8% karena adaptasi) serta tingkat akhir (Sem 9: 31,1%, Sem 12: 35,0%)."
    )


def render_scenarios_and_recommendations_tab(model) -> None:
    """Tampilkan bukti uji 5 skenario input dan 5 rekomendasi bisnis kampus."""
    st.subheader("Uji Aplikasi (5 Skenario Input) & Rekomendasi Kampus")

    st.markdown("### 1. Simulasi Langsung 5 Skenario Profil Mahasiswa")
    df_scen_raw = pd.DataFrame(TEST_SCENARIOS)
    df_scen_res = predict_batch(model, df_scen_raw[RAW_SURVEY_COLUMNS])
    df_scen_res.insert(0, "Skenario", df_scen_raw["nama"])

    display_cols = [
        "Skenario",
        "Health_condition",
        "Living_style",
        "friend_circle",
        "CGPA",
        "Current_semester",
        "Prediksi_Depresi",
        "Probabilitas_Risiko_%",
        "Tingkat_Risiko",
        "Saran_Tindak_Lanjut",
    ]
    st.dataframe(df_scen_res[display_cols], width="stretch")

    st.divider()
    st.markdown("### 2. Lima Rekomendasi Aksi Nyata untuk Kampus (Politeknik Astra)")
    recs = [
        (
            "1. Skrining Kesehatan & Konseling Terpadu di Awal Semester",
            "Karena `Health_condition` menyumbang kontribusi terbesar pada model, Unit BK bersama Klinik Kampus "
            "disarankan memprioritaskan penjangkauan proaktif bagi mahasiswa yang melaporkan keluhan kesehatan berulang (`Abnormal`/`Critical`).",
        ),
        (
            "2. Program Pendampingan Adaptasi Mahasiswa Baru & Tingkat Akhir",
            "Tren depresi membentuk pola U-shape (tinggi di Semester 1–2 dan Semester 9/12). Dosen Pembimbing Akademik (PA) "
            "perlu mengadakan check-in rutin khusus pada masa transisi mahasiswa baru serta mahasiswa penyusun tugas akhir.",
        ),
        (
            "3. Program Peer-Mentoring bagi Mahasiswa Kos Tanpa Lingkaran Teman",
            "Mahasiswa dengan `Social_Isolation_Risk = 1` (tinggal sendiri/`Bachelor` tanpa teman dekat) memiliki proporsi depresi lebih tinggi (32,8%). "
            "Bagian Kemahasiswaan dan himpunan/UKM dapat mewajibkan program buddy/mentor sebaya di semester awal.",
        ),
        (
            "4. Akses Informasi Beasiswa & Konseling Finansial Terbuka",
            "Kelompok ekonomi `Lower Middle class` menunjukkan risiko depresi hampir dua kali lipat dibanding `Rich class` (30,6% vs 17,6%). "
            "Sosialisasi beasiswa, keringanan cicilan UKT, dan magang berbayar perlu dipetakan sejak awal.",
        ),
        (
            "5. Pemanfaatan Aplikasi Skrining Sebagai Sistem Peringatan Dini (Early Warning)",
            "Gunakan fitur Upload CSV aplikasi ini sekali tiap awal semester untuk memetakan tingkat risiko secara kolektif, "
            "dengan prinsip kerahasiaan data dan pendampingan psikolog profesional sebagai pengambil keputusan akhir.",
        ),
    ]
    for title, desc in recs:
        st.markdown(f"**{title}**")
        st.write(desc)


def main() -> None:
    """Jalankan halaman utama Streamlit."""
    render_header()
    model = load_pipeline()
    df_eda = load_eda_data()
    metrics = load_metrics()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Skrining Individu",
            "📂 Upload CSV Massal",
            "📊 Insight EDA & Model",
            "🧪 5 Skenario & Rekomendasi",
        ]
    )

    with tab1:
        render_single_prediction_tab(model)
    with tab2:
        render_batch_csv_tab(model)
    with tab3:
        render_insight_tab(df_eda, metrics)
    with tab4:
        render_scenarios_and_recommendations_tab(model)


if __name__ == "__main__":
    main()
