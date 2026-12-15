"""Helper prediksi dan validasi input untuk aplikasi skrining depresi mahasiswa."""

from typing import Dict, List, Tuple
import pandas as pd

RAW_SURVEY_COLUMNS: List[str] = [
    "Gender",
    "Age",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "Current_semester",
    "CGPA",
    "friend_circle",
    "Health_condition",
    "Cost_without_study",
    "Home_division",
]

MODEL_FEATURE_COLUMNS: List[str] = RAW_SURVEY_COLUMNS + ["Social_Isolation_Risk"]

CATEGORY_OPTIONS: Dict[str, List[str]] = {
    "Gender": ["Female", "Male"],
    "Family_background": ["Lower Middle class", "Middle class", "Rich class"],
    "Relationship_status": ["Single", "In a Relationship", "Complicated"],
    "Marital_status": ["Unmarried", "Married", "Separated"],
    "Living_style": ["Bachelor", "Family"],
    "friend_circle": ["Yes", "No"],
    "Health_condition": ["Good", "Normal", "Abnormal", "Critical"],
    "Home_division": [
        "Dhaka",
        "Chittagong",
        "Khulna",
        "Rajshahi",
        "Sylhet",
        "Rangpur",
        "Barisal",
        "Mymensingh",
    ],
}

TEST_SCENARIOS: List[Dict] = [
    {
        "nama": "Skenario 1 — Risiko Tinggi (Kos, Tanpa Teman, Kesehatan Abnormal)",
        "Gender": "Male",
        "Age": 19,
        "Family_background": "Lower Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 1,
        "CGPA": 2.65,
        "friend_circle": "No",
        "Health_condition": "Abnormal",
        "Cost_without_study": 12000,
        "Home_division": "Dhaka",
    },
    {
        "nama": "Skenario 2 — Kondisi Sehat & Dukungan Sosial Baik",
        "Gender": "Female",
        "Age": 22,
        "Family_background": "Rich class",
        "Relationship_status": "In a Relationship",
        "Marital_status": "Unmarried",
        "Living_style": "Family",
        "Current_semester": 6,
        "CGPA": 3.80,
        "friend_circle": "Yes",
        "Health_condition": "Good",
        "Cost_without_study": 8000,
        "Home_division": "Dhaka",
    },
    {
        "nama": "Skenario 3 — Kesehatan Kritis & Mahasiswa Tingkat Akhir",
        "Gender": "Male",
        "Age": 24,
        "Family_background": "Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 9,
        "CGPA": 2.50,
        "friend_circle": "No",
        "Health_condition": "Critical",
        "Cost_without_study": 15000,
        "Home_division": "Rangpur",
    },
    {
        "nama": "Skenario 4 — Kondisi Normal, Sudah Menikah, Ada Lingkaran Teman",
        "Gender": "Female",
        "Age": 23,
        "Family_background": "Middle class",
        "Relationship_status": "In a Relationship",
        "Marital_status": "Married",
        "Living_style": "Family",
        "Current_semester": 5,
        "CGPA": 3.70,
        "friend_circle": "Yes",
        "Health_condition": "Normal",
        "Cost_without_study": 9000,
        "Home_division": "Chittagong",
    },
    {
        "nama": "Skenario 5 — Mahasiswa Baru Kos Tanpa Teman, Kesehatan Normal",
        "Gender": "Male",
        "Age": 18,
        "Family_background": "Lower Middle class",
        "Relationship_status": "Single",
        "Marital_status": "Unmarried",
        "Living_style": "Bachelor",
        "Current_semester": 1,
        "CGPA": 2.90,
        "friend_circle": "No",
        "Health_condition": "Normal",
        "Cost_without_study": 11000,
        "Home_division": "Sylhet",
    },
]


def compute_social_isolation(living_style: str, friend_circle: str) -> int:
    """Hitung fitur turunan Social_Isolation_Risk (1 jika tinggal sendiri tanpa teman)."""
    return int(str(living_style).strip() == "Bachelor" and str(friend_circle).strip() == "No")


def prepare_input_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validasi kolom input dan lengkapi Social_Isolation_Risk bila belum tersedia."""
    missing = [col for col in RAW_SURVEY_COLUMNS if col not in df_raw.columns]
    if missing:
        return pd.DataFrame(), missing

    df_clean = df_raw.copy()
    for col in CATEGORY_OPTIONS:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    for num_col in ["Age", "Current_semester", "CGPA", "Cost_without_study"]:
        df_clean[num_col] = pd.to_numeric(df_clean[num_col], errors="coerce")

    if "Social_Isolation_Risk" not in df_clean.columns:
        df_clean["Social_Isolation_Risk"] = [
            compute_social_isolation(ls, fc)
            for ls, fc in zip(df_clean["Living_style"], df_clean["friend_circle"])
        ]
    else:
        df_clean["Social_Isolation_Risk"] = pd.to_numeric(
            df_clean["Social_Isolation_Risk"], errors="coerce"
        ).fillna(0).astype(int)

    return df_clean[MODEL_FEATURE_COLUMNS], []


def classify_risk_band(prob_yes: float) -> Tuple[str, str]:
    """Klasifikasikan tingkat risiko dan saran tindak lanjut singkat."""
    if prob_yes >= 0.65:
        return (
            "Tinggi",
            "Prioritaskan penjadwalan konseling tatap muka bersama Unit BK/Psikolog kampus serta koordinasi dengan Dosen PA.",
        )
    if prob_yes >= 0.35:
        return (
            "Sedang",
            "Lakukan check-in akademik oleh Dosen PA, pantau perkembangan semester berjalan, dan tawarkan kegiatan peer-support.",
        )
    return (
        "Rendah",
        "Pertahankan pola kesehatan, jejaring pertemanan, dan keseimbangan beban studi; ikuti skrining berkala semester berikutnya.",
    )


def build_specific_actions(row: pd.Series, prob_yes: float) -> List[str]:
    """Susun daftar rekomendasi personal berdasar profil input mahasiswa."""
    actions: List[str] = []
    if row["Health_condition"] in ("Critical", "Abnormal"):
        actions.append(
            f"Kondisi kesehatan tercatat `{row['Health_condition']}` — sarankan pemeriksaan medis/klinik kampus sebagai prioritas bersama konseling."
        )
    if int(row["Social_Isolation_Risk"]) == 1:
        actions.append(
            "Terdeteksi risiko isolasi sosial (`Bachelor` tanpa lingkaran teman akrab) — rekomendasikan program pendampingan UKM / peer-mentoring."
        )
    if float(row["CGPA"]) < 3.00 or int(row["Current_semester"]) in (1, 2, 9, 10, 11, 12):
        actions.append(
            "Berikan pendampingan adaptasi beban studi bersama Dosen Pembimbing Akademik (PA)."
        )
    if row["Family_background"] == "Lower Middle class":
        actions.append(
            "Informasikan opsi keringanan UKT, beasiswa, atau bantuan finansial kemahasiswaan jika diperlukan."
        )
    if not actions:
        _, default_msg = classify_risk_band(prob_yes)
        actions.append(default_msg)
    return actions


def predict_batch(model, df_input: pd.DataFrame) -> pd.DataFrame:
    """Jalankan prediksi kelas dan probabilitas untuk satu atau banyak baris mahasiswa."""
    df_model_ready, missing = prepare_input_dataframe(df_input)
    if missing:
        raise ValueError(f"Kolom wajib belum lengkap: {', '.join(missing)}")

    preds = model.predict(df_model_ready)
    probs = model.predict_proba(df_model_ready)[:, 1]

    result = df_input.copy()
    result["Social_Isolation_Risk"] = df_model_ready["Social_Isolation_Risk"].values
    result["Prediksi_Depresi"] = ["Yes (Berisiko)" if p == 1 else "No (Tidak Berisiko)" for p in preds]
    result["Probabilitas_Risiko_%"] = (probs * 100).round(2)

    bands = [classify_risk_band(float(p)) for p in probs]
    result["Tingkat_Risiko"] = [b[0] for b in bands]
    result["Saran_Tindak_Lanjut"] = [b[1] for b in bands]
    return result
