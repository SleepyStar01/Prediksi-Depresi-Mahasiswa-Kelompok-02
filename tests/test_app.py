"""Pengujian otomatis untuk pipeline .joblib 12-fitur, 5 skenario uji, upload CSV, dan UI Streamlit."""

import io
import os
import sys
import joblib
import pandas as pd

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from predictor import RAW_SURVEY_COLUMNS, TEST_SCENARIOS, predict_batch


def test_model_load_and_five_scenarios():
    model = joblib.load(os.path.join(APP_DIR, "model_depresi_final.joblib"))
    assert "Home_division" not in list(model.feature_names_in_), "Home_division harusnya sudah dilepas"

    df_scen = pd.DataFrame(TEST_SCENARIOS)[RAW_SURVEY_COLUMNS]
    res = predict_batch(model, df_scen)

    assert len(res) == 5, f"Harusnya 5 hasil, dapat {len(res)}"
    for i, row in res.iterrows():
        print(
            f"Skenario {i+1} | HC={row['Health_condition']:8s} | Iso={row['Social_Isolation_Risk']} "
            f"-> {row['Prediksi_Depresi']:20s} | Prob={row['Probabilitas_Risiko_%']:6.2f}% | Risiko={row['Tingkat_Risiko']}"
        )

    assert res.iloc[0]["Prediksi_Depresi"].startswith("Yes")
    assert res.iloc[1]["Prediksi_Depresi"].startswith("No")
    assert res.iloc[2]["Prediksi_Depresi"].startswith("Yes")
    assert res.iloc[3]["Prediksi_Depresi"].startswith("No")


def test_missing_columns_raises_clear_error():
    model = joblib.load(os.path.join(APP_DIR, "model_depresi_final.joblib"))
    bad_df = pd.DataFrame([{"Gender": "Male", "Age": 20}])
    try:
        predict_batch(model, bad_df)
        raise AssertionError("Harusnya muncul ValueError untuk kolom tidak lengkap")
    except ValueError as err:
        assert "Kolom wajib belum lengkap" in str(err)
        print("Validasi kolom error OK:", err)


def test_csv_batch_and_legacy_home_division_compat():
    model = joblib.load(os.path.join(APP_DIR, "model_depresi_final.joblib"))
    df_scen = pd.DataFrame(TEST_SCENARIOS)[RAW_SURVEY_COLUMNS]
    csv_buf = df_scen.to_csv(index=False).encode("utf-8")
    df_loaded = pd.read_csv(io.BytesIO(csv_buf))
    res = predict_batch(model, df_loaded)
    assert len(res) == 5
    assert "Saran_Tindak_Lanjut" in res.columns
    assert "Detail_Faktor_Profil" in res.columns

    # Uji file dataset clean lama yang masih memuat Home_division dan Depression
    df_legacy = pd.read_csv(os.path.join(APP_DIR, "data", "student_depression_clean.csv")).head(10)
    res_legacy = predict_batch(model, df_legacy)
    assert len(res_legacy) == 10
    print("CSV batch + legacy 14-column CSV backward-compatibility OK!")


def test_streamlit_apptest():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(APP_DIR, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest error on load: {at.exception}"

    # Pilih Skenario 1 dan submit
    at.selectbox[0].set_value(TEST_SCENARIOS[0]["nama"]).run()
    at.button[0].click().run()
    assert not at.exception, f"AppTest error after Skenario 1 submit: {at.exception}"
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Saran Tindak Lanjut Utama:" in md_text
    assert "Prioritaskan penjadwalan konseling" in md_text
    assert "Detail Faktor Perhatian Berdasarkan Profil Input:" in md_text

    # Pilih Skenario 2 dan submit
    at.selectbox[0].set_value(TEST_SCENARIOS[1]["nama"]).run()
    at.button[0].click().run()
    assert not at.exception, f"AppTest error after Skenario 2 submit: {at.exception}"
    md_text_2 = "\n".join(m.value for m in at.markdown)
    assert "Pertahankan pola kesehatan" in md_text_2
    print("Streamlit AppTest unified recommendations & preset switch OK! Metrics:", len(at.metric))


if __name__ == "__main__":
    test_model_load_and_five_scenarios()
    test_missing_columns_raises_clear_error()
    test_csv_batch_and_legacy_home_division_compat()
    test_streamlit_apptest()
    print("ALL TESTS PASSED!")
