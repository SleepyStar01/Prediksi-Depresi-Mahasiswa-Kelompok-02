"""Pengujian otomatis untuk pipeline .joblib, 5 skenario uji, upload CSV, dan UI Streamlit."""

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
    df_scen = pd.DataFrame(TEST_SCENARIOS)[RAW_SURVEY_COLUMNS]
    res = predict_batch(model, df_scen)

    assert len(res) == 5, f"Harusnya 5 hasil, dapat {len(res)}"
    for i, row in res.iterrows():
        print(
            f"Skenario {i+1} | HC={row['Health_condition']:8s} | Iso={row['Social_Isolation_Risk']} "
            f"-> {row['Prediksi_Depresi']:20s} | Prob={row['Probabilitas_Risiko_%']:6.2f}% | Risiko={row['Tingkat_Risiko']}"
        )

    # Cek ekspektasi logis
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


def test_csv_batch_upload_flow():
    model = joblib.load(os.path.join(APP_DIR, "model_depresi_final.joblib"))
    df_scen = pd.DataFrame(TEST_SCENARIOS)[RAW_SURVEY_COLUMNS]
    csv_buf = df_scen.to_csv(index=False).encode("utf-8")
    import io
    df_loaded = pd.read_csv(io.BytesIO(csv_buf))
    res = predict_batch(model, df_loaded)
    assert len(res) == 5
    assert "Probabilitas_Risiko_%" in res.columns
    assert "Saran_Tindak_Lanjut" in res.columns
    print("CSV batch prediction flow OK!")


def test_streamlit_apptest():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(APP_DIR, "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest error on load: {at.exception}"

    # Pilih Skenario 1 (Risiko Tinggi) dan submit form
    at.selectbox[0].set_value(TEST_SCENARIOS[0]["nama"]).run()
    at.button[0].click().run()
    assert not at.exception, f"AppTest error after Skenario 1 submit: {at.exception}"
    metric_vals = [m.value for m in at.metric]
    assert "Yes (Berisiko)" in metric_vals and "82.29%" in metric_vals, f"Unexpected metrics: {metric_vals}"

    # Pilih Skenario 2 (Risiko Rendah) dan submit form
    at.selectbox[0].set_value(TEST_SCENARIOS[1]["nama"]).run()
    at.button[0].click().run()
    assert not at.exception, f"AppTest error after Skenario 2 submit: {at.exception}"
    metric_vals_2 = [m.value for m in at.metric]
    assert "No (Tidak Berisiko)" in metric_vals_2 and "0.00%" in metric_vals_2, f"Unexpected metrics: {metric_vals_2}"
    print("Streamlit AppTest load, preset switch & submit OK! Metrics count:", len(at.metric))


if __name__ == "__main__":
    test_model_load_and_five_scenarios()
    test_missing_columns_raises_clear_error()
    test_csv_batch_upload_flow()
    test_streamlit_apptest()
    print("ALL TESTS PASSED!")
