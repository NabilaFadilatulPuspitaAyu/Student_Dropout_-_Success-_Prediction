import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="Early Warning System — Risiko Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

# Daftar 36 fitur standar dataset Predict Students' Dropout and Academic Success
DEFAULT_36_FEATURES = [
    ("Marital status", 1, "Status Pernikahan (1=Single, 2=Married, 3=Widower, 4=Divorced, 5=Facto union, 6=Legally separated)", "int"),
    ("Application mode", 17, "Jalur Pendaftaran (kode numerik dataset, misal 1=1st phase, 17=2nd phase)", "int"),
    ("Application order", 1, "Urutan Pilihan Program Studi (0=pilihan pertama s.d. 9)", "int"),
    ("Course", 9238, "Kode Program Studi (misal 9238, 9147, 9500, 9773, dll.)", "int"),
    ("Daytime/evening attendance", 1, "Waktu Perkuliahan (1=Daytime / Reguler Pagi, 0=Evening / Malam)", "int"),
    ("Previous qualification", 1, "Pendidikan Sebelumnya (1=Secondary education, dll.)", "int"),
    ("Previous qualification (grade)", 122.0, "Nilai Kualifikasi Pendidikan Sebelumnya (0 - 200)", "float"),
    ("Nacionality", 1, "Kode Kewarganegaraan (1=Portuguese/Lokal)", "int"),
    ("Mother's qualification", 19, "Kode Pendidikan Terakhir Ibu", "int"),
    ("Father's qualification", 12, "Kode Pendidikan Terakhir Ayah", "int"),
    ("Mother's occupation", 5, "Kode Pekerjaan Ibu", "int"),
    ("Father's occupation", 9, "Kode Pekerjaan Ayah", "int"),
    ("Admission grade", 127.3, "Nilai Ujian Masuk Perguruan Tinggi (0 - 200)", "float"),
    ("Displaced", 1, "Mahasiswa Perantau / Luar Kota (1=Ya, 0=Tidak)", "int"),
    ("Educational special needs", 0, "Kebutuhan Khusus Pendidikan (1=Ya, 0=Tidak)", "int"),
    ("Debtor", 0, "Memiliki Tunggakan Biaya Kuliah (1=Ya, 0=Tidak)", "int"),
    ("Tuition fees up to date", 1, "Pembayaran SPP Tepat Waktu / Lunas (1=Ya, 0=Tidak)", "int"),
    ("Gender", 1, "Jenis Kelamin (1=Laki-laki, 0=Perempuan)", "int"),
    ("Scholarship holder", 0, "Penerima Beasiswa (1=Ya, 0=Tidak)", "int"),
    ("Age at enrollment", 20, "Usia Saat Mendaftar Kuliah (tahun)", "int"),
    ("International", 0, "Mahasiswa Internasional (1=Ya, 0=Tidak)", "int"),
    ("Curricular units 1st sem (credited)", 0, "Jumlah SKS/MK Diakui (Transfer) Semester 1", "int"),
    ("Curricular units 1st sem (enrolled)", 6, "Jumlah SKS/MK Diambil Semester 1", "int"),
    ("Curricular units 1st sem (evaluations)", 6, "Jumlah Evaluasi/Ujian Diikuti Semester 1", "int"),
    ("Curricular units 1st sem (approved)", 6, "Jumlah SKS/MK Lulus Semester 1", "int"),
    ("Curricular units 1st sem (grade)", 14.0, "Rata-rata Nilai Semester 1 (skala 0 - 20)", "float"),
    ("Curricular units 1st sem (without evaluations)", 0, "Jumlah MK Tanpa Evaluasi/Ujian Semester 1", "int"),
    ("Curricular units 2nd sem (credited)", 0, "Jumlah SKS/MK Diakui (Transfer) Semester 2", "int"),
    ("Curricular units 2nd sem (enrolled)", 6, "Jumlah SKS/MK Diambil Semester 2", "int"),
    ("Curricular units 2nd sem (evaluations)", 6, "Jumlah Evaluasi/Ujian Diikuti Semester 2", "int"),
    ("Curricular units 2nd sem (approved)", 6, "Jumlah SKS/MK Lulus Semester 2", "int"),
    ("Curricular units 2nd sem (grade)", 13.67, "Rata-rata Nilai Semester 2 (skala 0 - 20)", "float"),
    ("Curricular units 2nd sem (without evaluations)", 0, "Jumlah MK Tanpa Evaluasi/Ujian Semester 2", "int"),
    ("Unemployment rate", 10.8, "Tingkat Pengangguran Makroekonomi (%)", "float"),
    ("Inflation rate", 1.4, "Tingkat Inflasi (%)", "float"),
    ("GDP", 1.74, "Pertumbuhan GDP (%)", "float"),
]

FEATURE_GROUPS = {
    "1. Data Pendaftaran & Program Studi": [
        "Marital status", "Application mode", "Application order", "Course",
        "Daytime/evening attendance", "Previous qualification",
        "Previous qualification (grade)", "Admission grade"
    ],
    "2. Profil Demografi, Keluarga & Finansial": [
        "Nacionality", "Gender", "Age at enrollment", "Displaced", "International",
        "Educational special needs", "Debtor", "Tuition fees up to date",
        "Scholarship holder", "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation"
    ],
    "3. Performa Akademik Semester 1": [
        "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"
    ],
    "4. Performa Akademik Semester 2": [
        "Curricular units 2nd sem (credited)", "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)", "Curricular units 2nd sem (without evaluations)"
    ],
    "5. Indikator Makroekonomi": [
        "Unemployment rate", "Inflation rate", "GDP"
    ],
}

ENGINEERED_FEATURES = [
    "S1_approved_ratio",
    "S2_approved_ratio",
    "overall_grade_avg",
    "grade_trend",
    "financial_risk_score",
]


@st.cache_resource
def load_artifact(model_path: str = "dropout_rf_model.pkl"):
    return joblib.load(model_path)


def _num_series(df: pd.DataFrame, col: str, default_val: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default_val)
    return pd.Series(default_val, index=df.index, dtype=float)


def perform_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan 5 fitur turunan berbasis domain akademik & finansial (total 41 fitur)."""
    df_out = data.copy()

    s1_enrolled = _num_series(df_out, "Curricular units 1st sem (enrolled)", 0.0)
    s1_approved = _num_series(df_out, "Curricular units 1st sem (approved)", 0.0)
    df_out["S1_approved_ratio"] = np.where(s1_enrolled > 0, s1_approved / s1_enrolled, 0.0)

    s2_enrolled = _num_series(df_out, "Curricular units 2nd sem (enrolled)", 0.0)
    s2_approved = _num_series(df_out, "Curricular units 2nd sem (approved)", 0.0)
    df_out["S2_approved_ratio"] = np.where(s2_enrolled > 0, s2_approved / s2_enrolled, 0.0)

    s1_grade = _num_series(df_out, "Curricular units 1st sem (grade)", 0.0)
    s2_grade = _num_series(df_out, "Curricular units 2nd sem (grade)", 0.0)
    df_out["overall_grade_avg"] = (s1_grade + s2_grade) / 2.0
    df_out["grade_trend"] = s2_grade - s1_grade

    debtor = _num_series(df_out, "Debtor", 0.0).astype(int)
    tuition_ok = _num_series(df_out, "Tuition fees up to date", 1.0).astype(int)
    df_out["financial_risk_score"] = debtor + (1 - tuition_ok)

    return df_out


def normalize_column_names(df: pd.DataFrame, expected_raw_cols: list) -> pd.DataFrame:
    """Menyelaraskan variasi penulisan nama kolom dan membuang kolom target jika ada."""
    df_norm = df.copy()
    df_norm.columns = df_norm.columns.str.strip()

    target_cols = [c for c in df_norm.columns if c.lower() == "target"]
    if target_cols:
        df_norm = df_norm.drop(columns=target_cols)

    lower_to_expected = {c.lower(): c for c in expected_raw_cols}
    rename_map = {}
    for col in df_norm.columns:
        if col not in expected_raw_cols and col.lower() in lower_to_expected:
            rename_map[col] = lower_to_expected[col.lower()]

    if rename_map:
        df_norm = df_norm.rename(columns=rename_map)

    return df_norm


def preprocess_and_predict(df_input: pd.DataFrame, artifact: dict, decision_threshold: float | None = None):
    model = artifact["model"]
    imputer = artifact.get("imputer")
    scaler = artifact.get("scaler")
    pipeline = artifact.get("pipeline")
    feature_columns = artifact["feature_columns"]
    cat_cols = artifact.get("cat_cols", [])
    classes = artifact.get("classes", ["Dropout", "Enrolled", "Graduate"])
    use_fe = artifact.get(
        "use_feature_engineering",
        any(f in feature_columns for f in ENGINEERED_FEATURES)
    )
    active_threshold = (
        float(decision_threshold)
        if decision_threshold is not None
        else float(artifact.get("balanced_threshold", 0.5))
    )

    raw_expected = artifact.get("raw_feature_columns", [f[0] for f in DEFAULT_36_FEATURES])
    df_clean = normalize_column_names(df_input, raw_expected)

    existing_cat = [c for c in cat_cols if c in df_clean.columns]
    if existing_cat:
        df_clean = pd.get_dummies(df_clean, columns=existing_cat, drop_first=False)

    df_clean = df_clean.apply(pd.to_numeric, errors="coerce")

    if use_fe:
        df_clean = perform_feature_engineering(df_clean)

    df_aligned = df_clean.reindex(columns=feature_columns).astype(float)

    if pipeline is not None:
        probas = pipeline.predict_proba(df_aligned)
    else:
        try:
            if imputer is not None:
                X_imp = imputer.transform(df_aligned)
            else:
                X_imp = SimpleImputer(strategy="median").fit_transform(df_aligned.fillna(0.0))
        except Exception:
            X_imp = SimpleImputer(strategy="median").fit_transform(df_aligned.fillna(0.0))

        if scaler is not None:
            try:
                X_scaled = scaler.transform(X_imp)
            except Exception:
                X_scaled = X_imp
        else:
            X_scaled = X_imp

        probas = model.predict_proba(X_scaled)

    model_classes = list(getattr(model, "classes_", classes))

    if set(model_classes) == {0, 1} or set(model_classes) == {"0", "1"}:
        pos_idx = model_classes.index(1) if 1 in model_classes else model_classes.index("1")
        prob_dropout = probas[:, pos_idx]
        pred_labels = np.where(prob_dropout >= active_threshold, "Dropout", "Non-Dropout")
        proba_df = pd.DataFrame({
            "Prob_Dropout": prob_dropout,
            "Prob_Non_Dropout": 1.0 - prob_dropout,
        })
        return pred_labels, proba_df

    proba_df = pd.DataFrame(probas, columns=[f"Prob_{c}" for c in model_classes])
    if "Dropout" in model_classes:
        drop_idx = model_classes.index("Dropout")
        prob_dropout = probas[:, drop_idx]
        default_preds = [model_classes[i] for i in np.argmax(probas, axis=1)]
        pred_labels = np.where(prob_dropout >= active_threshold, "Dropout", default_preds)
    else:
        pred_labels = np.array([model_classes[i] for i in np.argmax(probas, axis=1)])

    return pred_labels, proba_df


# --- HEADER APLIKASI ---
st.title("🎓 Sistem Peringatan Dini Risiko Dropout Mahasiswa")
st.markdown(
    "Aplikasi berbasis **Random Forest + Feature Engineering (41 Fitur, Tanpa PCA)** dan **Balanced Threshold (OOF)** "
    "hasil tahapan **CRISP-DM** untuk mendeteksi potensi *dropout* mahasiswa secara individu maupun massal (CSV)."
)

try:
    artifact = load_artifact("dropout_rf_model.pkl")
except FileNotFoundError:
    st.error(
        "File **`dropout_rf_model.pkl`** tidak ditemukan di folder yang sama dengan `app.py`. "
        "Silakan unduh `dropout_rf_model.pkl` dari Google Colab dan letakkan satu folder dengan `app.py`."
    )
    st.stop()

balanced_threshold = float(artifact.get("balanced_threshold", 0.5))
feature_meta = {name.lower(): (default, desc, dtype) for name, default, desc, dtype in DEFAULT_36_FEATURES}
default_raw_names = [f[0] for f in DEFAULT_36_FEATURES]
raw_cols = [
    c for c in artifact.get("raw_feature_columns", default_raw_names)
    if c not in ENGINEERED_FEATURES
]
if not raw_cols:
    raw_cols = default_raw_names

total_model_features = len(artifact.get("feature_columns", raw_cols))
has_fe = artifact.get(
    "use_feature_engineering",
    any(f in artifact.get("feature_columns", []) for f in ENGINEERED_FEATURES)
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.write(f"**Algoritma:** {artifact.get('model_name', 'Random Forest Classifier')}")
    st.write("**Validasi:** 10-Fold Stratified CV")
    st.write(f"**Fitur Input Mentah:** {len(raw_cols)} atribut")
    st.write(f"**Total Fitur Model:** {total_model_features} atribut" + (" (+5 Feature Engineering)" if has_fe else ""))
    st.write(f"**Balanced Threshold (OOF):** `{balanced_threshold:.4f}`")
    st.divider()
    threshold_pct = st.slider(
        "Ambang Peringatan Risiko Dropout (%)",
        min_value=10,
        max_value=90,
        value=int(round(balanced_threshold * 100)),
        step=1,
        help=(
            f"Nilai awal disetel dari balanced_threshold Out-of-Fold ({balanced_threshold:.4f} / "
            f"{balanced_threshold * 100:.2f}%) yang menyeimbangkan Precision dan Recall."
        ),
    )
    active_threshold = threshold_pct / 100.0

# --- TABS UTAMA ---
tab1, tab2, tab3 = st.tabs([
    "🧑‍🎓 1. Prediksi Individu (Real-Time)",
    "📂 2. Batch Testing (Upload CSV)",
    "📊 3. Ringkasan Evaluasi Model",
])

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU (36 FITUR INPUT -> 41 FITUR MODEL)
# ==============================================================================
with tab1:
    st.subheader("Simulasi & Prediksi Risiko Mahasiswa (36 Fitur Input → 41 Fitur Model)")
    st.caption(
        f"Isi atau sesuaikan 36 atribut mahasiswa. Sistem menghitung 5 fitur rekayasa otomatis (total {total_model_features} fitur) "
        f"dan menerapkan ambang batas **Dropout ≥ {threshold_pct}%** (`{active_threshold:.4f}`)."
    )

    with st.form("form_prediksi_individu"):
        user_inputs = {}
        grouped_listed = set()

        for group_title, cols in FEATURE_GROUPS.items():
            expanded_default = "Semester" in group_title or "Finansial" in group_title
            with st.expander(group_title, expanded=expanded_default):
                grid_cols = st.columns(3)
                idx_col = 0
                for col_name in cols:
                    if col_name not in raw_cols or col_name in grouped_listed:
                        continue
                    grouped_listed.add(col_name)
                    default_val, help_text, dtype = feature_meta.get(col_name.lower(), (0, col_name, "float"))
                    with grid_cols[idx_col % 3]:
                        if dtype == "int":
                            user_inputs[col_name] = st.number_input(
                                label=col_name,
                                value=int(default_val),
                                step=1,
                                help=help_text,
                                key=f"inp_{col_name}",
                            )
                        else:
                            user_inputs[col_name] = st.number_input(
                                label=col_name,
                                value=float(default_val),
                                step=0.1,
                                format="%.2f",
                                help=help_text,
                                key=f"inp_{col_name}",
                            )
                    idx_col += 1

        remaining_cols = [c for c in raw_cols if c not in grouped_listed]
        if remaining_cols:
            with st.expander("Fitur Tambahan Lainnya", expanded=False):
                grid_cols = st.columns(3)
                for idx_col, col_name in enumerate(remaining_cols):
                    default_val, help_text, dtype = feature_meta.get(col_name.lower(), (0.0, col_name, "float"))
                    with grid_cols[idx_col % 3]:
                        user_inputs[col_name] = st.number_input(
                            label=col_name,
                            value=float(default_val),
                            step=0.1,
                            help=help_text,
                            key=f"inp_{col_name}",
                        )

        submitted = st.form_submit_button("🔍 Prediksi Risiko Mahasiswa", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_inputs])[raw_cols]
        engineered_preview = perform_feature_engineering(normalize_column_names(input_df, default_raw_names))
        preds, proba_df = preprocess_and_predict(input_df, artifact, decision_threshold=active_threshold)

        pred_label = preds[0]
        prob_dropout = float(proba_df.get("Prob_Dropout", pd.Series([0.0]))[0]) * 100

        st.divider()
        st.markdown("### Hasil Analisis Prediksi")

        if "Prob_Enrolled" in proba_df.columns and "Prob_Graduate" in proba_df.columns:
            prob_enrolled = float(proba_df["Prob_Enrolled"][0]) * 100
            prob_graduate = float(proba_df["Prob_Graduate"][0]) * 100
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediksi Status Utama", pred_label)
            m2.metric("Risiko Dropout", f"{prob_dropout:.1f}%")
            m3.metric("Peluang Enrolled", f"{prob_enrolled:.1f}%")
            m4.metric("Peluang Graduate", f"{prob_graduate:.1f}%")
        else:
            prob_non_dropout = float(proba_df.get("Prob_Non_Dropout", pd.Series([1.0 - prob_dropout / 100]))[0]) * 100
            m1, m2, m3 = st.columns(3)
            m1.metric("Prediksi Status Utama", pred_label)
            m2.metric("Risiko Dropout", f"{prob_dropout:.1f}%")
            m3.metric("Peluang Non-Dropout", f"{prob_non_dropout:.1f}%")

        with st.expander("📐 Detail 5 Fitur Hasil Feature Engineering Mahasiswa Ini", expanded=True):
            fe_cols = st.columns(5)
            fe_cols[0].metric("Rasio Lulus S1", f"{engineered_preview['S1_approved_ratio'].iloc[0]:.2f}")
            fe_cols[1].metric("Rasio Lulus S2", f"{engineered_preview['S2_approved_ratio'].iloc[0]:.2f}")
            fe_cols[2].metric("Rata-rata Nilai", f"{engineered_preview['overall_grade_avg'].iloc[0]:.2f}")
            fe_cols[3].metric("Tren Nilai (S2-S1)", f"{engineered_preview['grade_trend'].iloc[0]:+.2f}")
            fe_cols[4].metric("Skor Risiko Finansial", f"{int(engineered_preview['financial_risk_score'].iloc[0])} / 2")

        if pred_label == "Dropout" or prob_dropout >= threshold_pct:
            st.error(
                f"⚠️ **PERINGATAN DINI (RISIKO TINGGI):** Probabilitas *Dropout* sebesar **{prob_dropout:.1f}%** "
                f"(ambang aktif **{threshold_pct}%** / `{active_threshold:.4f}`). Disarankan segera menjadwalkan "
                "konseling akademik dengan dosen wali, evaluasi kelulusan SKS semester berjalan, serta pengecekan "
                "status pembayaran/tunggakan biaya kuliah."
            )
        elif pred_label == "Enrolled":
            st.warning(
                f"🟡 **STATUS PANTAUAN (ENROLLED):** Mahasiswa diprediksi masih aktif melanjutkan studi dengan "
                f"risiko *Dropout* **{prob_dropout:.1f}%**. Pertahankan monitoring kehadiran dan progres SKS."
            )
        else:
            st.success(
                f"✅ **RISIKO RENDAH ({pred_label.upper()}):** Mahasiswa berada di bawah ambang peringatan "
                f"**{threshold_pct}%** dengan risiko *Dropout* **{prob_dropout:.1f}%**."
            )

# ==============================================================================
# TAB 2: BATCH TESTING VIA UPLOAD CSV
# ==============================================================================
with tab2:
    st.subheader("Prediksi Massal Mahasiswa (Upload File CSV)")
    st.write(
        f"Unggah file CSV berisi 36 kolom fitur mahasiswa (dengan atau tanpa kolom `Target`/`target`). "
        f"Klasifikasi menerapkan ambang batas aktif **{threshold_pct}%** (`{active_threshold:.4f}`)."
    )

    template_df = pd.DataFrame([{name: default for name, default, _, _ in DEFAULT_36_FEATURES}])
    st.download_button(
        label="⬇️ Unduh Template CSV (36 Fitur)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_36_fitur_mahasiswa.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih file CSV data mahasiswa", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
            batch_df.columns = batch_df.columns.str.strip()

            preds, proba_df = preprocess_and_predict(batch_df, artifact, decision_threshold=active_threshold)

            result_df = batch_df.copy()
            result_df.insert(0, "Prediksi_Status", preds)
            if "Prob_Dropout" in proba_df.columns:
                result_df.insert(1, "Risiko_Dropout (%)", (proba_df["Prob_Dropout"] * 100).round(2))
                result_df.insert(
                    2,
                    "Status_Peringatan",
                    np.where(
                        (result_df["Prediksi_Status"] == "Dropout") | (result_df["Risiko_Dropout (%)"] >= threshold_pct),
                        "Prioritas Intervensi",
                        "Aman / Pantau",
                    ),
                )

            total_mhs = len(result_df)
            jml_dropout = int((result_df["Prediksi_Status"] == "Dropout").sum())
            jml_prioritas = (
                int((result_df["Status_Peringatan"] == "Prioritas Intervensi").sum())
                if "Status_Peringatan" in result_df
                else jml_dropout
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Mahasiswa Diproses", total_mhs)
            c2.metric("Prediksi Kelas Dropout", jml_dropout)
            c3.metric(f"Prioritas Intervensi (≥ {threshold_pct}%)", jml_prioritas)

            only_risk = st.checkbox("Tampilkan hanya mahasiswa berstatus 'Prioritas Intervensi'", value=False)
            display_df = result_df[result_df["Status_Peringatan"] == "Prioritas Intervensi"] if only_risk else result_df

            st.dataframe(display_df, use_container_width=True)

            st.download_button(
                label="📥 Unduh Hasil Prediksi Lengkap (CSV)",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_dropout.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses file CSV: {e}")

# ==============================================================================
# TAB 3: RINGKASAN EVALUASI MODEL
# ==============================================================================
with tab3:
    st.subheader("Performa Model, Balanced Threshold (OOF) & Eksperimen CRISP-DM")
    st.write(
        "Evaluasi menggunakan **10-Fold Stratified Cross-Validation** berbasis probabilitas *Out-of-Fold* (OOF) "
        "untuk menghindari kebocoran data (*data leakage*)."
    )

    metrics_dict = artifact.get("metrics_balanced") or artifact.get("metrics_best") or artifact.get("metrics_no_pca")
    if metrics_dict:
        cols_m = st.columns(len(metrics_dict))
        for col, (m_name, m_val) in zip(cols_m, metrics_dict.items()):
            col.metric(m_name, f"{m_val:.4f}" if isinstance(m_val, (int, float)) else str(m_val))
    else:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Balanced Threshold", f"{balanced_threshold:.4f}")
        b2.metric("Accuracy", "86.80%")
        b3.metric("Precision", "79.45%")
        b4.metric("Recall", "79.45%")
        b5.metric("F1-Score", "79.45%")

    comparison_data = artifact.get("comparison_table")
    if comparison_data is not None:
        st.markdown("#### Perbandingan Skema Eksperimen (10-Fold Stratified CV)")
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df.style.format("{:.4f}"), use_container_width=True)
    else:
        st.markdown("#### Ringkasan Eksperimen Komparatif (Notebook CRISP-DM)")
        fallback_comp = pd.DataFrame(
            {
                "Threshold": [0.5000, 0.5000, 0.5000, 0.5000, balanced_threshold],
                "Accuracy": [0.8632, 0.8004, 0.8637, 0.8703, 0.8680],
                "Precision": [0.8344, 0.7238, 0.8314, 0.8187, 0.7945],
                "Recall": [0.7164, 0.6122, 0.7220, 0.7657, 0.7945],
                "F1-Score": [0.7709, 0.6634, 0.7729, 0.7913, 0.7945],
            },
            index=[
                "Baseline RF (No PCA)",
                "Baseline RF + PCA (2D)",
                "RF + Feature Engineering",
                "RF Tuned + FE (Default 0.50)",
                f"RF Tuned + FE (Balanced {balanced_threshold:.4f})",
            ],
        )
        st.dataframe(fallback_comp.style.format("{:.4f}"), use_container_width=True)

    st.divider()
    col_cm, col_note = st.columns([1.1, 1])

    with col_cm:
        st.markdown("**Confusion Matrix (Out-of-Fold 10-Fold CV)**")
        cm_data = (
            artifact.get("confusion_matrix_balanced")
            if artifact.get("confusion_matrix_balanced") is not None
            else artifact.get("confusion_matrix_best")
            if artifact.get("confusion_matrix_best") is not None
            else artifact.get("confusion_matrix_no_pca")
        )
        if cm_data is not None:
            cm_arr = np.array(cm_data)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm_arr,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Bukan Dropout (0)", "Dropout (1)"],
                yticklabels=["Bukan Dropout (0)", "Dropout (1)"],
                ax=ax,
            )
            ax.set_xlabel("Prediksi Model")
            ax.set_ylabel("Status Aktual")
            ax.set_title(f"Confusion Matrix (Threshold = {balanced_threshold:.4f})")
            st.pyplot(fig)
        else:
            st.info(
                "Matriks konfusi akan tampil otomatis jika kunci `confusion_matrix_balanced` / "
                "`confusion_matrix_best` / `confusion_matrix_no_pca` disertakan di `dropout_rf_model.pkl`."
            )

    with col_note:
        st.markdown("**Catatan Keputusan Model (CRISP-DM)**")
        st.info(
            f"1. **Optimal Balanced Threshold (`{balanced_threshold:.4f}`):** Ditentukan dari analisis kurva "
            "Precision–Recall Out-of-Fold dengan meminimalkan selisih absolut Precision dan Recall, menghasilkan "
            "**Precision 79.45%**, **Recall 79.45%**, **F1-Score 79.45%**, dan **Accuracy 86.80%**.\n\n"
            "2. **Feature Engineering (41 Fitur):** Menggabungkan 36 fitur asli dengan 5 fitur turunan "
            "(`S1_approved_ratio`, `S2_approved_ratio`, `overall_grade_avg`, `grade_trend`, `financial_risk_score`) "
            "tanpa reduksi PCA agar informasi akademik dan finansial tetap utuh.\n\n"
            "3. **Kontrol Interaktif:** Nilai *slider* di *sidebar* otomatis dimulai dari `balanced_threshold` "
            "dan tetap dapat digeser saat simulasi skenario intervensi kampus."
        )
