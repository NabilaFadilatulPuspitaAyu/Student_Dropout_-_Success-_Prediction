import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from model_pipeline_2 import (
    load_and_clean_data,
    prepare_features_and_target,
    run_all_experiments,
)

# Konfigurasi Halaman
st.set_page_config(
    page_title="Early Warning System - Dropout Mahasiswa",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Sistem Peringatan Dini (EWS) Risiko Dropout Mahasiswa")
st.markdown(
    """
    Implementasi Metodologi **CRISP-DM**: Perbandingan **Random Forest (Tanpa PCA vs PCA 2 Komponen)**, 
    **Feature Engineering**, dan **Hyperparameter Tuning** dengan validasi *10-Fold Stratified Cross-Validation*.
    """
)

# Sidebar: Sumber Data
st.sidebar.header("📂 Pengaturan Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset CSV (Opsional)", type=["csv"]
)

DEFAULT_DATA_PATH = os.path.join("data", "students_dropout_academic_success.csv")


@st.cache_data
def get_dataset(file_buffer):
    if file_buffer is not None:
        return load_and_clean_data(file_buffer)
    elif os.path.exists(DEFAULT_DATA_PATH):
        return load_and_clean_data(DEFAULT_DATA_PATH)
    return None


df = get_dataset(uploaded_file)

if df is None:
    st.warning(
        "⚠️ Dataset tidak ditemukan di `data/students_dropout_academic_success.csv`. "
        "Silakan upload file CSV melalui sidebar di sebelah kiri."
    )
    st.stop()


@st.cache_resource
def train_and_evaluate(dataframe):
    X_proc, X_eng, y_raw, target_col = prepare_features_and_target(dataframe)
    exp_results, trained_rf_tuned = run_all_experiments(
        X_proc, X_eng, y_raw, positive_class="Dropout"
    )
    return X_proc, X_eng, y_raw, target_col, exp_results, trained_rf_tuned


with st.spinner("Memproses data & menjalankan validasi silang 10-Fold Stratified CV..."):
    X_processed, X_engineered, y_raw, target_col, results, best_model = train_and_evaluate(df)

# Navigasi Tab Utama
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Business & Data Understanding",
    "2️⃣ Feature Engineering",
    "3️⃣ Evaluasi & Perbandingan Model",
    "4️⃣ Simulasi Prediksi Dropout",
])

# ==========================================
# TAB 1: BUSINESS & DATA UNDERSTANDING
# ==========================================
with tab1:
    st.subheader("Pemahaman Bisnis (Business Understanding)")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.info(
            "**Masalah & Tujuan Bisnis:**\n"
            "Mendeteksi mahasiswa yang berisiko *dropout* secara dini sebelum terjadi putus studi, "
            "sehingga dosen wali dan kemahasiswaan dapat memberikan intervensi akademik maupun finansial."
        )
    with col_b2:
        st.success(
            "**Tujuan Teknis (Data Mining Goal):**\n"
            "Membandingkan performa klasifikasi **Random Forest tanpa PCA** vs **PCA (2 Komponen)** "
            "serta pengembangan *Feature Engineering* pada kelas target `Dropout` (*one-vs-rest*)."
        )

    st.divider()
    st.subheader("Eksplorasi Dataset")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Mahasiswa", f"{df.shape[0]:,}")
    m2.metric("Jumlah Fitur Asli", f"{X_processed.shape[1]}")
    m3.metric("Missing Values", f"{int(df.isna().sum().sum())}")
    m4.metric("Data Duplikat", f"{int(df.duplicated().sum())}")

    col_d1, col_d2 = st.columns([1.2, 1])
    with col_d1:
        st.write("**Sampel Data Awal (5 Baris Pertama):**")
        st.dataframe(df.head(), use_container_width=True)
    with col_d2:
        st.write("**Distribusi Kelas Target (Imbalanced Check):**")
        fig_dist, ax_dist = plt.subplots(figsize=(6, 4))
        order = df[target_col].value_counts().index
        sns.countplot(
            data=df,
            x=target_col,
            order=order,
            hue=target_col,
            palette="viridis",
            legend=False,
            ax=ax_dist,
        )
        ax_dist.set_title("Distribusi Kelas Target Mahasiswa")
        ax_dist.set_xlabel("Kelas Target")
        ax_dist.set_ylabel("Jumlah Mahasiswa")
        for container in ax_dist.containers:
            ax_dist.bar_label(container, fmt="%d", padding=3)
        st.pyplot(fig_dist)

# ==========================================
# TAB 2: FEATURE ENGINEERING
# ==========================================
with tab2:
    st.subheader("Rekayasa Fitur Domain Akademik & Finansial")
    st.markdown(
        """
        Penambahan **5 fitur baru** (total menjadi **41 fitur** pada dataset standar) untuk meningkatkan sensitivitas model terhadap risiko *dropout*:
        1. `S1_approved_ratio`: Rasio mata kuliah lulus terhadap mata kuliah diambil di Semester 1.
        2. `S2_approved_ratio`: Rasio mata kuliah lulus terhadap mata kuliah diambil di Semester 2.
        3. `overall_grade_avg`: Rata-rata nilai Semester 1 dan Semester 2.
        4. `grade_trend`: Selisih nilai Semester 2 dikurangi Semester 1 (melihat penurunan/kenaikan performa).
        5. `financial_risk_score`: Skor risiko finansial dari status penunggak (`Debtor`) dan keterlambatan SPP (`Tuition fees up to date`).
        """
    )

    fe_cols = [
        "S1_approved_ratio",
        "S2_approved_ratio",
        "overall_grade_avg",
        "grade_trend",
        "financial_risk_score",
    ]
    preview_fe = X_engineered[fe_cols].copy()
    preview_fe["Target"] = y_raw.values
    st.dataframe(preview_fe.head(10), use_container_width=True)

    st.write("**Statistik Deskriptif Fitur Turunan:**")
    st.dataframe(X_engineered[fe_cols].describe().T.round(4), use_container_width=True)

# ==========================================
# TAB 3: EVALUASI & PERBANDINGAN MODEL
# ==========================================
with tab3:
    st.subheader("Perbandingan Performa 5 Skema Eksperimen (10-Fold Stratified CV)")
    metrics_df = pd.DataFrame({k: v["metrics"] for k, v in results.items()}).T
    st.dataframe(
        metrics_df.style.highlight_max(axis=0, color="#d1e7dd").format("{:.4f}"),
        use_container_width=True,
    )

    st.markdown(
        "> **Insight Utama:** Model Random Forest tanpa PCA jauh mengungguli skema PCA 2 komponen "
        "karena mempertahankan informasi fitur penuh (varians 2 komponen PCA hanya ~27.55%). "
        "Penambahan *Feature Engineering* dan *Hyperparameter Tuning* (`class_weight='balanced'`) "
        "meningkatkan **AUC** dan **Recall** dalam mendeteksi mahasiswa berisiko *dropout*."
    )

    st.divider()
    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.write("**Kurva ROC (One-vs-Rest: Kelas Dropout)**")
        fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5))
        for name, res in results.items():
            ax_roc.plot(
                res["fpr"],
                res["tpr"],
                label=f"{name} (AUC = {res['metrics']['AUC']:.4f})",
            )
        ax_roc.plot([0, 1], [0, 1], "k--", label="Random Guess")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.set_title("Perbandingan Kurva ROC")
        ax_roc.legend(loc="lower right", fontsize=8.5)
        ax_roc.grid(alpha=0.3)
        st.pyplot(fig_roc)

    with col_e2:
        st.write("**Confusion Matrix per Skema Model**")
        selected_model_cm = st.selectbox(
            "Pilih Model untuk Melihat Confusion Matrix:", list(results.keys()), index=3
        )
        cm = results[selected_model_cm]["cm"]
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.3))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Non-Dropout", "Dropout"],
            yticklabels=["Non-Dropout", "Dropout"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Prediksi Model")
        ax_cm.set_ylabel("Aktual")
        ax_cm.set_title(f"Confusion Matrix: {selected_model_cm}")
        st.pyplot(fig_cm)

# ==========================================
# TAB 4: SIMULASI PREDIKSI DROPOUT
# ==========================================
with tab4:
    st.subheader("Simulasi Deteksi Dini Mahasiswa (Model: RF Tuned + Feature Engineering)")
    st.write(
        "Masukkan indikator utama akademik dan finansial mahasiswa untuk memprediksi probabilitas risiko *dropout*."
    )

    threshold = st.slider(
        "Ambang Batas (Threshold) Probabilitas Dropout",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    default_input = X_processed.median().to_dict()

    with st.form("form_prediksi_dropout"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**📌 Profil & Finansial**")
            age = st.number_input("Usia saat mendaftar (Age at enrollment)", 17, 70, 20)
            admission_grade = st.number_input("Nilai Masuk (Admission grade)", 95.0, 190.0, 126.0)
            tuition_ok = st.selectbox(
                "Pembayaran SPP Lancar? (Tuition fees up to date)",
                options=[1, 0],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak / Menunggak (0)",
            )
            debtor = st.selectbox(
                "Memiliki Tunggakan/Hutang? (Debtor)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
            )
            scholarship = st.selectbox(
                "Penerima Beasiswa? (Scholarship holder)",
                options=[0, 1],
                format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)",
            )

        with c2:
            st.markdown("**📘 Akademik Semester 1**")
            s1_enrolled = st.number_input("SKS Diambil Sem 1", 0, 26, 6)
            s1_approved = st.number_input("SKS Lulus Sem 1", 0, 26, 5)
            s1_grade = st.number_input("Rata-rata Nilai Sem 1 (0 - 20)", 0.0, 20.0, 12.2)

        with c3:
            st.markdown("**📗 Akademik Semester 2**")
            s2_enrolled = st.number_input("SKS Diambil Sem 2", 0, 23, 6)
            s2_approved = st.number_input("SKS Lulus Sem 2", 0, 20, 5)
            s2_grade = st.number_input("Rata-rata Nilai Sem 2 (0 - 20)", 0.0, 20.0, 12.2)

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout")

    if submitted:
        input_row = default_input.copy()
        input_row["Age at enrollment"] = age
        input_row["Admission grade"] = admission_grade
        input_row["Tuition fees up to date"] = tuition_ok
        input_row["Debtor"] = debtor
        input_row["Scholarship holder"] = scholarship
        input_row["Curricular units 1st sem (enrolled)"] = s1_enrolled
        input_row["Curricular units 1st sem (approved)"] = s1_approved
        input_row["Curricular units 1st sem (grade)"] = s1_grade
        input_row["Curricular units 2nd sem (enrolled)"] = s2_enrolled
        input_row["Curricular units 2nd sem (approved)"] = s2_approved
        input_row["Curricular units 2nd sem (grade)"] = s2_grade

        input_df = pd.DataFrame([input_row])[X_processed.columns]
        prob_dropout = float(best_model.predict_proba(input_df)[0][1])
        is_high_risk = prob_dropout >= threshold

        st.divider()
        res_col1, res_col2, res_col3 = st.columns([1, 1, 2])
        with res_col1:
            st.metric("Probabilitas Dropout", f"{prob_dropout * 100:.2f}%")
        with res_col2:
            st.metric("Probabilitas Non-Dropout", f"{(1.0 - prob_dropout) * 100:.2f}%")
        with res_col3:
            if is_high_risk:
                st.error(
                    f"🚨 **Status: BERISIKO TINGGI DROPOUT** (≥ {threshold * 100:.0f}%)\n\n"
                    "Rekomendasi: Segera jadwalkan konseling dengan Dosen Wali dan evaluasi kendala akademik/finansial."
                )
            else:
                st.success(
                    f"✅ **Status: RISIKO RENDAH (AMAN)** (< {threshold * 100:.0f}%)\n\n"
                    "Rekomendasi: Pertahankan performa akademik dan pemantauan berkala."
                )
