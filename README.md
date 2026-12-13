# 🎓 Klasifikasi Risiko Dropout Mahasiswa (CRISP-DM) - Streamlit App

Aplikasi *Early Warning System* (EWS) berbasis web untuk mendeteksi dini risiko *dropout* mahasiswa menggunakan algoritma **Random Forest**, **Feature Engineering**, dan validasi **10-Fold Stratified Cross-Validation**.

## Fitur Aplikasi
1. **Business & Data Understanding**: Ringkasan masalah bisnis dan visualisasi distribusi kelas target (*imbalanced data*).
2. **Feature Engineering**: Penambahan fitur rasio kelulusan SKS, tren nilai antar semester, dan indikator risiko finansial.
3. **Evaluasi & Perbandingan Model**: Tabel metrik lengkap (AUC, Accuracy, F1, Precision, Recall, MCC), Kurva ROC, dan Confusion Matrix untuk 5 skema eksperimen.
4. **Simulasi Prediksi Dropout**: Formulir interaktif untuk memprediksi probabilitas risiko *dropout* mahasiswa secara *real-time*.

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Catatan Dataset
Letakkan file `students_dropout_academic_success.csv` di dalam folder `data/` sebelum melakukan push ke GitHub, atau upload langsung melalui menu sidebar saat aplikasi dijalankan.
