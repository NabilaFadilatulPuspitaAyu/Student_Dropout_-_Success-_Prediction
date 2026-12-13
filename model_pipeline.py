import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve,
)


def load_and_clean_data(file_path_or_buffer):
    """Memuat dataset CSV (otomatis deteksi delimiter , atau ;) dan membersihkan nama kolom."""
    df = pd.read_csv(file_path_or_buffer, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    return df


def perform_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan fitur turunan berbasis domain akademik & finansial sesuai tahap CRISP-DM."""
    if not isinstance(data, pd.DataFrame):
        df_out = pd.DataFrame(data)
    else:
        df_out = data.copy()

    s1_enrolled = pd.to_numeric(
        df_out["Curricular units 1st sem (enrolled)"], errors="coerce"
    )
    s1_approved = pd.to_numeric(
        df_out["Curricular units 1st sem (approved)"], errors="coerce"
    )
    s1_grade = pd.to_numeric(
        df_out["Curricular units 1st sem (grade)"], errors="coerce"
    )

    s2_enrolled = pd.to_numeric(
        df_out["Curricular units 2nd sem (enrolled)"], errors="coerce"
    )
    s2_approved = pd.to_numeric(
        df_out["Curricular units 2nd sem (approved)"], errors="coerce"
    )
    s2_grade = pd.to_numeric(
        df_out["Curricular units 2nd sem (grade)"], errors="coerce"
    )

    debtor = pd.to_numeric(df_out["Debtor"], errors="coerce")
    tuition_ok = pd.to_numeric(df_out["Tuition fees up to date"], errors="coerce")

    # 1. Rasio kelulusan mata kuliah Semester 1 & 2 (pertahankan NaN jika input NaN)
    df_out["S1_approved_ratio"] = np.where(
        s1_enrolled.isna(),
        np.nan,
        np.where(s1_enrolled > 0, s1_approved / s1_enrolled, 0.0),
    )

    df_out["S2_approved_ratio"] = np.where(
        s2_enrolled.isna(),
        np.nan,
        np.where(s2_enrolled > 0, s2_approved / s2_enrolled, 0.0),
    )

    # 2. Rata-rata nilai Semester 1 & 2
    df_out["overall_grade_avg"] = (s1_grade + s2_grade) / 2.0

    # 3. Selisih Nilai (Grade Trend) Semester 2 vs Semester 1
    df_out["grade_trend"] = s2_grade - s1_grade

    # 4. Indikator Risiko Finansial (Debtor & Keterlambatan SPP)
    df_out["financial_risk_score"] = debtor + (1.0 - tuition_ok)

    return df_out


def prepare_features_and_target(df: pd.DataFrame):
    """Memisahkan fitur X dan target y serta melakukan encoding jika dibutuhkan."""
    target_cols = [col for col in df.columns if col.lower() == "target"]
    if not target_cols:
        raise ValueError("Kolom 'target' tidak ditemukan pada dataset.")
    target_col = target_cols[0]

    X_raw = df.drop(columns=[target_col]).copy()
    y_raw = df[target_col].astype(str).str.strip().copy()

    cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(cat_cols) > 0:
        X_processed = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)
    else:
        X_processed = X_raw.copy()

    X_processed = X_processed.apply(pd.to_numeric, errors="coerce")
    X_engineered = perform_feature_engineering(X_processed)

    return X_processed, X_engineered, y_raw, target_col


def _make_fe_pipeline(model_step_name, estimator, use_pca=False):
    """Membantu menyusun pipeline dengan imputasi sebelum & sesudah feature engineering."""
    imputer_pre = SimpleImputer(strategy="median").set_output(transform="pandas")
    imputer_post = SimpleImputer(strategy="median").set_output(transform="pandas")

    steps = [
        ("imputer_pre", imputer_pre),
        ("fe", FunctionTransformer(perform_feature_engineering, validate=False)),
        ("imputer_post", imputer_post),
        ("scaler", StandardScaler()),
    ]
    if use_pca:
        steps.append(("pca", PCA(n_components=2, random_state=42)))
    steps.append((model_step_name, estimator))
    return Pipeline(steps)


def get_pipelines():
    """Mendefinisikan 5 pipeline eksperimen sesuai notebook."""
    rf_params = dict(
        n_estimators=10,
        max_features=None,
        max_depth=None,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )

    rf_tuned_params = dict(
        n_estimators=100,
        max_depth=12,
        min_samples_split=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipelines = {
        "Baseline RF (No PCA)": {
            "pipe": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("rf", RandomForestClassifier(**rf_params)),
            ]),
            "use_fe": False,
        },
        "Baseline RF + PCA (2D)": {
            "pipe": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=2, random_state=42)),
                ("rf", RandomForestClassifier(**rf_params)),
            ]),
            "use_fe": False,
        },
        "RF + Feature Engineering": {
            "pipe": _make_fe_pipeline("rf", RandomForestClassifier(**rf_params)),
            "use_fe": True,
        },
        "RF Tuned + FE": {
            "pipe": _make_fe_pipeline("rf", RandomForestClassifier(**rf_tuned_params)),
            "use_fe": True,
        },
        "HistGradientBoosting (Benchmark)": {
            "pipe": _make_fe_pipeline(
                "hgb",
                HistGradientBoostingClassifier(random_state=42, class_weight="balanced"),
            ),
            "use_fe": True,
        },
    }
    return pipelines


def run_all_experiments(X_processed, X_engineered, y_raw, positive_class="Dropout"):
    """Menjalankan evaluasi 10-Fold Stratified CV untuk seluruh skema model."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    pipelines = get_pipelines()
    results = {}

    y_bin = (y_raw.values == positive_class).astype(int)

    for name, cfg in pipelines.items():
        pipe = cfg["pipe"]
        X_data = X_processed

        oof_proba_pos = np.zeros(len(y_raw))
        oof_pred_bin = np.zeros(len(y_raw))

        for train_idx, val_idx in cv.split(X_data, y_raw):
            X_tr, X_va = X_data.iloc[train_idx], X_data.iloc[val_idx]
            y_tr_bin = y_bin[train_idx]

            pipe.fit(X_tr, y_tr_bin)
            oof_proba_pos[val_idx] = pipe.predict_proba(X_va)[:, 1]
            oof_pred_bin[val_idx] = pipe.predict(X_va)

        metrics = {
            "AUC": roc_auc_score(y_bin, oof_proba_pos),
            "Accuracy": accuracy_score(y_bin, oof_pred_bin),
            "F1 Score": f1_score(y_bin, oof_pred_bin, zero_division=0),
            "Precision": precision_score(y_bin, oof_pred_bin, zero_division=0),
            "Recall": recall_score(y_bin, oof_pred_bin, zero_division=0),
            "MCC": matthews_corrcoef(y_bin, oof_pred_bin),
        }

        fpr, tpr, _ = roc_curve(y_bin, oof_proba_pos)
        cm = confusion_matrix(y_bin, oof_pred_bin)

        results[name] = {
            "metrics": metrics,
            "fpr": fpr,
            "tpr": tpr,
            "cm": cm,
        }

    best_model = get_pipelines()["RF Tuned + FE"]["pipe"]
    best_model.fit(X_processed, y_bin)

    return results, best_model
