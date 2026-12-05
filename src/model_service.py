"""Shared validation and inference helpers for the CLI demo and Gradio UI.

Predictions are dataset-label classifications for an academic prototype, not
medical diagnoses or calibrated clinical risks.
"""
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "models"

CONFIG: dict[str, dict[str, Any]] = {
    "anemia": {
        "title_ar": "الأنيميا",
        "target": "Result",
        "features": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"],
        "numeric": ["Hemoglobin", "MCH", "MCHC", "MCV"],
        "categorical": ["Gender"],
        "binary_numeric": ["Gender"],
        "labels": {0: "غير مصنف كأنيميا حسب وسم البيانات (Result=0)", 1: "مصنف كأنيميا حسب وسم البيانات (Result=1)"},
        "positive_label": "Result=1",
    },
    "diabetes": {
        "title_ar": "السكري",
        "target": "diabetes",
        "features": ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"],
        "numeric": ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"],
        "categorical": ["gender", "smoking_history"],
        "binary_numeric": ["hypertension", "heart_disease"],
        "labels": {0: "غير مصنف كسكري حسب وسم البيانات (diabetes=0)", 1: "مصنف كسكري حسب وسم البيانات (diabetes=1)"},
        "positive_label": "diabetes=1",
    },
    "liver": {
        "title_ar": "الكبد",
        "target": "Dataset",
        "features": ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"],
        "numeric": ["Age", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"],
        "categorical": ["Gender"],
        "binary_numeric": [],
        "labels": {0: "لا مرض كبد حسب وسم البيانات (Dataset=2)", 1: "مرض كبد حسب وسم البيانات (Dataset=1)"},
        "positive_label": "Dataset=1",
    },
    "kidney": {
        "title_ar": "الكلى",
        "target": "classification",
        "features": ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"],
        "numeric": ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"],
        "categorical": ["sg", "al", "su", "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"],
        "binary_numeric": [],
        "labels": {0: "لا CKD حسب وسم البيانات (notckd)", 1: "CKD حسب وسم البيانات (ckd)"},
        "positive_label": "classification=ckd",
    },
}


def _check_disease(disease: str) -> dict[str, Any]:
    if disease not in CONFIG:
        allowed = ", ".join(CONFIG)
        raise ValueError(f"اسم النموذج غير معروف. اختر أحد الخيارات: {allowed}.")
    return CONFIG[disease]


@lru_cache(maxsize=None)
def load_training_data(disease: str) -> pd.DataFrame:
    _check_disease(disease)
    path = SPLITS / disease / "train.csv"
    if not path.is_file():
        raise FileNotFoundError(f"ملف تدريب {disease} غير موجود: {path}")
    return pd.read_csv(path)


@lru_cache(maxsize=None)
def load_model(disease: str):
    _check_disease(disease)
    path = MODELS / disease / "xgboost_pipeline.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"النموذج المحفوظ لـ{disease} غير موجود: {path}")
    return joblib.load(path)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _coerce_category(value: Any, train_series: pd.Series, column: str) -> Any:
    if pd.api.types.is_numeric_dtype(train_series.dtype):
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"الحقل {column} يجب أن يكون رقمًا من الفئات المعروفة في بيانات التدريب.")
        if not math.isfinite(number):
            raise ValueError(f"الحقل {column} يجب أن يكون قيمة رقمية محدودة.")
        if pd.api.types.is_integer_dtype(train_series.dtype):
            if not number.is_integer():
                raise ValueError(f"الحقل {column} يقبل أعدادًا صحيحة فقط.")
            value = int(number)
        else:
            value = number
    else:
        value = str(value).strip()

    known = train_series.dropna().unique().tolist()
    if not any(value == category for category in known):
        preview = ", ".join(str(item) for item in known[:10])
        raise ValueError(f"قيمة {column} غير موجودة ضمن فئات التدريب. أمثلة الفئات المتاحة: {preview}.")
    return value


def predict_record(disease: str, values: dict[str, Any]) -> dict[str, Any]:
    """Validate one feature record, use training-only imputation and predict."""
    cfg = _check_disease(disease)
    if not isinstance(values, dict):
        raise ValueError("الإدخال يجب أن يكون مجموعة حقول وقيم.")

    features = cfg["features"]
    missing_keys = [name for name in features if name not in values]
    extra_keys = [name for name in values if name not in features]
    if missing_keys or extra_keys:
        parts = []
        if missing_keys:
            parts.append("حقول ناقصة: " + ", ".join(missing_keys))
        if extra_keys:
            parts.append("حقول غير متوقعة: " + ", ".join(extra_keys))
        raise ValueError("؛ ".join(parts) + ". راجع أسماء الحقول.")

    train = load_training_data(disease)
    row: dict[str, Any] = {}
    imputed_fields: list[str] = []
    out_of_training_range: list[str] = []

    for column in features:
        raw = values[column]
        if _is_missing(raw):
            row[column] = np.nan
            imputed_fields.append(column)
            continue

        if column in cfg["numeric"]:
            try:
                number = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"الحقل {column} يجب أن يحتوي على رقم، وليس {raw!r}.")
            if not math.isfinite(number):
                raise ValueError(f"الحقل {column} يجب أن يكون رقمًا محدودًا، وليس NaN أو Infinity.")
            if number < 0:
                raise ValueError(f"الحقل {column} لا يقبل قيمة سالبة في أداة التجربة.")
            if column in cfg["binary_numeric"] and number not in (0.0, 1.0):
                raise ValueError(f"الحقل {column} يقبل 0 أو 1 فقط.")
            row[column] = int(number) if column in cfg["binary_numeric"] else number
            if column not in cfg["binary_numeric"]:
                minimum = float(train[column].min())
                maximum = float(train[column].max())
                if number < minimum or number > maximum:
                    out_of_training_range.append(column)
            continue

        row[column] = _coerce_category(raw, train[column], column)

    X = pd.DataFrame([row], columns=features)
    for column in features:
        missing_flag = f"{column}__was_missing"
        X[missing_flag] = X[column].isna().astype("int8")
        if X[column].isna().any():
            if column in cfg["numeric"]:
                fill_value = train[column].median()
            else:
                modes = train[column].mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else pd.NA
            if pd.isna(fill_value):
                raise ValueError(f"تعذر تعويض الحقل {column}: لا توجد قيمة صالحة في بيانات التدريب.")
            X[column] = X[column].fillna(fill_value)

    model_features = features + [f"{column}__was_missing" for column in features]
    try:
        model = load_model(disease)
        positive_score = float(model.predict_proba(X[model_features])[:, 1][0])
    except Exception as exc:
        raise RuntimeError(f"تعذر تشغيل نموذج {cfg['title_ar']}. تحقق من ملفات النموذج والبيانات. التفاصيل: {exc}") from exc

    predicted_class = int(positive_score >= 0.5)
    result = {
        "dataset": disease,
        "model": "XGBoost",
        "target": cfg["target"],
        "predicted_class": predicted_class,
        "predicted_label_ar": cfg["labels"][predicted_class],
        "positive_dataset_label": cfg["positive_label"],
        "positive_class_score": round(positive_score, 6),
        "decision_threshold": 0.5,
        "imputed_fields": imputed_fields,
        "outside_training_range_fields": out_of_training_range,
        "medical_notice": "تصنيف أكاديمي مبني على بيانات التدريب، وليس تشخيصًا أو احتمال خطر طبي معايرًا.",
    }
    return result
