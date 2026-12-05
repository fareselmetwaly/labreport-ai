"""Train one XGBoost classifier per disease and compare with a majority baseline.

Preprocessing/imputation is already fit from training data only. One-hot encoding
is fit on training data inside the pipeline. The test set is evaluated once and
is not used for tuning.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "anemia": {
        "target": "Result",
        "features": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"] + [f"{c}__was_missing" for c in ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]],
        "categorical": ["Gender"],
        "positive_map": {0: 0, 1: 1},
    },
    "diabetes": {
        "target": "diabetes",
        "features": ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"] + [f"{c}__was_missing" for c in ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]],
        "categorical": ["gender", "smoking_history"],
        "positive_map": {0: 0, 1: 1},
    },
    "liver": {
        "target": "Dataset",
        "features": ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"] + [f"{c}__was_missing" for c in ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"]],
        "categorical": ["Gender"],
        "positive_map": {1: 1, 2: 0},
    },
    "kidney": {
        "target": "classification",
        "features": ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"] + [f"{c}__was_missing" for c in ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"]],
        "categorical": ["sg", "al", "su", "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"],
        "positive_map": {"notckd": 0, "ckd": 1},
    },
}


def binary_labels(series, mapping, dataset_name):
    labels = series.map(mapping)
    if labels.isna().any():
        unknown = series[labels.isna()].unique().tolist()
        raise ValueError(f"Unmapped target labels in {dataset_name}: {unknown}")
    return labels.astype("int8")


def metric_row(dataset, model_name, y_true, y_pred, scores):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "dataset": dataset,
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_positive": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity_positive": recall_score(y_true, y_pred, zero_division=0),
        "specificity_negative": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1_positive": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc_average_precision": average_precision_score(y_true, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "test_rows": len(y_true),
    }

all_metrics = []

for disease, cfg in CONFIG.items():
    train = pd.read_csv(PROCESSED / disease / "train_imputed.csv")
    test = pd.read_csv(PROCESSED / disease / "test_imputed.csv")
    X_train = train[cfg["features"]]
    X_test = test[cfg["features"]]
    y_train = binary_labels(train[cfg["target"]], cfg["positive_map"], disease)
    y_test = binary_labels(test[cfg["target"]], cfg["positive_map"], disease)

    # Baseline: predict the majority class observed in training only.
    majority_class = int(y_train.mode().iloc[0])
    baseline_pred = np.full(len(y_test), majority_class, dtype="int8")
    # Constant uninformative score for AUC metrics; hard predictions remain majority class.
    baseline_scores = np.full(len(y_test), float(y_train.mean()))
    all_metrics.append(metric_row(disease, "Majority-class baseline", y_test, baseline_pred, baseline_scores))

    categorical = cfg["categorical"]
    preprocessor = ColumnTransformer(
        transformers=[("categorical_one_hot", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough",
    )
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count if positive_count else 1.0

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=4,
            tree_method="hist",
        )),
    ])

    # fit() learns the one-hot categories and model from training only.
    pipeline.fit(X_train, y_train)
    xgb_scores = pipeline.predict_proba(X_test)[:, 1]
    xgb_pred = (xgb_scores >= 0.5).astype("int8")
    all_metrics.append(metric_row(disease, "XGBoost", y_test, xgb_pred, xgb_scores))

    model_dir = MODELS / disease
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "xgboost_pipeline.joblib")

    predictions = pd.DataFrame({
        "y_true_positive_is_1": y_test.to_numpy(),
        "baseline_prediction": baseline_pred,
        "xgboost_prediction": xgb_pred,
        "xgboost_positive_score": xgb_scores,
    })
    predictions.to_csv(REPORTS / f"{disease}_test_predictions.csv", index=False)

    with open(model_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "target": cfg["target"],
            "positive_class_mapping": {str(k): v for k, v in cfg["positive_map"].items()},
            "majority_baseline_class_from_training": majority_class,
            "positive_class_weight_from_training": scale_pos_weight,
            "decision_threshold": 0.5,
            "hyperparameters": {
                "n_estimators": 150, "max_depth": 3, "learning_rate": 0.05,
                "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 42,
            },
            "test_used_for_tuning": False,
        }, f, indent=2)

metrics = pd.DataFrame(all_metrics)
metrics_path = REPORTS / "model_evaluation_metrics.csv"
metrics.to_csv(metrics_path, index=False)
print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nMetrics saved to: {metrics_path}")
