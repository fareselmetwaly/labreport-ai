"""Create SHAP global feature-importance summaries for the trained XGBoost models.

Uses a fixed sample from each held-out test set for post-hoc explanation only.
It does not fit or tune models.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

FEATURES = {
    "anemia": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"] + [f"{c}__was_missing" for c in ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]],
    "diabetes": ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"] + [f"{c}__was_missing" for c in ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]],
    "liver": ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"] + [f"{c}__was_missing" for c in ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"]],
    "kidney": ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"] + [f"{c}__was_missing" for c in ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"]],
}
TARGETS = {"anemia": "Result", "diabetes": "diabetes", "liver": "Dataset", "kidney": "classification"}

for disease, features in FEATURES.items():
    test = pd.read_csv(PROCESSED / disease / "test_imputed.csv")
    X = test[features]
    if len(X) > 500:
        X = X.sample(n=500, random_state=42)

    pipeline = joblib.load(MODELS / disease / "xgboost_pipeline.joblib")
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]

    importance = pd.DataFrame({
        "encoded_feature": feature_names,
        "mean_absolute_shap_value": np.abs(values).mean(axis=0),
    }).sort_values("mean_absolute_shap_value", ascending=False)
    importance["interpretation_note"] = "Contribution to this model's output; not a causal or medical explanation"
    importance.to_csv(REPORTS / f"{disease}_shap_importance.csv", index=False)

    top = importance.head(10).sort_values("mean_absolute_shap_value")
    plt.figure(figsize=(9, 5.5))
    plt.barh(top["encoded_feature"], top["mean_absolute_shap_value"], color="#3b82f6")
    plt.xlabel("Mean absolute SHAP value (model-output contribution)")
    plt.title(f"{disease.title()} — Top SHAP features")
    plt.tight_layout()
    plt.savefig(FIGURES / f"{disease}_shap_top_features.png", dpi=180, bbox_inches="tight")
    plt.close()
    print(f"{disease}: SHAP summary based on {len(X)} held-out examples; top feature: {importance.iloc[0]['encoded_feature']}")

print(f"SHAP tables and charts saved under {REPORTS}")
