"""Impute feature missingness using training data only, then transform test data.

Input: fixed splits under data/splits/ and standardized copies under data/interim/.
Output: imputed copies under data/processed/.
No target values are imputed. Raw/interim/split files remain unchanged.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "anemia": {
        "target": "Result",
        "features": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"],
        "numeric": ["Hemoglobin", "MCH", "MCHC", "MCV"],
        "categorical": ["Gender"],
    },
    "diabetes": {
        "target": "diabetes",
        "features": ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"],
        "numeric": ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"],
        "categorical": ["gender", "smoking_history"],
    },
    "liver": {
        "target": "Dataset",
        "features": ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"],
        "numeric": ["Age", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"],
        "categorical": ["Gender"],
    },
    "kidney": {
        "target": "classification",
        "features": ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"],
        "numeric": ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"],
        # UCI describes sg, al, and su as categorical attributes.
        "categorical": ["sg", "al", "su", "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"],
    },
}

parameter_rows = []

for disease, cfg in CONFIG.items():
    train = pd.read_csv(SPLITS / disease / "train.csv")
    test = pd.read_csv(SPLITS / disease / "test.csv")
    target = cfg["target"]
    features = cfg["features"]

    # Keep only model features plus target; this excludes kidney's record id.
    train_out = train[features + [target]].copy()
    test_out = test[features + [target]].copy()

    for column in features:
        train_missing = int(train_out[column].isna().sum())
        test_missing = int(test_out[column].isna().sum())
        indicator = f"{column}__was_missing"

        # A fixed missingness flag is a direct, deterministic feature transformation.
        train_out[indicator] = train_out[column].isna().astype("int8")
        test_out[indicator] = test_out[column].isna().astype("int8")

        if column in cfg["numeric"]:
            fill_value = train_out[column].median()
            feature_type = "numeric"
            strategy = "median_from_train"
        elif column in cfg["categorical"]:
            modes = train_out[column].mode(dropna=True)
            fill_value = modes.iloc[0] if not modes.empty else pd.NA
            feature_type = "categorical"
            strategy = "most_frequent_from_train"
        else:
            raise ValueError(f"Feature {column} lacks a declared type in {disease}")

        if train_missing or test_missing:
            if pd.isna(fill_value):
                raise ValueError(f"Cannot learn imputation value from training data: {disease}.{column}")
            train_out[column] = train_out[column].fillna(fill_value)
            test_out[column] = test_out[column].fillna(fill_value)
        else:
            strategy = "no_missing_in_splits"
            fill_value = ""

        parameter_rows.append({
            "dataset": disease,
            "feature": column,
            "feature_type": feature_type,
            "imputation_strategy": strategy,
            "value_learned_from_training": fill_value,
            "missing_in_train_before": train_missing,
            "missing_in_test_before": test_missing,
            "missing_indicator_added": True,
        })

    remaining_train = int(train_out[features].isna().sum().sum())
    remaining_test = int(test_out[features].isna().sum().sum())
    if remaining_train or remaining_test:
        raise RuntimeError(f"Missing feature values remain for {disease}: train={remaining_train}, test={remaining_test}")

    out_dir = PROCESSED / disease
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(out_dir / "train_imputed.csv", index=False)
    test_out.to_csv(out_dir / "test_imputed.csv", index=False)
    print(f"{disease}: saved {len(train_out)} train / {len(test_out)} test rows; remaining feature NA = 0")

params = pd.DataFrame(parameter_rows)
report_path = REPORTS / "imputation_parameters.csv"
params.to_csv(report_path, index=False)
print(f"Training-only imputation values and indicators documented at: {report_path}")
