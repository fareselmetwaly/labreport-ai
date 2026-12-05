"""Read-only quality audit for the four raw LabReport AI datasets.

This script does not clean, overwrite, split, or train on any data.
Run from any directory with: python3 src/01_initial_audit.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "anemia": ("anemia.csv", "Result", ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]),
    "diabetes": (
        "diabetes_prediction_dataset.csv",
        "diabetes",
        ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"],
    ),
    "liver": (
        "indian_liver_patient.csv",
        "Dataset",
        ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"],
    ),
    "kidney": (
        "kidney_disease.csv",
        "classification",
        ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"],
    ),
}

summary_rows = []
conflict_rows = []

for disease, (filename, target, features) in DATASETS.items():
    matches = list(RAW.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename} under {RAW}; found {len(matches)}")

    df = pd.read_csv(matches[0])
    missing = df[features].isna().sum()
    exact_duplicates = int(df.duplicated().sum())
    repeated_feature_rows = int(df.duplicated(subset=features, keep=False).sum())

    grouped = df.groupby(features, dropna=False)[target].nunique(dropna=False)
    conflicting_groups = grouped[grouped > 1]
    for key, label_count in conflicting_groups.items():
        values = key if isinstance(key, tuple) else (key,)
        conflict_rows.append({
            "dataset": disease,
            "target": target,
            "distinct_labels_for_same_features": int(label_count),
            "feature_values": repr(values),
        })

    summary_rows.append({
        "dataset": disease,
        "source_file": str(matches[0].relative_to(ROOT)),
        "rows": len(df),
        "columns_including_target_and_id": len(df.columns),
        "target_column": target,
        "target_counts_raw": repr(df[target].value_counts(dropna=False).to_dict()),
        "missing_cells_in_features": int(missing.sum()),
        "columns_with_missing_values": repr({k: int(v) for k, v in missing.items() if v}),
        "exact_duplicate_rows": exact_duplicates,
        "rows_with_repeated_feature_values": repeated_feature_rows,
        "feature_groups_with_conflicting_targets": len(conflicting_groups),
    })

summary_path = REPORTS / "initial_data_audit.csv"
conflict_path = REPORTS / "duplicate_feature_target_conflicts.csv"
pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
pd.DataFrame(conflict_rows, columns=[
    "dataset", "target", "distinct_labels_for_same_features", "feature_values"
]).to_csv(conflict_path, index=False)

print("Read-only audit complete. Raw files remain unchanged.")
print(f"Summary: {summary_path}")
print(f"Duplicate-feature target conflicts: {conflict_path}")
print(pd.DataFrame(summary_rows)[[
    "dataset", "rows", "missing_cells_in_features", "exact_duplicate_rows",
    "rows_with_repeated_feature_values", "feature_groups_with_conflicting_targets"
]].to_string(index=False))
