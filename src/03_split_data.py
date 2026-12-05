"""Create reproducible train/test splits before any learned preprocessing.

For anemia, diabetes, and liver, identical feature rows are kept in one split
using StratifiedGroupKFold. Kidney has no repeated feature rows, so it uses a
stratified 80/20 train/test split. No imputation, encoding, scaling, or training
is performed here.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
SPLITS = ROOT / "data" / "splits"
REPORTS = ROOT / "reports"
SPLITS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "anemia": ("anemia.csv", "Result", ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"], True),
    "diabetes": ("diabetes_prediction_dataset.csv", "diabetes", ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"], True),
    "liver": ("indian_liver_patient.csv", "Dataset", ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", "Alkaline_Phosphotase", "Alamine_Aminotransferase", "Aspartate_Aminotransferase", "Total_Protiens", "Albumin", "Albumin_and_Globulin_Ratio"], True),
    "kidney": ("kidney_disease.csv", "classification", ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm", "cad", "appet", "pe", "ane"], False),
}

RANDOM_STATE = 42
TEST_SIZE = 0.20
rows = []

for name, (filename, target, features, group_identical_features) in DATASETS.items():
    path = INTERIM / filename
    df = pd.read_csv(path)
    X = df[features]
    y = df[target]

    if group_identical_features:
        # Hashes are used only as group IDs; the hash itself is never a model feature.
        groups = pd.util.hash_pandas_object(X, index=False).astype("uint64")
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        method = "StratifiedGroupKFold: identical feature rows stay together"
    else:
        train_idx, test_idx = train_test_split(
            df.index,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        groups = pd.util.hash_pandas_object(X, index=False).astype("uint64")
        method = "Stratified 80/20 split; no repeated feature rows found in audit"

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()
    train_groups = set(groups.iloc[train_idx].tolist())
    test_groups = set(groups.iloc[test_idx].tolist())
    overlap = len(train_groups.intersection(test_groups))
    if overlap:
        raise RuntimeError(f"Feature-group leakage detected for {name}: {overlap} groups")

    out_dir = SPLITS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    rows.append({
        "dataset": name,
        "split_method": method,
        "random_state": RANDOM_STATE,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_target_counts": repr(train[target].value_counts(dropna=False).to_dict()),
        "test_target_counts": repr(test[target].value_counts(dropna=False).to_dict()),
        "feature_groups_in_both_splits": overlap,
        "missing_cells_train_not_imputed": int(train[features].isna().sum().sum()),
        "missing_cells_test_not_imputed": int(test[features].isna().sum().sum()),
    })

report = pd.DataFrame(rows)
report_path = REPORTS / "train_test_split_summary.csv"
report.to_csv(report_path, index=False)
print("Train/test splits saved. No imputation, encoding, scaling, or model fitting was done.")
print(report.to_string(index=False))
print(f"Summary: {report_path}")
