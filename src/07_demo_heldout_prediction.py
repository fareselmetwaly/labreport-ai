"""Show predictions for one already-held-out test example.

This is a demonstration, not a new evaluation. Aggregate metrics remain in
reports/model_evaluation_metrics.csv. Scores are not calibrated medical risks.
"""
from pathlib import Path
import argparse
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TARGETS = {
    "anemia": "Result",
    "diabetes": "diabetes",
    "liver": "Dataset",
    "kidney": "classification",
}

DISPLAY = {
    "anemia": {0: "لا أنيميا (Result=0)", 1: "أنيميا (Result=1)"},
    "diabetes": {0: "لا سكري (diabetes=0)", 1: "سكري (diabetes=1)"},
    "liver": {0: "لا مرض كبد (Dataset=2)", 1: "مرض كبد (Dataset=1)"},
    "kidney": {0: "لا CKD (notckd)", 1: "CKD (ckd)"},
}

POSITIVE_MAPS = {
    "anemia": {0: 0, 1: 1},
    "diabetes": {0: 0, 1: 1},
    "liver": {1: 1, 2: 0},
    "kidney": {"notckd": 0, "ckd": 1},
}

parser = argparse.ArgumentParser(description="Demo one row from a held-out test set")
parser.add_argument("disease", choices=TARGETS, help="anemia, diabetes, liver, or kidney")
parser.add_argument("--row", type=int, default=0, help="zero-based row index in that disease's test split")
args = parser.parse_args()

disease = args.disease
target = TARGETS[disease]
data = pd.read_csv(PROCESSED / disease / "test_imputed.csv")
if args.row < 0 or args.row >= len(data):
    raise SystemExit(f"row must be between 0 and {len(data)-1}")

sample = data.iloc[[args.row]]
features = [c for c in data.columns if c != target]
pipeline = joblib.load(MODELS / disease / "xgboost_pipeline.joblib")
score = float(pipeline.predict_proba(sample[features])[:, 1][0])
predicted_positive = int(score >= 0.5)
actual_value = sample[target].iloc[0]
actual_positive = POSITIVE_MAPS[disease].get(actual_value)
if actual_positive is None:
    actual_positive = POSITIVE_MAPS[disease].get(str(actual_value))
if actual_positive is None:
    raise ValueError(f"Unknown actual target label {actual_value!r} for {disease}")

predictions = pd.read_csv(REPORTS / f"{disease}_test_predictions.csv")
baseline_positive = int(predictions.iloc[args.row]["baseline_prediction"])

print(f"Dataset: {disease}; held-out test row: {args.row} (row numbering starts at 0)")
print(f"Actual label:      {DISPLAY[disease][int(actual_positive)]}")
print(f"Majority baseline: {DISPLAY[disease][baseline_positive]}")
print(f"XGBoost output:    {DISPLAY[disease][predicted_positive]}")
print(f"XGBoost score for positive class: {score:.4f} (not a calibrated medical risk)")
print("Use the aggregate metrics CSV—not this single example—to judge model performance.")
