"""Audit whether anemia labels are deterministically separated by Gender/Hemoglobin.

This reports a target-construction dependency. It does not change features,
labels, splits, or models.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "interim" / "anemia.csv"
OUTPUT = ROOT / "reports" / "anemia_label_dependency_audit.csv"

frame = pd.read_csv(INPUT)
required = {"Gender", "Hemoglobin", "Result"}
missing = required.difference(frame.columns)
if missing:
    raise ValueError(f"Anemia file is missing required columns: {sorted(missing)}")

pair_label_counts = frame.groupby(["Gender", "Hemoglobin"], dropna=False)["Result"].nunique()
conflicting_pairs = int((pair_label_counts > 1).sum())
rows = []
for gender_code, group in frame.groupby("Gender", dropna=False):
    positive = group.loc[group["Result"] == 1, "Hemoglobin"].dropna()
    negative = group.loc[group["Result"] == 0, "Hemoglobin"].dropna()
    positive_max = float(positive.max()) if not positive.empty else float("nan")
    negative_min = float(negative.min()) if not negative.empty else float("nan")
    rows.append({
        "dataset": "anemia",
        "gender_code_as_stored": gender_code,
        "rows": len(group),
        "positive_label": 1,
        "positive_rows": int((group["Result"] == 1).sum()),
        "positive_hemoglobin_min": float(positive.min()) if not positive.empty else float("nan"),
        "positive_hemoglobin_max": positive_max,
        "negative_label": 0,
        "negative_rows": int((group["Result"] == 0).sum()),
        "negative_hemoglobin_min": negative_min,
        "negative_hemoglobin_max": float(negative.max()) if not negative.empty else float("nan"),
        "positive_max_below_negative_min": bool(positive_max < negative_min),
        "distinct_labels_per_gender_hemoglobin_pair_max": int(pair_label_counts.max()),
        "gender_hemoglobin_pairs_with_conflicting_labels": conflicting_pairs,
        "interpretation": "Potential target-construction shortcut; not evidence of clinical generalization.",
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUTPUT, index=False)
print("Anemia label-dependency audit (codes are shown as stored; no gender meaning assumed):")
print(pd.DataFrame(rows).to_string(index=False))
print(f"Report: {OUTPUT}")
