"""Create standardized working copies without imputation, deduplication, or splitting.

Safe, deterministic operations only:
- trim whitespace from text fields
- convert blank and '?' placeholders to missing values
- parse kidney PCV/WC/RC columns as numbers
Raw CSV files are never overwritten.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports"
INTERIM.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

FILES = [
    "anemia.csv",
    "diabetes_prediction_dataset.csv",
    "indian_liver_patient.csv",
    "kidney_disease.csv",
]

summary = []

for filename in FILES:
    matches = list(RAW.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {filename}; found {len(matches)}")

    source = matches[0]
    df = pd.read_csv(source)
    missing_before = int(df.isna().sum().sum())

    # Normalize text formatting, but keep meaningful values such as 'No Info'.
    for column in df.select_dtypes(include=["object", "string"]).columns:
        values = df[column].astype("string").str.strip()
        values = values.replace({"": pd.NA, "?": pd.NA})
        df[column] = values

    # These are numeric measurements stored as text in the kidney CSV.
    converted = []
    if filename == "kidney_disease.csv":
        for column in ["pcv", "wc", "rc"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            converted.append(column)

    destination = INTERIM / filename
    df.to_csv(destination, index=False)
    summary.append({
        "dataset_file": filename,
        "rows_preserved": len(df),
        "missing_cells_before": missing_before,
        "missing_cells_after_safe_formatting": int(df.isna().sum().sum()),
        "numeric_text_columns_converted": ", ".join(converted),
        "raw_source": str(source.relative_to(ROOT)),
        "working_copy": str(destination.relative_to(ROOT)),
    })

summary_path = REPORTS / "safe_formatting_summary.csv"
pd.DataFrame(summary).to_csv(summary_path, index=False)
print("Safe standardization complete; no imputation, row deletion, deduplication, or split was done.")
print(pd.DataFrame(summary).to_string(index=False))
print(f"Summary: {summary_path}")
