#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 src/01_initial_audit.py
python3 src/02_standardize_formats.py
python3 src/09_audit_anemia_label.py
python3 src/03_split_data.py
python3 src/04_impute_train_only.py
python3 src/05_train_and_evaluate.py
python3 src/06_explain_shap.py
