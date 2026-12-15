&lt;div align=&quot;center&quot;&gt;

# LabReport AI

**Bilingual Clinical Lab Triage, Explainable Machine Learning & Cited Medical RAG Assistant**

[Python](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2F)
[XGBoost](https://www.google.com/search?q=https%3A%2F%2Fxgboost.readthedocs.io%2F)
[Gradio](https://www.google.com/search?q=https%3A%2F%2Fwww.gradio.app%2F)
[SHAP](https://www.google.com/search?q=https%3A%2F%2Fshap.readthedocs.io%2F)
[n8n](https://www.google.com/search?q=https%3A%2F%2Fn8n.io%2F)
[Docker](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fspaces)

*Turning complex lab abbreviations (`HbA1c`, `ALT`, `Creatinine`, `Hemoglobin`) into clear, explainable insights and WHO/ADA-grounded guidance in Arabic (RTL) and English (LTR).*

&lt;/div&gt;

> **Academic & Non-Diagnostic Notice:** LabReport AI is an academic machine learning and clinical decision-support prototype developed at Mansoura University (Computer Science). Model outputs are uncalibrated classification scores trained on public datasets and **must not** be used for medical diagnosis or treatment. Always consult a qualified physician.

---

## Overview

Patients routinely receive laboratory reports filled with technical abbreviations and wait days before a clinician explains what their numbers mean. **LabReport AI** bridges that gap through an end-to-end, leak-free pipeline that combines:

- **4 Specialized XGBoost Classifiers** — Dedicated binary models for **Anemia**, **Diabetes**, **Liver Disease**, and **Chronic Kidney Disease (CKD)**, each trained on its own disease-specific clinical features rather than forcing incompatible lab panels into a single model.
- **Leak-Free ML Engineering** — Raw datasets remain untouched; group-aware stratified splitting (`StratifiedGroupKFold`, 80/20) prevents duplicate-row leakage, and median/mode imputation plus missingness indicators (`_was_missing`) are fit strictly on training folds.
- **Transparent Explainability (SHAP)** — Global feature-importance plots and held-out evaluation metrics open the black box behind each prediction.
- **Cited Medical RAG Agent (n8n)** — Automatically routes each prediction to a disease-specialized AI assistant grounded in **WHO / ADA** clinical guidelines, returning structured follow-up protocols, doctor-visit questions, and inline citation IDs (e.g., `WHO-DM-0016`) alongside an interactive session-aware follow-up chat.
- **Bilingual 3-Step Clinical UI** — Clean Gradio 5 interface supporting instant **Arabic (RTL)** and **English (LTR)** switching without recomputing predictions or losing chat history.
- **CPU-Only Deployment Ready** — Lightweight Docker container requiring no GPU, ready for free hosting on **Hugging Face Spaces** or **Railway**.

---

## System Architecture

```mermaid
flowchart LR
    U["User (Arabic RTL / English LTR)"] --> UI["Gradio 5 Frontend (app.py)"]
    UI --> VAL["Input Validation & Train-Only Imputation (model_service.py)"]
    VAL --> ML["4 Independent XGBoost Pipelines (Anemia, Diabetes, Liver, Kidney)"]
    ML --> RES["Step 2: Prediction & Summary"]
    RES --> SHAP["Step 3: SHAP Plots & Held-Out Metrics"]
    RES --> HOOK["n8n Webhook Client (rag_agent.py)"]
    HOOK --> N8N["n8n Medical Orchestrator"]
    N8N --> RAG["WHO / ADA Guideline RAG Specialist"]
    RAG --> CHAT["Step 3: Cited Report & Follow-Up Chat (session_id)"]
```

---

## Model Performance (Held-Out Test Sets)

All models were evaluated on unseen 20% held-out splits against a majority-class baseline (`reports/model_evaluation_metrics.csv`):

| Disease Panel | Test Rows | Baseline Acc | XGBoost Acc | Balanced Acc | Precision (+) | Recall (+) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anemia** \* | 284 | 56.3% | **100.0%** | 100.0% | 100.0% | 100.0% | **1.000** | 1.000 |
| **Diabetes** | 20,001 | 91.5% | 90.1% | **91.3%** | 45.8% | **92.8%** | **0.979** | 0.887 |
| **Liver** | 117 | 70.9% | 63.2% | **59.3%** | 77.0% | 68.7% | **0.655** | 0.854 |
| **Kidney (CKD)** | 80 | 62.5% | **98.8%** | 98.3% | 98.0% | **100.0%** | **0.999** | 1.000 |

### Scientific Integrity & Audit Notes

- **\* Anemia 100% Score Audit (`src/09_audit_anemia_label.py`):** Rather than treating 100% accuracy as model perfection, we audited the dataset and confirmed deterministic label construction with zero overlap on `(Gender, Hemoglobin)` thresholds (`11.9 / 12.0` and `13.4 / 13.5`).
- **Diabetes Class Imbalance:** The dataset contains a strong class skew (`91.5%` negative vs. `8.5%` positive). Applying train-only `scale_pos_weight` lifted positive-class recall from `0.0%` (baseline) to **92.8%** (`1,578 TP`, `122 FN`), prioritizing screening sensitivity.
- **Liver Small-Sample Limitation:** With 583 total records (`117` test rows), the majority baseline achieves `70.9%` accuracy only by predicting every patient positive (`0%` specificity). XGBoost improves specificity to **50.0%** (`PR-AUC = 0.854`), while highlighting the need for larger multi-center cohorts.
- **Diabetes Top SHAP Drivers (`reports/diabetes_shap_importance.csv`):** `HbA1c level` (`1.6924`), `blood glucose level` (`1.0831`), and `age` (`0.6890`).

---

## User Workflow (3-Step Clinical Flow)

1. **Step 1 — Enter & Review Lab Values:** Select one of the four disease tabs (`Anemia`, `Diabetes`, `Liver`, `Kidney`), enter or adjust clinical values, or load realistic example values. Invalid/negative values are rejected upfront; omitted fields are imputed using saved training-set statistics and explicitly flagged to the user.
2. **Step 2 — Instant ML Triage Result:** Displays the predicted class, model confidence score, reviewed inputs summary, missing-value disclosures, and a prominent non-diagnostic disclaimer.
3. **Step 3 — SHAP Explainability & Cited AI Assistant:** Presents SHAP feature-importance charts, held-out benchmark metrics, an automatically routed n8n specialist explanation with inline WHO/ADA citation badges, and a persistent follow-up Q&A chat tied to the patient's `session_id`.

---

## n8n Medical Assistant API Contract

`src/rag_agent.py` communicates with an external **n8n** workflow over HTTP POST (`timeout=60s`). The internal key `"anemia"` is automatically normalized to `"anaemia"` to match the orchestrator's routing contract.

**Request Payload:**
```json
{
  "query": "Patient clinical summary or follow-up question",
  "session_id": "unique-patient-session-uuid",
  "predicted_disease": "diabetes"
}
```
*Supported `predicted_disease` values: `"diabetes"`, `"anaemia"`, `"liver"`, `"kidney"`, or `""`.*

**Expected Response:**
```json
{
  "specialist": "diabetes",
  "answer": "Structured Arabic or English medical guidance with [ID: WHO-DM-0016] citations..."
}
```

---

## Project Structure

```text
labreport_ai_ml/
├── app.py                          # Gradio 5 bilingual 3-step application entry point
├── Dockerfile                      # CPU-only container ready for Hugging Face Spaces (port 7860)
├── requirements.txt                # Python dependencies
├── DEPLOYMENT.md                   # Cloud deployment checklist
├── data/
│   ├── raw/                        # Untouched original clinical datasets
│   ├── interim/                    # Safely standardized formatting outputs
│   ├── splits/                     # Leak-free 80/20 group-stratified splits
│   └── processed/                  # Train-only imputed datasets
├── models/                         # Serialized XGBoost scikit-learn Pipelines (.joblib)
├── reports/                        # Evaluation CSVs, SHAP tables, audit reports & plots
├── src/
│   ├── 01_initial_audit.py         # Raw schema, missingness & duplicate conflict audit
│   ├── 02_standardize_formats.py   # Non-destructive string/numeric standardization
│   ├── 03_split_data.py            # StratifiedGroupKFold 80/20 split (zero leakage check)
│   ├── 04_impute_train_only.py     # Median/mode train-only imputation + missing flags
│   ├── 05_train_and_evaluate.py    # Train 4 XGBoost models & export benchmark metrics
│   ├── 06_explain_shap.py          # Generate SHAP feature-importance tables & plots
│   ├── 07_demo_heldout_prediction.py
│   ├── 08_predict_custom_input.py
│   ├── 09_audit_anemia_label.py    # Deterministic threshold audit for Anemia dataset
│   ├── model_service.py            # Validation, imputation & inference service layer
│   ├── pipeline_adapter.py         # Bridges ML inference, SHAP & n8n session state
│   ├── rag_agent.py                # n8n Webhook client & disease-key normalization
│   ├── ui_components.py            # Custom HTML/CSS components, RTL fixes & Markdown/LaTeX renderer
│   └── ui_i18n.py                  # Full Arabic (RTL) & English (LTR) localization strings
└── tests/
    ├── test_project.py             # ML pipeline & model service unit tests
    └── test_frontend.py            # UI handler & mocked n8n webhook contract tests
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/[your-username]/labreport_ai_ml.git
cd labreport_ai_ml
pip install -r requirements.txt
```

### 2. Re-Train Models Locally (Recommended on First Run)

Rebuilding the `.joblib` pipelines locally avoids `scikit-learn` / `xgboost` version mismatch warnings across machines:

```bash
python src/05_train_and_evaluate.py
```

### 3. Configure the n8n Webhook (Optional)

By default, the app uses the `N8N_WEBHOOK_URL` environment variable. Set your active webhook endpoint before launching:

**Windows (PowerShell):**
```powershell
$env:N8N_WEBHOOK_URL="https://your-n8n-host/webhook/medical-assistant"
python app.py
```

**Linux / macOS:**
```bash
export N8N_WEBHOOK_URL="https://your-n8n-host/webhook/medical-assistant"
python app.py
```

Open your browser at **`http://127.0.0.1:7860`**.

### 4. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## Deployment (Docker & Hugging Face Spaces)

The included `Dockerfile` is pre-configured for **Hugging Face Spaces (Docker SDK — Free CPU Basic: 2 vCPU, 16 GB RAM)** and sets `PORT=7860`, installs `libgomp1` for XGBoost, and applies UID-1000-compatible permissions.

### Run Locally with Docker

```bash
docker build -t labreport-ai .
docker run -p 7860:7860 \
  -e N8N_WEBHOOK_URL="https://your-n8n-host/webhook/medical-assistant" \
  labreport-ai
```

### Deploy to Hugging Face Spaces

1. Create a new Space on [Hugging Face Spaces](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fspaces) and select **Docker** as the SDK with **CPU Basic (Free)** hardware.
2. Push this repository to the Space.
3. Add `N8N_WEBHOOK_URL` under **Settings → Variables and secrets**.

---

## Roadmap

- [ ] Integrate **Docling** for automated PDF and image lab-report OCR and table extraction.
- [ ] Add probability calibration (Platt scaling / Isotonic regression) on larger clinical cohorts.
- [ ] Expand disease coverage (Thyroid, Lipid Profile, CBC differential panels).
- [ ] Exportable bilingual patient summary PDF for doctor visits.

---

## Team & Acknowledgments

- **Contributors:** `[Add Team Member Names & GitHub Profiles]`
- **Institution:** Faculty of Computers and Information, Mansoura University
- **License:** `[MIT License / Academic Use]`
