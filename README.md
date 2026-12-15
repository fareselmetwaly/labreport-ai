# LabReport AI — Multi-Disease Clinical Screening & Agentic RAG System

## Overview & Abstract

**LabReport AI** is an end-to-end academic machine learning and clinical decision-support prototype designed to help patients and clinicians interpret structured laboratory test results across **four major chronic conditions**: **Anemia, Diabetes, Liver Disease, and Chronic Kidney Disease (CKD)**.

The system bridges **deterministic tabular machine learning** with **explainable, guideline-grounded agentic AI** inside a bilingual (**Arabic RTL / English LTR**) three-step clinical workflow:
1. **Structured Screening (`XGBoost`):** Validates lab biomarkers (entered manually or parsed from PDF/image reports) and routes them to four independently trained, leakage-free `XGBoost` classifiers.
2. **Model Transparency (`SHAP`):** Explains which specific biomarkers drove each classification using post-hoc `TreeExplainer` feature attributions.
3. **Grounded Clinical Guidance (`n8n + RAG Agent`):** Sends the model output, lab values, and data-quality flags to an **n8n Multi-Agent Orchestrator**, which routes the case to a disease-specific medical specialist backed by **WHO and ADA clinical guidelines** to provide a plain-language educational summary, source citations, and interactive follow-up Q&A.

> **Academic Disclaimer:** This system is an educational and research prototype trained on public tabular datasets. Model scores represent uncalibrated dataset classifications and do not constitute medical diagnoses or clinical risk probabilities.


- **Project Proposal (PDF):** [View Proposal](docs/Project_Proposal.pdf)
- **Project Presentation (PPTX):** [View Presentation](docs/LabReport_AI_Project_Presentation.pptx)
---

## Problem Statement

Interpreting routine laboratory reports presents three core challenges in real-world healthcare and medical AI applications:

1. **Patient & Triage Comprehension Gap:** Laboratory reports contain dense biochemical abbreviations, units, and reference thresholds (e.g., `HbA1c`, `MCV`, `ALT`, `AST`, `Serum Creatinine`) that are difficult for non-specialists to interpret prior to a physician consultation.
2. **Black-Box ML vs. Unconstrained LLMs:** Traditional tabular classifiers output raw class labels without clinical context, whereas standalone Large Language Models (LLMs) risk hallucinating numerical cutoffs or giving unverified medical advice without deterministic scoring and authoritative citations.
3. **Incomplete Lab Panels & Silent Guessing:** Real-world lab reports frequently omit one or more biomarkers. Naive pipelines either fail on missing inputs or silently impute values without informing the user or the downstream reasoning agent.

### How LabReport AI Solves This
* **No-Guessing Transparency:** Omitted fields are never fabricated; they are imputed using **training-set-only statistics** (median/mode), flagged via binary `<feature>__was_missing` indicators, and explicitly disclosed in the UI and agent prompt.
* **Hybrid Deterministic + Agentic Architecture:** `XGBoost` handles structured numerical classification, `SHAP` provides mathematical feature attribution, and the `n8n` RAG agent grounds explanations in verified **WHO/ADA** manuals with persistent patient `session_id` memory.

---

## System Architecture

    [Lab Report Manual Entry]
                       │
                       ▼
          ┌─────────────────────────┐
          │   Gradio Bilingual UI   │  (Arabic RTL / English LTR · 3-Step Workflow)
          │   app.py / ui_*.py      │
          └────────────┬────────────┘
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
     ┌───────────────┐   ┌───────────────────────┐
     │ Docling OCR   │   │  model_service.py     │  Train-only imputation +
     │ (Optional API)│   │  4x XGBoost Pipelines │  __was_missing flags
     └───────────────┘   └───────────┬───────────┘
                                     │
                       ┌─────────────┴─────────────┐
                       ▼                           ▼
           ┌───────────────────────┐   ┌───────────────────────┐
           │  SHAP Explainability  │   │  n8n RAG Orchestrator │
           │  06_explain_shap.py   │   │  rag_agent.py (POST)  │
           └───────────────────────┘   └───────────┬───────────┘
                                                   │
                                                   ▼
                                       [Specialist Agent (WHO/ADA)]
                                        Grounded Summary & Follow-up Chat

---

## Disease Models & Dataset Specifications

Each disease panel uses a dedicated preprocessing and `XGBoost` pipeline saved at `models/<disease>/xgboost_pipeline.joblib`. Every biomarker is paired with a binary missingness indicator (`<feature>__was_missing`), doubling the feature vector passed to the model.

| Disease Panel | Dataset File | Core Features | Model Inputs | Target Column & Encoding |
| :--- | :--- | :---: | :---: | :--- |
| **Anemia** | `anemia.csv` | 5 (`Gender`, `Hemoglobin`, `MCH`, `MCHC`, `MCV`) | 10 | `Result`: `1` = Anemia, `0` = Normal |
| **Diabetes** | `diabetes_prediction_dataset.csv` | 8 (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`) | 16 | `diabetes`: `1` = Diabetes, `0` = Normal |
| **Liver** | `indian_liver_patient.csv` | 10 (`Age`, `Gender`, `Total_Bilirubin`, `Direct_Bilirubin`, `Alkaline_Phosphotase`, `Alamine_Aminotransferase`, `Aspartate_Aminotransferase`, `Total_Protiens`, `Albumin`, `Albumin_and_Globulin_Ratio`) | 20 | `Dataset`: `1` → `1` (Liver Disease), `2` → `0` (Normal) |
| **Kidney (CKD)** | `kidney_disease.csv` | 24 (`age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`) | 48 | `classification`: `ckd` → `1`, `notckd` → `0` (`id` excluded) |

---

## ML Lifecycle & Leakage-Free Pipeline (`src/`)

1. **`src/01_initial_audit.py` — Read-Only Data Quality Audit**
   Inspects raw CSV files without modification; logs row counts, missing cell distributions, exact duplicates, and identical feature rows with conflicting target labels (`reports/initial_data_audit.csv`).
2. **`src/02_standardize_formats.py` — Deterministic Formatting**
   Trims whitespace, converts blank strings and `?` placeholders to `NaN`, and parses numeric columns stored as text in the kidney dataset (`pcv`, `wc`, `rc`).
3. **`src/03_split_data.py` — Leakage-Safe Train/Test Split (80/20)**
   Splits data *before* any imputation or encoding (`random_state=42`). Uses `StratifiedGroupKFold` (grouped by feature-row hash) on **Anemia, Diabetes, and Liver** so identical feature rows never leak across train and test splits; uses a stratified 80/20 split on **Kidney**.
4. **`src/04_impute_train_only.py` — Train-Only Imputation & Missingness Flags**
   Computes numeric **medians** and categorical **modes** strictly from `train.csv`, transforms both `train` and `test`, and appends `<col>__was_missing` flags so the model distinguishes observed values from imputed ones.
5. **`src/05_train_and_evaluate.py` — Pipeline Training & Evaluation**
   Fits `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")`) + `XGBClassifier` (`n_estimators=150`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.9`, `colsample_bytree=0.9`, `scale_pos_weight` for class imbalance). Evaluates once on the held-out test set against a majority-class baseline (`reports/model_evaluation_metrics.csv`).
6. **`src/06_explain_shap.py` — Post-Hoc SHAP Attribution**
   Computes global feature contributions via `shap.TreeExplainer` on held-out test samples, exporting importance tables and bar charts under `reports/`.
7. **`src/07_demo_heldout_prediction.py` & `src/08_predict_custom_input.py` — CLI Verification**
   CLI scripts for testing individual held-out test rows or custom JSON records from `manual_inputs/<disease>.json`.
8. **`src/09_audit_anemia_label.py` — Target-Dependency Audit**
   Audits deterministic separation between `Gender`/`Hemoglobin` and `Result` in the anemia dataset for scientific transparency.

---

## Application & Agent Integration Modules

- **`app.py` / `src/ui_components.py` / `src/ui_i18n.py`**: 3-step clinical Gradio interface (*1. Enter & Review Values → 2. Model Result → 3. SHAP & RAG Explanation*) supporting Arabic (`RTL`) and English (`LTR`), routing readiness indicators, and out-of-range warnings.
- **`src/model_service.py`**: Real-time inference engine enforcing input validation, numeric range checks, train-only imputation, and `XGBoost` probability scoring.
- **`src/pipeline_adapter.py`**: Adapter connecting the UI with Docling extraction, precomputed SHAP/evaluation metrics, and the RAG client.
- **`src/rag_agent.py`**: HTTP `POST` client communicating with the **n8n Medical Assistant Orchestrator** using the JSON contract below:

    // Request -> POST $N8N_WEBHOOK_URL
    {
      "query": "Structured summary of XGBoost prediction, lab values, and imputed/out-of-range flags",
      "session_id": "patient_101",
      "predicted_disease": "anaemia | diabetes | liver | kidney"
    }

    // Response
    {
      "specialist": "diabetes",
      "answer": "Guideline-grounded explanation with WHO/ADA citations"
    }

---

## Repository Structure

    labreport-ai/
    ├── app.py                        # Gradio web application entry point
    ├── Dockerfile                    # Container setup for Render / Koyeb
    ├── requirements.txt              # Python dependencies
    ├── src/
    │   ├── 01_initial_audit.py       # Raw dataset quality & conflict audit
    │   ├── 02_standardize_formats.py # Safe type & missing-token standardization
    │   ├── 03_split_data.py          # Group-aware 80/20 train/test splitting
    │   ├── 04_impute_train_only.py   # Train-only imputation + __was_missing flags
    │   ├── 05_train_and_evaluate.py  # XGBoost pipeline training & metrics
    │   ├── 06_explain_shap.py        # SHAP feature importance & plots
    │   ├── 07_demo_heldout_prediction.py
    │   ├── 08_predict_custom_input.py
    │   ├── 09_audit_anemia_label.py  # Anemia target-dependency audit
    │   ├── model_service.py          # Live input validation & XGBoost inference
    │   ├── pipeline_adapter.py       # Adapter for Docling, SHAP, metrics & RAG
    │   ├── rag_agent.py              # n8n webhook client & query builder
    │   ├── ui_components.py          # Custom HTML/CSS clinical UI components
    │   └── ui_i18n.py                # Arabic/English translations & field metadata
    ├── models/<disease>/             # Saved xgboost_pipeline.joblib & training_config.json
    ├── reports/                      # Audit CSVs, evaluation metrics & SHAP figures
    └── manual_inputs/                # Sample JSON inputs for CLI testing

---

## Setup & Running

### 1. Install Dependencies

    pip install -r requirements.txt

### 2. Configure Environment Variables
Add these variables to `.env` locally or in your cloud host's **Environment Variables** settings:

| Variable | Required | Description |
| :--- | :---: | :--- |
| `GRADIO_SERVER_NAME` | Yes (Cloud) | Set to `0.0.0.0` for Docker / Render / Koyeb hosting |
| `N8N_WEBHOOK_URL` | Yes | Full n8n webhook URL (`https://<tunnel>/webhook/medical-assistant`) |
| `GOOGLE_API_KEY` | Optional | Gemini API key (if direct LLM/extraction calls are enabled) |
| `DOCLING_API_URL` | Optional | Remote Docling endpoint for automated PDF/image lab parsing |
| `RAG_API_URL` | Optional | Custom REST RAG endpoint override |

### 3. Run the Application

    python app.py

### 4. Re-Run the ML Training & SHAP Pipeline (Optional)

    python src/01_initial_audit.py
    python src/02_standardize_formats.py
    python src/03_split_data.py
    python src/04_impute_train_only.py
    python src/05_train_and_evaluate.py
    python src/06_explain_shap.py

### 5. Deploy via Docker (Render / Koyeb)
Connect the GitHub repository as a **Docker Web Service**, expose the Gradio port (`7860` / `$PORT`), and configure the environment variables above.
