# LabReport AI — Deployment & Teammate Integration Guide

## 1. Run Locally
```bash
python3 -m pip install -r requirements.txt
python3 app.py
```
Open `http://127.0.0.1:7860` in your browser.

To run all automated tests:
```bash
python3 -m unittest discover -s tests -v
```

---

## 2. Deploy Free on Railway (30-Day $5 Trial, No Credit Card)
1. Push this folder (`labreport_ai_ml`) to a GitHub repository.
2. Go to [railway.com](https://railway.com) and sign in with GitHub (new accounts start with a 30-day $5 trial credit, no card required).
3. Click **New Project -> Deploy from GitHub Repo** and select your repository.
4. Railway automatically detects `Dockerfile` and `railway.json`, installs dependencies, binds `0.0.0.0:$PORT`, and starts `app.py`.
5. Open **Settings -> Networking -> Generate Domain** to get your live public URL.

> **RAM Tip:** The 4 XGBoost models + Gradio UI run comfortably within Railway's trial limits (1 GB RAM). If your teammate later adds heavy local models (Docling + local embedding models), consider hosting Docling/RAG as a separate API or checking container memory limits.

---

## 3. Plugging In Your Teammate's Docling & RAG Agent (Zero UI Changes Needed)
`src/pipeline_adapter.py` automatically detects **either** a local Python module or a remote HTTP API:

### Option A — Local Python Modules (Same Repo)
Have your teammate add:
1. `src/docling_extractor.py` with:
   ```python
   def extract_lab_report(file_path: str) -> dict:
       return {
           "detected_disease": "diabetes",  # anemia | diabetes | liver | kidney
           "extracted_values": {"HbA1c_level": 6.2, "blood_glucose_level": 140, "age": 43},
       }
   ```
2. `src/rag_agent.py` with:
   ```python
   def explain_prediction(disease: str, prediction: dict, values: dict, lang: str = "ar") -> dict:
       return {
           "summary": "Arabic or English guideline explanation...",
           "citations": [
               {
                   "title": "ADA Standards of Care 2025",
                   "page": "S24",
                   "excerpt": "Relevant guideline excerpt...",
                   "url": "https://diabetesjournals.org/care",
               }
           ],
       }
   ```

### Option B — Separate HTTP API (Environment Variables in Railway)
Set these environment variables in Railway (**Variables** tab):
- `DOCLING_API_URL=https://your-docling-service/extract` (accepts `POST multipart/form-data` with field `file`, returns the same JSON dict above)
- `RAG_API_URL=https://your-rag-service/explain` (accepts `POST application/json` with `{disease, prediction, values, lang}`, returns the same JSON dict above)
