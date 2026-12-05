"""Integration adapter connecting the Gradio UI to Docling extraction, SHAP reports, and RAG.

Supports three seamless modes for teammate integration (no frontend edits needed):
1. Remote HTTP API via environment variables:
   - DOCLING_API_URL (POST multipart file -> JSON with extracted values & detected disease)
   - RAG_API_URL     (POST JSON payload -> JSON with summary & page-level citations)
2. Local Python modules dropped into `src/`:
   - `src/docling_extractor.py` exposing `extract_lab_report(file_path: str) -> dict`
   - `src/rag_agent.py` exposing `explain_prediction(disease: str, prediction: dict, values: dict, lang: str) -> dict`
3. Honest academic fallback when Docling / RAG are not yet wired in, using real
   precomputed SHAP feature-importance tables and evaluation metrics from `reports/`.
"""
from __future__ import annotations

import importlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DISEASE_FEATURE_COUNTS = {
    "anemia": 5,
    "diabetes": 8,
    "liver": 10,
    "kidney": 24,
}


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 25) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_file(url: str, file_path: Path, timeout: int = 45) -> dict[str, Any]:
    boundary = "----LabReportAIBoundary7MA4YWxkTrZu0gW"
    filename = file_path.name
    file_bytes = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_lab_report(file_path: str | None, lang: str = "ar") -> dict[str, Any]:
    """Attempt Docling extraction via API or local module; never fabricate OCR values."""
    if not file_path:
        return {
            "connected": False,
            "status": "no_file",
            "filename": None,
            "detected_disease": None,
            "extracted_values": {},
            "message_ar": "لم يتم رفع ملف. يمكنك المتابعة وإدخال القيم يدويًا في الخطوة التالية.",
            "message_en": "No file uploaded. You can proceed to enter lab values manually in the next step.",
        }

    path = Path(file_path)
    filename = path.name

    # 1. Remote Docling API if configured
    api_url = os.getenv("DOCLING_API_URL", "").strip()
    if api_url:
        try:
            response = _http_post_file(api_url, path)
            return {
                "connected": True,
                "status": "extracted",
                "filename": filename,
                "detected_disease": response.get("detected_disease"),
                "extracted_values": response.get("extracted_values", {}),
                "message_ar": f"تم استخراج القيم من الملف ({filename}) عبر خدمة Docling. راجع القيم قبل التشغيل.",
                "message_en": f"Values extracted from {filename} via Docling service. Review before running.",
            }
        except Exception as exc:
            return {
                "connected": False,
                "status": "api_error",
                "filename": filename,
                "detected_disease": None,
                "extracted_values": {},
                "message_ar": f"تعذّر الاتصال بخدمة Docling ({exc}). يمكنك إدخال القيم يدويًا في الخطوة التالية.",
                "message_en": f"Could not reach Docling API ({exc}). You can enter values manually below.",
            }

    # 2. Local Python module if teammate adds src/docling_extractor.py
    try:
        module = importlib.import_module("src.docling_extractor")
        if hasattr(module, "extract_lab_report"):
            response = module.extract_lab_report(str(path))
            return {
                "connected": True,
                "status": "extracted",
                "filename": filename,
                "detected_disease": response.get("detected_disease"),
                "extracted_values": response.get("extracted_values", {}),
                "message_ar": f"تم استخراج القيم من الملف ({filename}) محليًا عبر Docling. راجعها قبل التأكيد.",
                "message_en": f"Values extracted locally from {filename} via Docling. Review before confirming.",
            }
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        return {
            "connected": False,
            "status": "module_error",
            "filename": filename,
            "detected_disease": None,
            "extracted_values": {},
            "message_ar": f"حدث خطأ في وحدة الاستخراج المحلية ({exc}). انتقل للمراجعة اليدوية.",
            "message_en": f"Local Docling extractor error ({exc}). Please continue with manual review.",
        }

    # 3. Honest fallback (no hallucinated extraction)
    return {
        "connected": False,
        "status": "awaiting_docling",
        "filename": filename,
        "detected_disease": None,
        "extracted_values": {},
        "message_ar": (
            f"تم استلام الملف ({filename}). وحدة استخراج الجداول (Docling) قيد الدمج حاليًا — "
            "لا نقوم بتخمين الأرقام، يرجى مراجعة أو إدخال القيم يدويًا أدناه لتشغيل نموذج XGBoost."
        ),
        "message_en": (
            f"Received file ({filename}). The Docling table-extraction module is currently being integrated — "
            "we do not guess values; please review or enter values manually below to run the live XGBoost model."
        ),
    }


def compute_routing_status(active_disease: str, values: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Return routing readiness status for all 4 disease models."""
    statuses: dict[str, dict[str, Any]] = {}
    for disease, total in DISEASE_FEATURE_COUNTS.items():
        if disease == active_disease:
            if values is None:
                filled = total
            else:
                filled = sum(
                    1
                    for v in values.values()
                    if v is not None and not (isinstance(v, str) and not v.strip())
                )
            ready = filled >= max(1, int(total * 0.5))
            statuses[disease] = {"ready": ready, "filled": filled, "total": total}
        else:
            statuses[disease] = {"ready": False, "filled": 0, "total": total}
    return statuses


def _clean_shap_feature_name(raw_name: str) -> str:
    name = raw_name
    for prefix in ("remainder__", "categorical_one_hot__", "numeric__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name.endswith("__was_missing"):
        return name.replace("__was_missing", " (missing flag)")
    return name.replace("_", " ")


def load_shap_top_features(disease: str, top_n: int = 6) -> list[dict[str, Any]]:
    """Load real global SHAP feature importance values from reports/."""
    csv_path = REPORTS_DIR / f"{disease}_shap_importance.csv"
    if not csv_path.is_file():
        return []

    frame = pd.read_csv(csv_path)
    if frame.empty or "encoded_feature" not in frame.columns:
        return []

    top = frame.head(top_n).copy()
    max_val = float(top["mean_absolute_shap_value"].max()) or 1.0
    items: list[dict[str, Any]] = []
    for row in top.itertuples(index=False):
        val = float(row.mean_absolute_shap_value)
        items.append(
            {
                "raw_feature": str(row.encoded_feature),
                "display_name": _clean_shap_feature_name(str(row.encoded_feature)),
                "shap_value": round(val, 4),
                "pct_of_top": round((val / max_val) * 100, 1),
            }
        )
    return items


def load_model_metrics(disease: str) -> dict[str, float] | None:
    """Load held-out XGBoost evaluation metrics from reports/model_evaluation_metrics.csv."""
    csv_path = REPORTS_DIR / "model_evaluation_metrics.csv"
    if not csv_path.is_file():
        return None
    frame = pd.read_csv(csv_path)
    matched = frame[(frame["dataset"] == disease) & (frame["model"] == "XGBoost")]
    if matched.empty:
        return None
    row = matched.iloc[0]
    return {
        "accuracy": round(float(row["accuracy"]), 3),
        "recall": round(float(row["recall_sensitivity_positive"]), 3),
        "precision": round(float(row["precision_positive"]), 3),
        "roc_auc": round(float(row["roc_auc"]), 3),
        "test_rows": int(row["test_rows"]),
    }


def get_shap_figure_path(disease: str) -> str | None:
    path = FIGURES_DIR / f"{disease}_shap_top_features.png"
    return str(path) if path.is_file() else None


def fetch_rag_explanation(
    disease: str,
    prediction: dict[str, Any],
    values: dict[str, Any],
    lang: str = "ar",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Fetch RAG / n8n agent explanation & citations, enriched with real SHAP and metrics."""
    shap_features = load_shap_top_features(disease)
    metrics = load_model_metrics(disease)
    shap_chart = get_shap_figure_path(disease)

    # 1. Remote custom RAG API if explicitly configured via RAG_API_URL
    rag_url = os.getenv("RAG_API_URL", "").strip()
    if rag_url:
        try:
            response = _http_post_json(
                rag_url,
                {
                    "disease": disease,
                    "prediction": prediction,
                    "values": values,
                    "lang": lang,
                    "session_id": session_id,
                },
            )
            return {
                "rag_connected": True,
                "specialist": response.get("specialist", ""),
                "summary": response.get("summary") or response.get("answer", ""),
                "citations": response.get("citations", []),
                "shap_features": shap_features,
                "metrics": metrics,
                "shap_chart": shap_chart,
            }
        except Exception as exc:
            return {
                "rag_connected": False,
                "error": str(exc),
                "specialist": "",
                "summary": "",
                "citations": [],
                "shap_features": shap_features,
                "metrics": metrics,
                "shap_chart": shap_chart,
            }

    # 2. Local n8n Medical Assistant module (src/rag_agent.py)
    try:
        module = importlib.import_module("src.rag_agent")
        if hasattr(module, "explain_prediction"):
            response = module.explain_prediction(
                disease,
                prediction,
                values,
                lang=lang,
                session_id=session_id,
            )
            return {
                "rag_connected": True,
                "specialist": response.get("specialist", ""),
                "summary": response.get("summary") or response.get("answer", ""),
                "citations": response.get("citations", []),
                "session_id": response.get("session_id", session_id),
                "shap_features": shap_features,
                "metrics": metrics,
                "shap_chart": shap_chart,
            }
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        return {
            "rag_connected": False,
            "error": str(exc),
            "specialist": "",
            "summary": "",
            "citations": [],
            "shap_features": shap_features,
            "metrics": metrics,
            "shap_chart": shap_chart,
        }

    # 3. Default academic state (SHAP + metrics live; RAG slot clearly marked ready)
    return {
        "rag_connected": False,
        "specialist": "",
        "summary": "",
        "citations": [],
        "shap_features": shap_features,
        "metrics": metrics,
        "shap_chart": shap_chart,
    }


def ask_followup_agent(
    query: str,
    session_id: str,
    disease: str = "",
    lang: str = "ar",
) -> dict[str, Any]:
    """Send an interactive follow-up question to the n8n medical assistant agent."""
    cleaned = str(query or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "specialist": "",
            "answer": "",
            "error": (
                "يرجى كتابة سؤالك أولًا قبل الإرسال."
                if lang == "ar"
                else "Please type a question before sending."
            ),
        }
    try:
        module = importlib.import_module("src.rag_agent")
        res = module.ask_medical_agent(
            query=cleaned,
            session_id=session_id,
            predicted_disease=disease,
        )
        return {
            "ok": True,
            "specialist": res.get("specialist", "Medical Assistant"),
            "answer": res.get("answer", ""),
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "specialist": "",
            "answer": "",
            "error": str(exc),
        }
