"""n8n Medical Assistant Agent client matching the team's webhook API contract.

Contract:
    POST https://n8napp.share.zrok.io/webhook/medical-assistant
    JSON body:
        {
            "query": "...",
            "session_id": "patient_101",
            "predicted_disease": "liver" | "kidney" | "diabetes" | "anaemia" | ""
        }
    JSON response:
        {
            "specialist": "...",
            "answer": "..."
        }
"""
from __future__ import annotations

import os
import uuid
from typing import Any

import requests

DEFAULT_N8N_WEBHOOK_URL = "https://n8napp.share.zrok.io/webhook/medical-assistant"
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", DEFAULT_N8N_WEBHOOK_URL).strip() or DEFAULT_N8N_WEBHOOK_URL

# Maps internal ML disease keys to the exact values expected by the n8n Orchestrator.
DISEASE_TO_AGENT_MAP: dict[str, str] = {
    "anemia": "anaemia",
    "anaemia": "anaemia",
    "diabetes": "diabetes",
    "liver": "liver",
    "kidney": "kidney",
    "": "",
}


def normalize_agent_disease(disease: str | None) -> str:
    """Map internal ML disease names to the n8n contract ('anemia' -> 'anaemia')."""
    if not disease:
        return ""
    key = str(disease).strip().lower()
    return DISEASE_TO_AGENT_MAP.get(key, "")


def _extract_agent_fields(raw_data: Any) -> dict[str, Any]:
    """Normalize dict or single-item list responses from n8n webhooks."""
    if isinstance(raw_data, list):
        item = raw_data[0] if raw_data and isinstance(raw_data[0], dict) else {}
    elif isinstance(raw_data, dict):
        item = raw_data
    else:
        item = {"answer": str(raw_data)}

    specialist = str(
        item.get("specialist")
        or item.get("agent")
        or item.get("role")
        or "Medical Assistant"
    ).strip()
    answer = str(
        item.get("answer")
        or item.get("output")
        or item.get("response")
        or item.get("summary")
        or ""
    ).strip()
    citations = item.get("citations") if isinstance(item.get("citations"), list) else []

    return {
        "specialist": specialist,
        "answer": answer,
        "citations": citations,
        "raw": item,
    }


def ask_medical_agent(
    query: str,
    session_id: str,
    predicted_disease: str = "",
    timeout: int = 60,
    webhook_url: str | None = None,
) -> dict[str, Any]:
    """Send a query to the n8n Medical Assistant webhook and return specialist + answer.

    Args:
        query: User or system-generated question about the lab report / condition.
        session_id: Conversation/patient session ID (e.g. 'patient_101').
        predicted_disease: Optional disease key ('liver' | 'kidney' | 'diabetes' | 'anaemia' | '').
            Automatically converts 'anemia' -> 'anaemia'.
        timeout: HTTP timeout in seconds (default 60).
        webhook_url: Optional override URL; defaults to N8N_WEBHOOK_URL env var.
    """
    target_url = (
        webhook_url
        or os.getenv("N8N_WEBHOOK_URL", DEFAULT_N8N_WEBHOOK_URL).strip()
        or DEFAULT_N8N_WEBHOOK_URL
    )
    payload = {
        "query": str(query).strip(),
        "session_id": str(session_id).strip() or f"patient_{uuid.uuid4().hex[:8]}",
        "predicted_disease": normalize_agent_disease(predicted_disease),
    }

    response = requests.post(target_url, json=payload, timeout=timeout)
    response.raise_for_status()
    return _extract_agent_fields(response.json())


def build_prediction_query(
    disease: str,
    prediction: dict[str, Any],
    values: dict[str, Any],
    lang: str = "ar",
) -> str:
    """Build a structured, concise query summarizing the ML output and lab values."""
    pred_class = prediction.get("predicted_class", "")
    score = prediction.get("positive_class_score", "")
    label_ar = prediction.get("predicted_label_ar", "")
    imputed = prediction.get("imputed_fields") or []
    out_of_range = prediction.get("outside_training_range_fields") or []

    non_empty_pairs = [
        f"{k}={v}"
        for k, v in (values or {}).items()
        if v is not None and not (isinstance(v, str) and not v.strip())
    ]
    values_text = ", ".join(non_empty_pairs) if non_empty_pairs else "none"

    if lang == "en":
        parts = [
            f"A machine learning screening model ({disease}) produced class={pred_class} "
            f"(positive score={score}).",
            f"Lab values entered: {values_text}.",
        ]
        if imputed:
            parts.append(f"Imputed missing fields: {', '.join(imputed)}.")
        if out_of_range:
            parts.append(f"Fields outside training range: {', '.join(out_of_range)}.")
        parts.append(
            "Please explain what these lab markers mean in simple educational terms, "
            "key clinical guideline takeaways, and what follow-up questions to discuss with a doctor."
        )
        return " ".join(parts)

    parts = [
        f"نموذج تعلم الآلة ({disease}) أعطى تصنيف: {label_ar} "
        f"(الفئة={pred_class}، درجة الفئة الإيجابية={score}).",
        f"قيم التحاليل المدخلة: {values_text}.",
    ]
    if imputed:
        parts.append(f"حقول فارغة تم تعويضها إحصائيًا: {', '.join(imputed)}.")
    if out_of_range:
        parts.append(f"قيم خارج نطاق التدريب: {', '.join(out_of_range)}.")
    parts.append(
        "اشرح لي ببساطة معنى هذه المؤشرات بناءً على الإرشادات الطبية، "
        "وما هي الخطوات أو الأسئلة المناسبة لمناقشتها مع الطبيب المختص."
    )
    return " ".join(parts)


def explain_prediction(
    disease: str,
    prediction: dict[str, Any],
    values: dict[str, Any],
    lang: str = "ar",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Integration hook called by pipeline_adapter.fetch_rag_explanation()."""
    sid = session_id or f"patient_{uuid.uuid4().hex[:8]}"
    query = build_prediction_query(disease, prediction, values, lang=lang)
    agent_res = ask_medical_agent(
        query=query,
        session_id=sid,
        predicted_disease=disease,
    )
    return {
        "specialist": agent_res["specialist"],
        "summary": agent_res["answer"],
        "citations": agent_res["citations"],
        "session_id": sid,
        "predicted_disease_sent": normalize_agent_disease(disease),
    }
