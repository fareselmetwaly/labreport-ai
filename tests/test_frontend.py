"""Automated tests for the 4-step bilingual frontend components, pipeline adapter, and n8n agent."""
from __future__ import annotations

import json
import py_compile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.pipeline_adapter import (
    ask_followup_agent,
    compute_routing_status,
    extract_lab_report,
    fetch_rag_explanation,
    get_shap_figure_path,
    load_model_metrics,
    load_shap_top_features,
)
from src.rag_agent import ask_medical_agent, normalize_agent_disease
from src.ui_components import (
    render_agent_chat_header,
    render_agent_chat_history,
    render_explanation_view,
    render_footer_disclaimer,
    render_header,
    render_result_view,
    render_routing_bar,
    render_stepper,
)
from src.ui_i18n import DISEASE_ORDER, get_field_choices, get_field_label

ROOT = Path(__file__).resolve().parents[1]


class FrontendModuleTests(unittest.TestCase):
    def test_app_and_frontend_modules_compile_cleanly(self):
        for rel_path in [
            "app.py",
            "src/ui_i18n.py",
            "src/pipeline_adapter.py",
            "src/rag_agent.py",
            "src/ui_components.py",
        ]:
            with self.subTest(file=rel_path):
                py_compile.compile(str(ROOT / rel_path), doraise=True)

    def test_gender_choices_do_not_collide_between_anemia_and_liver(self):
        self.assertEqual(get_field_choices("anemia", "Gender"), [0, 1])
        self.assertEqual(get_field_choices("liver", "Gender"), ["Female", "Male"])
        self.assertNotEqual(
            get_field_label("anemia", "Gender", "ar"),
            get_field_label("liver", "Gender", "ar"),
        )

    def test_shap_and_metrics_load_for_all_four_diseases(self):
        for disease in DISEASE_ORDER:
            with self.subTest(disease=disease):
                shap_items = load_shap_top_features(disease)
                self.assertGreater(len(shap_items), 0)
                metrics = load_model_metrics(disease)
                self.assertIsNotNone(metrics)
                self.assertIn("roc_auc", metrics)
                fig_path = get_shap_figure_path(disease)
                self.assertIsNotNone(fig_path)
                self.assertTrue(Path(fig_path).is_file())

    def test_docling_fallback_is_honest_and_does_not_fabricate_values(self):
        res = extract_lab_report("sample_report.pdf", lang="ar")
        self.assertFalse(res["connected"])
        self.assertEqual(res["extracted_values"], {})
        self.assertIn("sample_report.pdf", res["message_ar"])

    def test_n8n_agent_contract_payload_and_anemia_mapping(self):
        self.assertEqual(normalize_agent_disease("anemia"), "anaemia")
        self.assertEqual(normalize_agent_disease("liver"), "liver")
        self.assertEqual(normalize_agent_disease("kidney"), "kidney")
        self.assertEqual(normalize_agent_disease("diabetes"), "diabetes")
        self.assertEqual(normalize_agent_disease(""), "")

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "specialist": "Hematology Specialist",
            "answer": "يرجى مراجعة طبيب أمراض الدم لفحص الهيموغلوبين ومخزون الحديد.",
        }
        mock_resp.raise_for_status.return_value = None

        with patch("src.rag_agent.requests.post", return_value=mock_resp) as mock_post:
            res = ask_medical_agent(
                query="ما معنى نقص الهيموغلوبين؟",
                session_id="patient_101",
                predicted_disease="anemia",
            )
            self.assertEqual(res["specialist"], "Hematology Specialist")
            self.assertIn("الهيموغلوبين", res["answer"])
            _, kwargs = mock_post.call_args
            self.assertEqual(
                kwargs["json"],
                {
                    "query": "ما معنى نقص الهيموغلوبين؟",
                    "session_id": "patient_101",
                    "predicted_disease": "anaemia",
                },
            )
            self.assertEqual(kwargs["timeout"], 60)

    def test_followup_agent_handles_success_and_empty_query(self):
        empty_res = ask_followup_agent("   ", "patient_101", "liver", lang="ar")
        self.assertFalse(empty_res["ok"])
        self.assertTrue(empty_res["error"])

        mock_resp = MagicMock()
        mock_resp.json.return_value = [
            {"specialist": "Hepatology Agent", "answer": "متابعة إنزيمات الكبد مع الطبيب."}
        ]
        mock_resp.raise_for_status.return_value = None

        with patch("src.rag_agent.requests.post", return_value=mock_resp):
            res = ask_followup_agent("إيه بروتوكول المتابعة؟", "patient_101", "liver", lang="ar")
            self.assertTrue(res["ok"])
            self.assertEqual(res["specialist"], "Hepatology Agent")
            self.assertIn("إنزيمات الكبد", res["answer"])

    def test_routing_status_and_bilingual_html_renderers(self):
        defaults = json.loads((ROOT / "manual_inputs" / "diabetes.json").read_text(encoding="utf-8"))
        routing = compute_routing_status("diabetes", defaults)
        self.assertTrue(routing["diabetes"]["ready"])
        self.assertFalse(routing["kidney"]["ready"])

        sample_result = {
            "predicted_class": 1,
            "predicted_label_ar": "مصنف كسكري حسب وسم البيانات (diabetes=1)",
            "positive_class_score": 0.72,
            "imputed_fields": [],
            "outside_training_range_fields": [],
        }

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "specialist": "Endocrinology Agent",
            "answer": "HbA1c reflects average blood glucose over 2-3 months.",
        }
        mock_resp.raise_for_status.return_value = None

        with patch("src.rag_agent.requests.post", return_value=mock_resp):
            for lang, expected_dir in [("ar", "lr-shell-rtl"), ("en", "lr-shell-ltr")]:
                with self.subTest(lang=lang):
                    self.assertIn(expected_dir, render_header(lang))
                    self.assertIn(expected_dir, render_stepper(2, lang))
                    self.assertIn(expected_dir, render_routing_bar("diabetes", routing, lang))
                    result_html = render_result_view("diabetes", sample_result, defaults, None, lang)
                    self.assertIn("0.720", result_html)
                    rag = fetch_rag_explanation(
                        "diabetes",
                        sample_result,
                        defaults,
                        lang=lang,
                        session_id="patient_test",
                    )
                    self.assertTrue(rag["rag_connected"])
                    self.assertEqual(rag["specialist"], "Endocrinology Agent")
                    exp_html = render_explanation_view("diabetes", sample_result, rag, lang)
                    self.assertIn("HbA1c", exp_html)
                    self.assertIn("Endocrinology Agent", exp_html)
                    self.assertIn(expected_dir, render_agent_chat_header(lang))
                    chat_html = render_agent_chat_history(
                        [{"query": "Test?", "ok": True, "specialist": "Endocrinology Agent", "answer": "Reply"}],
                        lang,
                    )
                    self.assertIn("Endocrinology Agent", chat_html)
                    self.assertIn(expected_dir, render_footer_disclaimer(lang))


if __name__ == "__main__":
    unittest.main(verbosity=2)
