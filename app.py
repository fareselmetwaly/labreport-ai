"""LabReport AI — 3-Step Bilingual (Arabic RTL / English LTR) Clinical Gradio Frontend.

Clean 3-step workflow:
  1. Enter & Review Values (4 disease panels with routing badges & train-only imputation notice)
  2. Model Result (deterministic XGBoost prediction, uncalibrated score meter, used inputs)
  3. Explanation & Sources (SHAP feature importance + live n8n Medical Assistant & follow-up Q&A)
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any

import gradio as gr

from src.model_service import CONFIG, ROOT, predict_record
from src.pipeline_adapter import (
    ask_followup_agent,
    compute_routing_status,
    fetch_rag_explanation,
    get_shap_figure_path,
)
from src.ui_components import (
    CUSTOM_CSS,
    render_agent_chat_header,
    render_agent_chat_history,
    render_explanation_view,
    render_footer_disclaimer,
    render_header,
    render_no_guess_warning,
    render_result_view,
    render_routing_bar,
    render_step2_header,
    render_stepper,
)
from src.ui_i18n import (
    DISEASE_META,
    DISEASE_ORDER,
    UI_TEXT,
    get_field_choices,
    get_field_meta,
)

MANUAL_INPUTS = ROOT / "manual_inputs"

DISEASE_FIELDS: dict[str, list[str]] = {
    "anemia": ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"],
    "diabetes": [
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "smoking_history",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level",
    ],
    "liver": [
        "Age",
        "Gender",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Protiens",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
    ],
    "kidney": CONFIG["kidney"]["features"],
}


def _load_defaults(disease: str) -> dict[str, Any]:
    path = MANUAL_INPUTS / f"{disease}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _format_result(disease: str, record: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Run prediction and return formatted Arabic markdown summary + structured dict.

    Preserved for automated tests and CLI/programmatic callers.
    """
    try:
        result = predict_record(disease, record)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        return f"### تعذّر إكمال التوقع\n\n{exc}\n\nراجع القيم والحقول ثم حاول مرة أخرى.", None
    except Exception:
        return (
            "### تعذّر إكمال التوقع\n\n"
            "حدث خطأ غير متوقع أثناء تشغيل النموذج. راجع ملفات المشروع أو تواصل مع مسؤول التطبيق.",
            None,
        )

    score = result["positive_class_score"]
    message = [
        "### نتيجة تجريبية",
        f"**النموذج:** {CONFIG[disease]['title_ar']} — XGBoost",
        f"**توقع الموديل:** {result['predicted_label_ar']}",
        f"**درجة الموديل للفئة الإيجابية في Dataset:** {score:.3f} — ليست احتمالًا طبيًا معايرًا.",
        "",
        "> هذا تصنيف أكاديمي مبني على أنماط بيانات التدريب. لا يثبت تشخيصًا ولا يُستخدم لاتخاذ قرار علاجي.",
    ]
    if result["imputed_fields"]:
        message.extend(
            [
                "",
                "**تنبيه: حقول كانت فارغة وعُوّضت من بيانات التدريب:** "
                + ", ".join(result["imputed_fields"])
                + ".",
                "وجود قيم معوّضة قد يجعل النتيجة أقل موثوقية؛ أعد إدخال القيم إن توفرت.",
            ]
        )
    if result["outside_training_range_fields"]:
        message.extend(
            [
                "",
                "**تنبيه: قيم خارج النطاق الذي ظهر في التدريب:** "
                + ", ".join(result["outside_training_range_fields"])
                + ".",
                "هذا لا يعني أنها مستحيلة طبيًا، لكنه يعني أن الموديل لم يرَ قيمًا كهذه في بيانات تدريبه.",
            ]
        )
    return "\n".join(message), result


def _bilingual_field_label(disease: str, column: str) -> str:
    """Concise bilingual clinical label (Arabic + English biomarker + unit) for instant language toggling."""
    meta = get_field_meta(disease, column)
    ar = meta.get("ar", column)
    en = meta.get("en", column)
    unit = meta.get("unit", "")
    base = ar if en.lower() in ar.lower() else f"{ar} — {en}"
    return f"{base} ({unit})" if unit else base


def _component_for(disease: str, column: str, default: Any):
    choices = get_field_choices(disease, column)
    label = _bilingual_field_label(disease, column)

    if choices is not None:
        return gr.Dropdown(
            choices=choices,
            value=default,
            label=label,
            allow_custom_value=False,
        )

    return gr.Number(
        value=default,
        label=label,
        precision=3,
    )


def _step_visibility(step: int):
    return (
        gr.update(visible=(step == 1)),
        gr.update(visible=(step == 2)),
        gr.update(visible=(step == 3)),
    )


def build_app() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "IBM Plex Sans", "sans-serif"],
    )

    with gr.Blocks(
        title="LabReport AI | مساعد فهم التحاليل",
        theme=theme,
        css=CUSTOM_CSS,
    ) as demo:
        # Shared 3-step wizard state
        lang_state = gr.State("ar")
        step_state = gr.State(1)
        disease_state = gr.State("diabetes")
        result_state = gr.State(None)
        values_state = gr.State(None)
        error_state = gr.State(None)
        session_id_state = gr.State(lambda: f"patient_{uuid.uuid4().hex[:8]}")
        rag_state = gr.State(None)
        chat_history_state = gr.State([])

        # Unified Top Navbar Bar (Brand + Badge + Compact Language Toggle)
        with gr.Row(elem_classes=["lr-navbar-row"]):
            with gr.Column(scale=10):
                header_html = gr.HTML(render_header("ar"))
            with gr.Column(scale=0, min_width=110, elem_classes=["lr-lang-col"]):
                lang_btn = gr.Button(
                    f"🌐 {UI_TEXT['ar']['lang_toggle']}",
                    elem_classes=["lr-lang-btn"],
                    size="sm",
                )

        # 3-Step Progress Stepper
        stepper_html = gr.HTML(render_stepper(1, "ar"))

        # ================================================================
        # STEP 1: Enter & Review Values (4 Disease Tabs)
        # ================================================================
        with gr.Column(visible=True, elem_classes=["lr-panel-card"]) as step1_col:
            step1_head_html = gr.HTML(render_step2_header("ar"))

            disease_components: dict[str, list[Any]] = {}
            routing_bars: dict[str, gr.HTML] = {}
            submit_buttons: dict[str, gr.Button] = {}
            reset_buttons: dict[str, gr.Button] = {}
            warning_banners: list[gr.HTML] = []

            with gr.Tabs(selected="diabetes"):
                for disease in DISEASE_ORDER:
                    defaults = _load_defaults(disease)
                    columns = DISEASE_FIELDS[disease]
                    tab_label = DISEASE_META[disease]["tab_ar"]

                    with gr.Tab(tab_label, id=disease):
                        comps = []
                        for start in range(0, len(columns), 2):
                            with gr.Row():
                                for column in columns[start : start + 2]:
                                    comps.append(
                                        _component_for(disease, column, defaults.get(column))
                                    )
                        disease_components[disease] = comps

                        initial_routing = compute_routing_status(disease, defaults)
                        rbar = gr.HTML(render_routing_bar(disease, initial_routing, "ar"))
                        routing_bars[disease] = rbar

                        wb = gr.HTML(render_no_guess_warning("ar"))
                        warning_banners.append(wb)

                        with gr.Row():
                            b_reset = gr.Button(
                                UI_TEXT["ar"]["btn_reset"],
                                elem_classes=["lr-btn-outline"],
                                scale=1,
                            )
                            b_run = gr.Button(
                                UI_TEXT["ar"]["btn_run_model"],
                                elem_classes=["lr-btn-navy"],
                                scale=2,
                            )
                        reset_buttons[disease] = b_reset
                        submit_buttons[disease] = b_run

        # ================================================================
        # STEP 2: Model Result
        # ================================================================
        with gr.Column(visible=False) as step2_col:
            result_html = gr.HTML(render_result_view(None, None, None, None, "ar"))

            with gr.Row():
                btn_edit_values = gr.Button(
                    UI_TEXT["ar"]["btn_edit_values"],
                    elem_classes=["lr-btn-outline"],
                    scale=1,
                )
                btn_new_from_2 = gr.Button(
                    UI_TEXT["ar"]["btn_new_analysis"],
                    elem_classes=["lr-btn-outline"],
                    scale=1,
                )
                btn_to_step3 = gr.Button(
                    UI_TEXT["ar"]["btn_view_explanation"],
                    elem_classes=["lr-btn-navy"],
                    scale=2,
                )

            with gr.Accordion(UI_TEXT["ar"]["raw_json_accordion"], open=False):
                structured_json = gr.JSON(label="JSON")

        # ================================================================
        # STEP 3: Explanation & Sources (SHAP + n8n Medical Assistant)
        # ================================================================
        with gr.Column(visible=False) as step3_col:
            explanation_html = gr.HTML(render_explanation_view(None, None, None, "ar"))
            with gr.Column(elem_classes=["lr-panel-card"]):
                agent_chat_head_html = gr.HTML(render_agent_chat_header("ar"))
                agent_chat_html = gr.HTML(render_agent_chat_history([], "ar"))
                with gr.Row():
                    agent_query_box = gr.Textbox(
                        placeholder=UI_TEXT["ar"]["agent_chat_placeholder"],
                        show_label=False,
                        lines=2,
                        scale=4,
                    )
                    btn_ask_agent = gr.Button(
                        UI_TEXT["ar"]["agent_chat_send"],
                        elem_classes=["lr-btn-teal"],
                        scale=1,
                    )
            with gr.Column(elem_classes=["lr-panel-card"]):
                shap_image = gr.Image(
                    label=UI_TEXT["ar"]["shap_chart_label"],
                    interactive=False,
                    show_download_button=True,
                )
            with gr.Row():
                btn_back_to_2 = gr.Button(
                    UI_TEXT["ar"]["btn_back_result"],
                    elem_classes=["lr-btn-outline"],
                    scale=1,
                )
                btn_new_from_3 = gr.Button(
                    UI_TEXT["ar"]["btn_new_analysis"],
                    elem_classes=["lr-btn-navy"],
                    scale=1,
                )

        footer_html = gr.HTML(render_footer_disclaimer("ar"))

        # ================================================================
        # Event Handlers
        # ================================================================
        def _new_analysis(lang: str):
            v1, v2, v3 = _step_visibility(1)
            new_sid = f"patient_{uuid.uuid4().hex[:8]}"
            return (
                1,
                new_sid,
                None,
                [],
                render_agent_chat_history([], lang),
                render_stepper(1, lang),
                v1,
                v2,
                v3,
            )

        def _edit_values(lang: str):
            v1, v2, v3 = _step_visibility(1)
            return (1, render_stepper(1, lang), v1, v2, v3)

        def _back_to_step2(lang: str):
            v1, v2, v3 = _step_visibility(2)
            return (2, render_stepper(2, lang), v1, v2, v3)

        # Wire each disease tab's Run and Reset buttons
        for disease in DISEASE_ORDER:
            columns = DISEASE_FIELDS[disease]
            comps = disease_components[disease]

            def _make_run_handler(d_key: str, cols: list[str]):
                def _run(lang: str, *raw_values):
                    record = dict(zip(cols, raw_values))
                    try:
                        result = predict_record(d_key, record)
                        err = None
                    except (ValueError, FileNotFoundError, RuntimeError) as exc:
                        result = None
                        err = str(exc)
                    except Exception:
                        result = None
                        err = (
                            "حدث خطأ غير متوقع أثناء تشغيل النموذج."
                            if lang == "ar"
                            else "An unexpected error occurred while running the model."
                        )

                    routing = compute_routing_status(d_key, record)
                    rbar_html = render_routing_bar(d_key, routing, lang)
                    res_html = render_result_view(d_key, result, record, err, lang)
                    v1, v2, v3 = _step_visibility(2)
                    return (
                        2,
                        d_key,
                        result,
                        record,
                        err,
                        rbar_html,
                        render_stepper(2, lang),
                        res_html,
                        result,
                        v1,
                        v2,
                        v3,
                    )

                return _run

            def _make_reset_handler(d_key: str, cols: list[str]):
                defaults = _load_defaults(d_key)

                def _reset(lang: str):
                    routing = compute_routing_status(d_key, defaults)
                    return [defaults.get(c) for c in cols] + [
                        render_routing_bar(d_key, routing, lang)
                    ]

                return _reset

            submit_buttons[disease].click(
                _make_run_handler(disease, columns),
                inputs=[lang_state, *comps],
                outputs=[
                    step_state,
                    disease_state,
                    result_state,
                    values_state,
                    error_state,
                    routing_bars[disease],
                    stepper_html,
                    result_html,
                    structured_json,
                    step1_col,
                    step2_col,
                    step3_col,
                ],
            )

            reset_buttons[disease].click(
                _make_reset_handler(disease, columns),
                inputs=[lang_state],
                outputs=[*comps, routing_bars[disease]],
            )

        # Step 2 -> Step 3 (Explanation & Sources + n8n Agent)
        def _go_to_step3(
            disease: str,
            result: dict | None,
            values: dict | None,
            lang: str,
            session_id: str,
        ):
            sid = session_id or f"patient_{uuid.uuid4().hex[:8]}"
            rag_payload = (
                fetch_rag_explanation(
                    disease,
                    result,
                    values or {},
                    lang=lang,
                    session_id=sid,
                )
                if (disease and result)
                else None
            )
            exp_html = render_explanation_view(disease, result, rag_payload, lang)
            chart_path = get_shap_figure_path(disease) if (disease and result) else None
            v1, v2, v3 = _step_visibility(3)
            return (
                3,
                rag_payload,
                render_stepper(3, lang),
                exp_html,
                chart_path,
                v1,
                v2,
                v3,
            )

        def _handle_followup_question(
            query: str,
            history: list[dict[str, Any]] | None,
            disease: str,
            session_id: str,
            lang: str,
        ):
            current_history = list(history or [])
            sid = session_id or f"patient_{uuid.uuid4().hex[:8]}"
            reply = ask_followup_agent(
                query=query,
                session_id=sid,
                disease=disease or "",
                lang=lang,
            )
            if str(query or "").strip():
                current_history.append(
                    {
                        "query": str(query).strip(),
                        "ok": reply["ok"],
                        "specialist": reply["specialist"],
                        "answer": reply["answer"],
                        "error": reply["error"],
                    }
                )
            return (
                "",
                current_history,
                render_agent_chat_history(current_history, lang),
            )

        btn_to_step3.click(
            _go_to_step3,
            inputs=[disease_state, result_state, values_state, lang_state, session_id_state],
            outputs=[
                step_state,
                rag_state,
                stepper_html,
                explanation_html,
                shap_image,
                step1_col,
                step2_col,
                step3_col,
            ],
        )

        btn_ask_agent.click(
            _handle_followup_question,
            inputs=[agent_query_box, chat_history_state, disease_state, session_id_state, lang_state],
            outputs=[agent_query_box, chat_history_state, agent_chat_html],
        )
        agent_query_box.submit(
            _handle_followup_question,
            inputs=[agent_query_box, chat_history_state, disease_state, session_id_state, lang_state],
            outputs=[agent_query_box, chat_history_state, agent_chat_html],
        )

        btn_edit_values.click(
            _edit_values,
            inputs=[lang_state],
            outputs=[step_state, stepper_html, step1_col, step2_col, step3_col],
        )

        new_analysis_outputs = [
            step_state,
            session_id_state,
            rag_state,
            chat_history_state,
            agent_chat_html,
            stepper_html,
            step1_col,
            step2_col,
            step3_col,
        ]
        btn_new_from_2.click(
            _new_analysis,
            inputs=[lang_state],
            outputs=new_analysis_outputs,
        )
        btn_new_from_3.click(
            _new_analysis,
            inputs=[lang_state],
            outputs=new_analysis_outputs,
        )

        btn_back_to_2.click(
            _back_to_step2,
            inputs=[lang_state],
            outputs=[step_state, stepper_html, step1_col, step2_col, step3_col],
        )

        # ================================================================
        # Fast Bilingual (Arabic RTL <-> English LTR) Toggle
        # ================================================================
        def _toggle_language(
            curr_lang: str,
            curr_step: int,
            curr_disease: str,
            curr_result: dict | None,
            curr_values: dict | None,
            curr_error: str | None,
            curr_rag: dict | None,
            curr_chat: list[dict[str, Any]] | None,
        ):
            new_lang = "en" if curr_lang == "ar" else "ar"
            t = UI_TEXT[new_lang]

            updates: list[Any] = [
                new_lang,
                render_header(new_lang),
                gr.update(value=f"🌐 {t['lang_toggle']}"),
                render_stepper(curr_step, new_lang),
                render_step2_header(new_lang),
                render_result_view(curr_disease, curr_result, curr_values, curr_error, new_lang),
                gr.update(value=t["btn_edit_values"]),
                gr.update(value=t["btn_new_analysis"]),
                gr.update(value=t["btn_view_explanation"]),
                render_explanation_view(curr_disease, curr_result, curr_rag, new_lang),
                render_agent_chat_header(new_lang),
                render_agent_chat_history(curr_chat, new_lang),
                gr.update(placeholder=t["agent_chat_placeholder"]),
                gr.update(value=t["agent_chat_send"]),
                gr.update(label=t["shap_chart_label"]),
                gr.update(value=t["btn_back_result"]),
                gr.update(value=t["btn_new_analysis"]),
                render_footer_disclaimer(new_lang),
            ]

            for d_key in DISEASE_ORDER:
                defaults = _load_defaults(d_key)
                routing = compute_routing_status(d_key, defaults)
                updates.append(render_routing_bar(d_key, routing, new_lang))
                updates.append(gr.update(value=t["btn_reset"]))
                updates.append(gr.update(value=t["btn_run_model"]))

            for _ in warning_banners:
                updates.append(render_no_guess_warning(new_lang))

            return tuple(updates)

        lang_outputs: list[Any] = [
            lang_state,
            header_html,
            lang_btn,
            stepper_html,
            step1_head_html,
            result_html,
            btn_edit_values,
            btn_new_from_2,
            btn_to_step3,
            explanation_html,
            agent_chat_head_html,
            agent_chat_html,
            agent_query_box,
            btn_ask_agent,
            shap_image,
            btn_back_to_2,
            btn_new_from_3,
            footer_html,
        ]
        for d_key in DISEASE_ORDER:
            lang_outputs.extend(
                [
                    routing_bars[d_key],
                    reset_buttons[d_key],
                    submit_buttons[d_key],
                ]
            )
        lang_outputs.extend(warning_banners)

        lang_btn.click(
            _toggle_language,
            inputs=[
                lang_state,
                step_state,
                disease_state,
                result_state,
                values_state,
                error_state,
                rag_state,
                chat_history_state,
            ],
            outputs=lang_outputs,
            show_progress="hidden",
        )

    return demo


demo = build_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    server_name = os.getenv(
        "GRADIO_SERVER_NAME",
        "0.0.0.0" if "PORT" in os.environ else "127.0.0.1",
    )
    demo.launch(
        server_name=server_name,
        server_port=port,
        show_error=False,
        allowed_paths=[str(ROOT / "reports" / "figures")],
    )
