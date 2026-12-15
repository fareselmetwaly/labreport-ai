"""Clinical-grade HTML/CSS components for the 4-step LabReport AI Gradio frontend."""
from __future__ import annotations

import html
import re
from typing import Any

from src.ui_i18n import (
    DISEASE_META,
    DISEASE_ORDER,
    POSITIVE_LABELS_EN,
    UI_TEXT,
    get_field_meta,
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root, .dark {
  color-scheme: light !important;
  --lr-bg: #f4f7f9;
  --lr-surface: #ffffff;
  --lr-surface-soft: #f8fafc;
  --lr-border: #e2e8f0;
  --lr-border-strong: #cbd5e1;
  --lr-teal: #0f766e;
  --lr-teal-hover: #0d645d;
  --lr-teal-soft: #e6f4f3;
  --lr-teal-border: #99d5cf;
  --lr-navy: #0f2b46;
  --lr-navy-hover: #173c61;
  --lr-ink: #0f172a;
  --lr-muted: #475569;
  --lr-subtle: #64748b;
  --lr-amber-bg: #fffbeb;
  --lr-amber-border: #f59e0b;
  --lr-amber-text: #92400e;
  --lr-danger-bg: #fef2f2;
  --lr-danger-border: #ef4444;
  --lr-danger-text: #991b1b;
  --lr-radius: 14px;
  --lr-shadow: 0 2px 10px rgba(15, 43, 70, 0.05);

  /* Override Gradio dark-mode CSS variables globally so dark browsers stay crisp light */
  --body-background-fill: #f4f7f9 !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f8fafc !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #e2e8f0 !important;
  --block-label-background-fill: #f1f5f9 !important;
  --block-label-text-color: #0f2b46 !important;
  --block-title-text-color: #0f2b46 !important;
  --body-text-color: #0f172a !important;
  --body-text-color-subdued: #475569 !important;
  --input-background-fill: #ffffff !important;
  --input-border-color: #cbd5e1 !important;
  --border-color-primary: #e2e8f0 !important;
  --border-color-accent: #0f766e !important;
  --panel-background-fill: #ffffff !important;
}

html, body, gradio-app, .dark, .gradio-container {
  background-color: #f4f7f9 !important;
  background: #f4f7f9 !important;
  color: #0f172a !important;
  font-family: 'IBM Plex Sans Arabic', 'IBM Plex Sans', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  width: 100% !important;
  max-width: 1040px !important;
  margin: 0 auto !important;
  padding: 20px 24px 44px !important;
  box-sizing: border-box !important;
}

.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
  max-width: 100% !important;
  width: 100% !important;
  background: transparent !important;
}

/* Remove Gradio noisy shadows/borders on layout wrappers */
.gradio-container .block {
  border-color: var(--lr-border) !important;
  box-shadow: none !important;
}

.gradio-container .html-container,
.gradio-container .prose {
  padding: 0 !important;
  background: transparent !important;
}

.gradio-container footer {
  display: none !important;
}

/* Direction wrappers */
.lr-shell-rtl {
  direction: rtl;
  text-align: right;
}

.lr-shell-ltr {
  direction: ltr;
  text-align: left;
}

/* Unified Top Navbar Row */
.lr-navbar-row {
  background: var(--lr-surface) !important;
  border: 1px solid var(--lr-border) !important;
  border-radius: var(--lr-radius) !important;
  padding: 12px 20px !important;
  box-shadow: var(--lr-shadow) !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 12px !important;
  flex-wrap: nowrap !important;
  width: 100% !important;
  box-sizing: border-box !important;
}

.lr-navbar-row > .gr-column,
.lr-navbar-row > div {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-width: 0 !important;
}

.lr-topbar {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: nowrap;
  box-sizing: border-box;
}

.lr-brand-group {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.lr-logo-box {
  width: 40px;
  height: 40px;
  border-radius: 10px;
  background: var(--lr-teal-soft);
  border: 1px solid var(--lr-teal-border);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.lr-brand-title {
  font-size: 19px;
  font-weight: 700;
  color: var(--lr-navy);
  line-height: 1.2;
  margin: 0;
  white-space: nowrap;
}

.lr-brand-sub {
  font-size: 12.5px;
  color: var(--lr-subtle);
  margin: 2px 0 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.lr-badge-proto {
  display: inline-flex;
  align-items: center;
  padding: 4px 12px;
  border-radius: 999px;
  background: var(--lr-teal-soft);
  color: var(--lr-teal);
  font-size: 12px;
  font-weight: 600;
  border: 1px solid var(--lr-teal-border);
  white-space: nowrap;
  flex-shrink: 0;
}

/* Compact, professional language toggle inside the navbar */
.lr-lang-col {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 108px !important;
  max-width: 124px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: flex-end !important;
}

.lr-lang-btn,
.lr-lang-btn button {
  background: #f8fafc !important;
  color: var(--lr-navy) !important;
  border: 1px solid var(--lr-border-strong) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 13px !important;
  height: 36px !important;
  min-height: 36px !important;
  max-height: 36px !important;
  padding: 0 14px !important;
  line-height: 1 !important;
  box-shadow: none !important;
  white-space: nowrap !important;
}

.lr-lang-btn:hover,
.lr-lang-btn button:hover {
  background: var(--lr-teal-soft) !important;
  border-color: var(--lr-teal) !important;
  color: var(--lr-teal) !important;
}

/* 4-Step Progress Stepper */
.lr-stepper {
  width: 100%;
  box-sizing: border-box;
  background: var(--lr-surface);
  border: 1px solid var(--lr-border);
  border-radius: var(--lr-radius);
  padding: 18px 24px;
  margin: 12px 0 4px;
  box-shadow: var(--lr-shadow);
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  position: relative;
  gap: 8px;
}

.lr-step-item {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  position: relative;
  z-index: 2;
}

.lr-step-item:not(:last-child)::after {
  content: '';
  position: absolute;
  top: 17px;
  width: calc(100% - 44px);
  height: 2px;
  background: var(--lr-border-strong);
  z-index: 1;
}

.lr-shell-rtl .lr-step-item:not(:last-child)::after {
  right: calc(50% + 22px);
}

.lr-shell-ltr .lr-step-item:not(:last-child)::after {
  left: calc(50% + 22px);
}

.lr-step-item.is-done:not(:last-child)::after {
  background: var(--lr-teal);
}

.lr-step-circle {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 13.5px;
  font-weight: 700;
  background: #e2e8f0;
  color: var(--lr-muted);
  position: relative;
  z-index: 3;
}

.lr-step-item.is-active .lr-step-circle {
  background: var(--lr-navy);
  color: #ffffff;
  box-shadow: 0 0 0 4px rgba(15, 43, 70, 0.14);
}

.lr-step-item.is-done .lr-step-circle {
  background: var(--lr-teal);
  color: #ffffff;
}

.lr-step-label {
  margin-top: 7px;
  font-size: 13px;
  font-weight: 600;
  color: var(--lr-subtle);
}

.lr-step-item.is-active .lr-step-label {
  color: var(--lr-navy);
  font-weight: 700;
}

.lr-step-item.is-done .lr-step-label {
  color: var(--lr-teal);
}

/* Main Cards */
.lr-card {
  width: 100%;
  box-sizing: border-box;
  background: var(--lr-surface);
  border: 1px solid var(--lr-border);
  border-radius: var(--lr-radius);
  padding: 22px 24px;
  box-shadow: var(--lr-shadow);
}

.lr-panel-card {
  width: 100% !important;
  box-sizing: border-box !important;
  background: var(--lr-surface) !important;
  border: 1px solid var(--lr-border) !important;
  border-radius: var(--lr-radius) !important;
  padding: 24px 26px !important;
  box-shadow: var(--lr-shadow) !important;
}

.lr-section-head {
  margin-bottom: 14px;
}

.lr-section-title {
  font-size: 21px;
  font-weight: 700;
  color: var(--lr-navy);
  margin: 0 0 4px;
}

.lr-section-sub {
  font-size: 14px;
  color: var(--lr-muted);
  margin: 0;
  line-height: 1.6;
}

.lr-center-head {
  text-align: center;
  max-width: 660px;
  margin: 0 auto 16px;
}

/* Light-mode clinical File Upload Dropzone (matches Mockup 1) */
.lr-upload-zone {
  background: #f8fafc !important;
  border: 2px dashed #cbd5e1 !important;
  border-radius: 14px !important;
  padding: 8px !important;
  transition: border-color 0.2s ease, background 0.2s ease;
}

.lr-upload-zone:hover {
  border-color: var(--lr-teal) !important;
  background: #f0fdfa !important;
}

.lr-upload-zone .wrap,
.lr-upload-zone .upload-container,
.lr-upload-zone button[data-testid="file-upload"],
.lr-upload-zone .file-preview {
  background: transparent !important;
  color: var(--lr-navy) !important;
  border: none !important;
}

.lr-upload-zone span,
.lr-upload-zone p,
.lr-upload-zone div,
.lr-upload-zone svg {
  color: var(--lr-navy) !important;
}

.lr-upload-zone label[data-testid="block-label"] {
  background: #ffffff !important;
  color: var(--lr-muted) !important;
  border: 1px solid var(--lr-border) !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 12.5px !important;
}

/* Routing Status Bar (Mockup 2) */
.lr-routing-bar {
  background: #f8fafc;
  border: 1px solid var(--lr-border);
  border-radius: 12px;
  padding: 12px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  margin: 10px 0;
}

.lr-routing-title {
  font-size: 13.5px;
  font-weight: 700;
  color: var(--lr-navy);
}

.lr-routing-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.lr-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 600;
}

.lr-pill-ready {
  background: #e6f4f1;
  color: #0f766e;
  border: 1px solid #99d5cf;
}

.lr-pill-missing {
  background: #fef3c7;
  color: #92400e;
  border: 1px solid #fcd34d;
}

/* Alert & Warning Banners */
.lr-banner-amber {
  background: var(--lr-amber-bg);
  border: 1px solid #fde68a;
  border-inline-start: 4px solid var(--lr-amber-border);
  color: var(--lr-amber-text);
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 13.5px;
  font-weight: 500;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  line-height: 1.55;
  margin: 10px 0;
}

.lr-banner-info {
  background: #f0f9ff;
  border: 1px solid #bae6fd;
  border-inline-start: 4px solid #0284c7;
  color: #0c4a6e;
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 13.5px;
  line-height: 1.55;
  margin: 10px 0;
  display: flex;
  align-items: flex-start;
  gap: 10px;
}

.lr-banner-error {
  background: var(--lr-danger-bg);
  border: 1px solid #fecaca;
  border-inline-start: 4px solid var(--lr-danger-border);
  color: var(--lr-danger-text);
  border-radius: 10px;
  padding: 14px 16px;
  font-size: 14px;
  line-height: 1.6;
}

/* Step 3 Result Grid (Mockup 3) */
.lr-result-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
  gap: 18px;
  margin-top: 8px;
}

@media (max-width: 820px) {
  .lr-result-grid {
    grid-template-columns: 1fr;
  }
  .lr-brand-sub {
    display: none;
  }
  .lr-stepper {
    padding: 14px 10px;
  }
  .lr-step-label {
    font-size: 11.5px;
  }
}

.lr-model-header {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 16px;
}

.lr-model-icon {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  background: var(--lr-teal-soft);
  color: var(--lr-teal);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.lr-class-box {
  background: var(--lr-teal-soft);
  border: 1px solid var(--lr-teal-border);
  border-radius: 12px;
  padding: 18px 20px;
  text-align: center;
  margin-bottom: 14px;
}

.lr-class-box.is-positive {
  background: #fef2f2;
  border-color: #fecaca;
}

.lr-class-main {
  font-size: 22px;
  font-weight: 700;
  color: var(--lr-navy);
  margin: 0 0 6px;
}

.lr-class-box.is-positive .lr-class-main {
  color: #991b1b;
}

.lr-class-sub {
  font-size: 13px;
  color: var(--lr-muted);
  margin: 0;
}

.lr-score-box {
  background: #f8fafc;
  border: 1px solid var(--lr-border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-bottom: 14px;
}

.lr-score-top {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 8px;
}

.lr-score-label {
  font-size: 14px;
  font-weight: 600;
  color: var(--lr-navy);
}

.lr-score-val {
  font-size: 22px;
  font-weight: 700;
  color: var(--lr-navy);
  font-variant-numeric: tabular-nums;
}

.lr-meter-track {
  width: 100%;
  height: 10px;
  border-radius: 999px;
  background: #e2e8f0;
  overflow: hidden;
  margin-bottom: 8px;
}

.lr-meter-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #0f766e, #0f2b46);
}

.lr-meter-fill.is-high {
  background: linear-gradient(90deg, #d97706, #dc2626);
}

.lr-score-note {
  font-size: 12.5px;
  color: var(--lr-subtle);
  margin: 0;
}

/* Used Inputs Chips */
.lr-chip-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
}

.lr-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #f1f5f9;
  border: 1px solid var(--lr-border);
  color: var(--lr-navy);
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 500;
}

.lr-chip strong {
  color: var(--lr-teal);
  font-weight: 700;
}

/* Step 4 SHAP Bars & Citations (Mockup 4) */
.lr-shap-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 14px 0;
}

.lr-shap-row {
  display: grid;
  grid-template-columns: minmax(120px, 1.3fr) minmax(100px, 2fr) 64px;
  align-items: center;
  gap: 12px;
  font-size: 13.5px;
}

.lr-shap-name {
  font-weight: 600;
  color: var(--lr-navy);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.lr-shap-bar-bg {
  height: 10px;
  background: #e2e8f0;
  border-radius: 999px;
  overflow: hidden;
}

.lr-shap-bar-fg {
  height: 100%;
  background: var(--lr-teal);
  border-radius: 999px;
}

.lr-shap-num {
  font-variant-numeric: tabular-nums;
  color: var(--lr-muted);
  font-weight: 600;
  text-align: end;
}

.lr-citation-card {
  background: #f8fafc;
  border: 1px solid var(--lr-border);
  border-radius: 12px;
  padding: 16px 18px;
  margin-top: 12px;
}

.lr-citation-item {
  background: #ffffff;
  border: 1px solid var(--lr-border);
  border-radius: 10px;
  padding: 12px 14px;
  margin-top: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}

.lr-source-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 14px;
  border-radius: 8px;
  border: 1px solid var(--lr-border-strong);
  background: #ffffff;
  color: var(--lr-navy) !important;
  font-size: 13px;
  font-weight: 600;
  text-decoration: none !important;
}

.lr-source-link:hover {
  background: var(--lr-teal-soft);
  border-color: var(--lr-teal);
  color: var(--lr-teal) !important;
}

/* Metrics Strip */
.lr-metrics-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-top: 14px;
}

@media (max-width: 640px) {
  .lr-metrics-strip {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.lr-metric-box {
  background: #f8fafc;
  border: 1px solid var(--lr-border);
  border-radius: 10px;
  padding: 10px 12px;
  text-align: center;
}

.lr-metric-k {
  font-size: 11.5px;
  color: var(--lr-subtle);
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.lr-metric-v {
  font-size: 17px;
  font-weight: 700;
  color: var(--lr-navy);
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}

/* Footer Disclaimer */
.lr-footer-note {
  width: 100%;
  box-sizing: border-box;
  background: var(--lr-surface);
  border: 1px solid var(--lr-border);
  border-radius: 12px;
  padding: 12px 18px;
  text-align: center;
  font-size: 13px;
  color: var(--lr-muted);
  margin-top: 14px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
}

/* Action Buttons & Tabs */
.lr-btn-navy button, button.lr-btn-navy {
  background: var(--lr-navy) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  min-height: 44px !important;
}

.lr-btn-navy button:hover, button.lr-btn-navy:hover {
  background: var(--lr-navy-hover) !important;
}

.lr-btn-teal button, button.lr-btn-teal {
  background: var(--lr-teal) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  min-height: 44px !important;
}

.lr-btn-teal button:hover, button.lr-btn-teal:hover {
  background: var(--lr-teal-hover) !important;
}

.lr-btn-outline button, button.lr-btn-outline {
  background: #ffffff !important;
  color: var(--lr-navy) !important;
  border: 1px solid var(--lr-border-strong) !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  min-height: 44px !important;
}

.lr-btn-outline button:hover, button.lr-btn-outline:hover {
  background: #f8fafc !important;
  border-color: var(--lr-navy) !important;
}

.gradio-container .tabs > .tab-nav {
  border-bottom: 1px solid var(--lr-border) !important;
  gap: 6px !important;
  background: transparent !important;
}

.gradio-container .tabs > .tab-nav button {
  font-weight: 600 !important;
  border-radius: 10px 10px 0 0 !important;
  padding: 10px 18px !important;
  color: var(--lr-muted) !important;
  background: transparent !important;
}

.gradio-container .tabs > .tab-nav button.selected {
  color: var(--lr-teal) !important;
  border-bottom: 3px solid var(--lr-teal) !important;
  background: var(--lr-teal-soft) !important;
}

.gradio-container input,
.gradio-container select,
.gradio-container textarea {
  background: #ffffff !important;
  color: #0f172a !important;
  border-color: #cbd5e1 !important;
}

/* Fix Gradio 5 Dropdown arrow overlapping text in Arabic RTL mode */
.gradio-container .secondary-wrap {
  direction: ltr !important;
}
.gradio-container .secondary-wrap input[role="listbox"],
.gradio-container input[role="listbox"] {
  direction: ltr !important;
  text-align: left !important;
  padding-left: 12px !important;
  padding-right: 36px !important;
}
.gradio-container .secondary-wrap .icon-wrap,
.gradio-container .secondary-wrap .dropdown-arrow {
  flex-shrink: 0 !important;
  margin-left: 8px !important;
  margin-right: 6px !important;
}

/* Clean formatted output for n8n Medical Assistant responses */
.lr-agent-md {
  font-size: 14.5px;
  color: var(--lr-ink);
  line-height: 1.8;
}
.lr-agent-md p {
  margin: 0 0 10px;
}
.lr-agent-md h4 {
  font-size: 15.5px;
  font-weight: 700;
  color: var(--lr-navy);
  margin: 14px 0 8px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--lr-border);
}
.lr-agent-md ul {
  margin: 4px 0 12px;
  padding-inline-start: 22px;
}
.lr-agent-md li {
  margin-bottom: 6px;
}
.lr-agent-md strong {
  color: var(--lr-navy);
  font-weight: 700;
}
.lr-agent-md hr {
  border: none;
  border-top: 1px solid var(--lr-border);
  margin: 14px 0;
}
.lr-agent-id {
  display: inline-block;
  padding: 1px 7px;
  margin: 0 2px;
  border-radius: 6px;
  background: var(--lr-teal-soft);
  border: 1px solid var(--lr-teal-border);
  color: var(--lr-teal);
  font-size: 11.5px;
  font-weight: 600;
  direction: ltr;
  unicode-bidi: isolate;
}
"""

_FLASK_SVG = """
<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
  <path d="M9 3h6"/><path d="M10 3v6.5L4.5 19a2 2 0 0 0 1.7 3h11.6a2 2 0 0 0 1.7-3L14 9.5V3"/>
  <path d="M8.5 14h7"/>
</svg>
"""

_WARN_SVG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#b45309" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;margin-top:2px;">
  <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
  <line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
</svg>
"""

_INFO_SVG = """
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
  <circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>
</svg>
"""

_DROPLET_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0f766e" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/>
</svg>
"""


def _dir_class(lang: str) -> str:
    return "lr-shell-rtl" if lang == "ar" else "lr-shell-ltr"


def render_header(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    dir_val = "rtl" if lang == "ar" else "ltr"
    align_val = "right" if lang == "ar" else "left"
    return f"""
    <style>
      .gradio-container .tabs, .gradio-container .form, .gradio-container label {{
        direction: {dir_val};
        text-align: {align_val};
      }}
      .gradio-container input:not([role="listbox"]), .gradio-container textarea {{
        text-align: {align_val};
      }}
    </style>
    <div class="lr-topbar {_dir_class(lang)}">
      <div class="lr-brand-group">
        <div class="lr-logo-box">{_FLASK_SVG}</div>
        <div>
          <div class="lr-brand-title">{html.escape(t['brand'])}</div>
          <div class="lr-brand-sub">{html.escape(t['brand_sub'])}</div>
        </div>
      </div>
      <div class="lr-badge-proto">{html.escape(t['prototype_badge'])}</div>
    </div>
    """


def render_stepper(active_step: int = 1, lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    items_html = []
    for idx, (num, label) in enumerate(t["steps"], start=1):
        if idx < active_step:
            state = "is-done"
            circle_text = "✓"
        elif idx == active_step:
            state = "is-active"
            circle_text = num
        else:
            state = ""
            circle_text = num
        items_html.append(
            f"""
            <div class="lr-step-item {state}">
              <div class="lr-step-circle">{circle_text}</div>
              <div class="lr-step-label">{html.escape(label)}</div>
            </div>
            """
        )
    return f'<div class="lr-stepper {_dir_class(lang)}">{"".join(items_html)}</div>'


def render_step1_header(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    return f"""
    <div class="lr-center-head {_dir_class(lang)}">
      <h2 class="lr-section-title">{html.escape(t['step1_title'])}</h2>
      <p class="lr-section-sub">{html.escape(t['step1_subtitle'])}</p>
    </div>
    """


def render_upload_notice(extraction: dict[str, Any] | None, lang: str = "ar") -> str:
    if not extraction:
        return ""
    msg = extraction.get("message_ar" if lang == "ar" else "message_en", "")
    if not msg:
        return ""
    cls = "lr-banner-info" if extraction.get("connected") else "lr-banner-amber"
    icon = _INFO_SVG if extraction.get("connected") else _WARN_SVG
    return f'<div class="{cls} {_dir_class(lang)}">{icon}<div>{html.escape(msg)}</div></div>'


def render_step2_header(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    return f"""
    <div class="lr-section-head {_dir_class(lang)}">
      <h2 class="lr-section-title">{html.escape(t['step2_title'])}</h2>
      <p class="lr-section-sub">{html.escape(t['step2_subtitle'])}</p>
    </div>
    """


def render_routing_bar(active_disease: str, routing: dict[str, dict[str, Any]], lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    pills = []
    for disease in DISEASE_ORDER:
        meta = DISEASE_META[disease]
        name = meta["short_ar"] if lang == "ar" else meta["short_en"]
        st = routing.get(disease, {"ready": False})
        if st.get("ready"):
            pills.append(
                f'<span class="lr-pill lr-pill-ready">✓ {html.escape(name)}: {html.escape(t["routing_ready"])}</span>'
            )
        else:
            pills.append(
                f'<span class="lr-pill lr-pill-missing">! {html.escape(name)}: {html.escape(t["routing_missing"])}</span>'
            )
    return f"""
    <div class="lr-routing-bar {_dir_class(lang)}">
      <div class="lr-routing-title">{html.escape(t['routing_title'])}</div>
      <div class="lr-routing-pills">{"".join(pills)}</div>
    </div>
    """


def render_no_guess_warning(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    return f"""
    <div class="lr-banner-amber {_dir_class(lang)}">
      {_WARN_SVG}
      <div>{html.escape(t['no_guess_warning'])}</div>
    </div>
    """


def render_result_view(
    disease: str | None,
    result: dict[str, Any] | None,
    values: dict[str, Any] | None,
    error_message: str | None = None,
    lang: str = "ar",
) -> str:
    t = UI_TEXT[lang]
    dcls = _dir_class(lang)

    if error_message:
        return f"""
        <div class="lr-card {dcls}">
          <div class="lr-banner-error">
            <strong>{html.escape(t['error_title'])}</strong><br/>
            {html.escape(error_message)}<br/>
            <span style="font-size:13px;opacity:0.9;">{html.escape(t['error_hint'])}</span>
          </div>
        </div>
        """

    if not disease or not result:
        return f"""
        <div class="lr-card {dcls}">
          <p class="lr-section-sub">{html.escape(t['no_result_yet'])}</p>
        </div>
        """

    meta = DISEASE_META[disease]
    model_title = meta["title_ar"] if lang == "ar" else meta["title_en"]
    model_desc = meta["desc_ar"] if lang == "ar" else meta["desc_en"]
    pred_class = int(result["predicted_class"])
    score = float(result["positive_class_score"])
    score_pct = max(2, min(100, int(round(score * 100))))

    label_text = (
        result["predicted_label_ar"]
        if lang == "ar"
        else POSITIVE_LABELS_EN[disease][pred_class]
    )
    pos_cls = "is-positive" if pred_class == 1 else ""
    bar_cls = "is-high" if score >= 0.5 else ""

    warnings_html = []
    if result.get("imputed_fields"):
        fields_str = ", ".join(result["imputed_fields"])
        warnings_html.append(
            f'<div class="lr-banner-amber">{_WARN_SVG}<div><strong>{html.escape(t["imputed_title"])}:</strong> {html.escape(fields_str)}</div></div>'
        )
    if result.get("outside_training_range_fields"):
        fields_str = ", ".join(result["outside_training_range_fields"])
        warnings_html.append(
            f'<div class="lr-banner-amber">{_WARN_SVG}<div><strong>{html.escape(t["out_of_range_title"])}:</strong> {html.escape(fields_str)}</div></div>'
        )

    chips = []
    for col, val in (values or {}).items():
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        fmeta = get_field_meta(disease, col)
        short_label = fmeta["ar"] if lang == "ar" else fmeta["en"]
        unit = fmeta.get("unit", "")
        val_str = f"{val} {unit}".strip()
        chips.append(
            f'<span class="lr-chip">{html.escape(short_label)}: <strong>{html.escape(val_str)}</strong></span>'
        )

    return f"""
    <div class="{dcls}">
      <div class="lr-center-head">
        <h2 class="lr-section-title">{html.escape(t['step3_title'])}</h2>
        <p class="lr-section-sub">{html.escape(t['step3_subtitle'])}</p>
      </div>
      <div class="lr-result-grid">
        <div class="lr-card">
          <div class="lr-model-header">
            <div class="lr-model-icon">{_DROPLET_SVG}</div>
            <div>
              <div style="font-size:18px;font-weight:700;color:var(--lr-navy);">{html.escape(model_title)}</div>
              <div style="font-size:13px;color:var(--lr-muted);">{html.escape(model_desc)}</div>
            </div>
          </div>

          <div class="lr-class-box {pos_cls}">
            <div class="lr-class-main">{html.escape(t['predicted_class_label'])}: {pred_class}</div>
            <div class="lr-class-sub">{html.escape(label_text)}</div>
            <div class="lr-class-sub" style="margin-top:4px;opacity:0.85;">{html.escape(t['coding_hint'])}</div>
          </div>

          <div class="lr-score-box">
            <div class="lr-score-top">
              <span class="lr-score-label">{html.escape(t['model_score_label'])}</span>
              <span class="lr-score-val">{score:.3f}</span>
            </div>
            <div class="lr-meter-track">
              <div class="lr-meter-fill {bar_cls}" style="width:{score_pct}%;"></div>
            </div>
            <p class="lr-score-note">{html.escape(t['uncalibrated_note'])}</p>
          </div>

          {"".join(warnings_html)}

          <div class="lr-banner-amber">
            {_WARN_SVG}
            <div>{html.escape(t['academic_notice'])}</div>
          </div>
        </div>

        <div class="lr-card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div style="font-size:17px;font-weight:700;color:var(--lr-navy);margin-bottom:4px;">{html.escape(t['used_inputs_title'])}</div>
            <div style="font-size:13px;color:var(--lr-muted);">{html.escape(t['used_inputs_sub'])}</div>
            <div class="lr-chip-list">{"".join(chips)}</div>
          </div>
        </div>
      </div>
    </div>
    """


def _clean_inline_latex(text: str) -> str:
    """Convert common LaTeX math fragments from LLM replies into clean readable symbols."""
    replacements = [
        (r"\\le\b", "≤"),
        (r"\\leq\b", "≤"),
        (r"\\ge\b", "≥"),
        (r"\\geq\b", "≥"),
        (r"\\times\b", "×"),
        (r"\\pm\b", "±"),
        (r"\\approx\b", "≈"),
        (r"\\%", "%"),
    ]
    cleaned = text
    for pattern, sym in replacements:
        cleaned = re.sub(pattern, sym, cleaned)
    # Strip $...$ delimiters around short math snippets like $53$ or $≤ 7.0%$
    cleaned = re.sub(r"\$([^$\n]{1,40})\$", r"\1", cleaned)
    return cleaned


def _format_inline_md(escaped_line: str) -> str:
    """Format **bold** and [ID: ...] citation badges on already-escaped text."""
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped_line)
    out = out.replace("**", "")
    out = re.sub(
        r"\[(ID:[^\]]+)\]",
        r'<span class="lr-agent-id">\1</span>',
        out,
    )
    return out


def _render_agent_markdown(text: str) -> str:
    """Safely convert Markdown + inline LaTeX from n8n agent replies into clean HTML."""
    if not text or not text.strip():
        return ""

    cleaned = _clean_inline_latex(str(text)).replace("\r\n", "\n")
    lines = cleaned.split("\n")
    html_parts: list[str] = []
    in_list = False

    def _close_list():
        nonlocal in_list
        if in_list:
            html_parts.append("</ul>")
            in_list = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            _close_list()
            continue

        if re.fullmatch(r"[-*_]{3,}", line):
            _close_list()
            html_parts.append("<hr>")
            continue

        heading_m = re.match(r"^#{1,4}\s+(.+)$", line)
        if heading_m:
            _close_list()
            body = _format_inline_md(html.escape(heading_m.group(1).strip()))
            html_parts.append(f"<h4>{body}</h4>")
            continue

        bullet_m = re.match(r"^(?:[\*\-•]\s+)+(.+)$", line)
        if bullet_m:
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            body = _format_inline_md(html.escape(bullet_m.group(1).strip()))
            html_parts.append(f"<li>{body}</li>")
            continue

        _close_list()
        body = _format_inline_md(html.escape(line))
        html_parts.append(f"<p>{body}</p>")

    _close_list()
    return f'<div class="lr-agent-md">{"".join(html_parts)}</div>'


def render_explanation_view(
    disease: str | None,
    result: dict[str, Any] | None,
    rag_payload: dict[str, Any] | None,
    lang: str = "ar",
) -> str:
    t = UI_TEXT[lang]
    dcls = _dir_class(lang)

    if not disease or not result:
        return f"""
        <div class="lr-card {dcls}">
          <p class="lr-section-sub">{html.escape(t['no_result_yet'])}</p>
        </div>
        """

    meta = DISEASE_META[disease]
    model_name = meta["short_ar"] if lang == "ar" else meta["short_en"]
    pred_class = int(result["predicted_class"])
    rag_payload = rag_payload or {}

    shap_rows = []
    for item in rag_payload.get("shap_features", []):
        shap_rows.append(
            f"""
            <div class="lr-shap-row">
              <div class="lr-shap-name" title="{html.escape(item['display_name'])}">{html.escape(item['display_name'])}</div>
              <div class="lr-shap-bar-bg">
                <div class="lr-shap-bar-fg" style="width:{item['pct_of_top']}%;"></div>
              </div>
              <div class="lr-shap-num">{item['shap_value']:.4f}</div>
            </div>
            """
        )

    metrics = rag_payload.get("metrics") or {}
    metrics_html = ""
    if metrics:
        metrics_html = f"""
        <div class="lr-metrics-strip">
          <div class="lr-metric-box"><div class="lr-metric-k">Accuracy</div><div class="lr-metric-v">{metrics['accuracy']:.1%}</div></div>
          <div class="lr-metric-box"><div class="lr-metric-k">Recall</div><div class="lr-metric-v">{metrics['recall']:.1%}</div></div>
          <div class="lr-metric-box"><div class="lr-metric-k">ROC-AUC</div><div class="lr-metric-v">{metrics['roc_auc']:.3f}</div></div>
          <div class="lr-metric-box"><div class="lr-metric-k">Test Rows</div><div class="lr-metric-v">{metrics['test_rows']:,}</div></div>
        </div>
        """

    if rag_payload.get("rag_connected") and (rag_payload.get("summary") or rag_payload.get("citations")):
        cit_items = []
        for cit in rag_payload.get("citations", []):
            title = html.escape(str(cit.get("title", "Medical Guideline")))
            page = html.escape(str(cit.get("page", "")))
            excerpt = html.escape(str(cit.get("excerpt", "")))
            url = str(cit.get("url", "")).strip()
            link_html = (
                f'<a class="lr-source-link" href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">{html.escape(t["view_source_btn"])} ↗</a>'
                if url
                else ""
            )
            page_badge = f" — p. {page}" if page else ""
            cit_items.append(
                f"""
                <div class="lr-citation-item">
                  <div>
                    <div style="font-weight:700;color:var(--lr-navy);">{title}{page_badge}</div>
                    <div style="font-size:13px;color:var(--lr-muted);margin-top:4px;">{excerpt}</div>
                  </div>
                  {link_html}
                </div>
                """
            )
        specialist_name = str(rag_payload.get("specialist") or "").strip()
        specialist_html = (
            f'<div style="margin-bottom:10px;"><span class="lr-pill lr-pill-ready">'
            f'{html.escape(t["agent_specialist_label"])}: {html.escape(specialist_name)}</span></div>'
            if specialist_name
            else ""
        )
        rag_block = f"""
        <div class="lr-citation-card">
          {specialist_html}
          {_render_agent_markdown(rag_payload.get('summary', ''))}
          {"".join(cit_items)}
        </div>
        """
    elif rag_payload.get("error"):
        rag_block = f"""
        <div class="lr-banner-amber" style="margin-top:12px;">
          {_WARN_SVG}
          <div>
            <strong>{html.escape(t['agent_error_title'])}:</strong>
            <div style="margin-top:4px;font-size:13px;">{html.escape(str(rag_payload.get('error', '')))}</div>
          </div>
        </div>
        """
    else:
        rag_block = f"""
        <div class="lr-citation-card">
          <div style="font-weight:700;color:var(--lr-navy);margin-bottom:6px;">{html.escape(t['rag_pending_title'])}</div>
          <div style="font-size:13.5px;color:var(--lr-muted);line-height:1.65;">{html.escape(t['rag_pending_body'])}</div>
        </div>
        """

    return f"""
    <div class="{dcls}" style="display:flex;flex-direction:column;gap:16px;">
      <div class="lr-section-head" style="margin-bottom:0;">
        <h2 class="lr-section-title">{html.escape(t['step4_title'])}</h2>
        <p class="lr-section-sub">{html.escape(t['step4_subtitle'])}</p>
      </div>

      <div class="lr-card">
        <div style="font-size:17px;font-weight:700;color:var(--lr-navy);margin-bottom:10px;">{html.escape(t['model_outputs_title'])}</div>
        <div class="lr-class-box" style="margin-bottom:14px;">
          <div class="lr-class-main" style="font-size:19px;">{html.escape(t['predicted_class_label'])}: {pred_class} — {html.escape(model_name)} (XGBoost)</div>
          <div class="lr-class-sub">{html.escape(t['academic_notice'])}</div>
        </div>
        <div style="font-size:14.5px;font-weight:700;color:var(--lr-navy);">{html.escape(t['shap_title'])} {html.escape(model_name)}</div>
        <div class="lr-shap-list">{"".join(shap_rows)}</div>
        <div style="font-size:12.5px;color:var(--lr-subtle);">{html.escape(t['shap_note'])}</div>
        {metrics_html}
      </div>

      <div class="lr-card">
        <div style="font-size:17px;font-weight:700;color:var(--lr-navy);">{html.escape(t['references_title'])}</div>
        {rag_block}
      </div>

      <div class="lr-banner-amber">
        {_WARN_SVG}
        <div>{html.escape(t['safety_footer'])}</div>
      </div>
    </div>
    """


def render_footer_disclaimer(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    return f'<div class="lr-footer-note {_dir_class(lang)}">{_INFO_SVG}<span>{html.escape(t["step1_footer"])}</span></div>'


def render_agent_chat_header(lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    dcls = _dir_class(lang)
    return f"""
    <div class="{dcls}" style="margin-bottom:10px;">
      <div style="font-size:17px;font-weight:700;color:var(--lr-navy);">{html.escape(t['agent_chat_title'])}</div>
      <div style="font-size:13.5px;color:var(--lr-muted);margin-top:2px;">{html.escape(t['agent_chat_subtitle'])}</div>
    </div>
    """


def render_agent_chat_history(history: list[dict[str, Any]] | None, lang: str = "ar") -> str:
    t = UI_TEXT[lang]
    dcls = _dir_class(lang)
    if not history:
        return f"""
        <div class="{dcls}" style="padding:12px 14px;background:#f8fafc;border:1px dashed var(--lr-border-strong);border-radius:10px;font-size:13.5px;color:var(--lr-muted);">
          {html.escape(t['agent_chat_empty'])}
        </div>
        """

    blocks = []
    for turn in history:
        user_q = html.escape(str(turn.get("query", "")))
        if turn.get("ok"):
            spec = html.escape(str(turn.get("specialist") or "Medical Assistant"))
            ans_html = _render_agent_markdown(str(turn.get("answer", "")))
            reply_html = f"""
            <div style="background:#ffffff;border:1px solid var(--lr-teal-border);border-radius:10px;padding:12px 14px;margin-top:8px;">
              <div style="margin-bottom:8px;"><span class="lr-pill lr-pill-ready">{html.escape(t['agent_specialist_label'])}: {spec}</span></div>
              {ans_html}
            </div>
            """
        else:
            err = html.escape(str(turn.get("error", "")))
            reply_html = f"""
            <div class="lr-banner-error" style="margin-top:8px;padding:10px 14px;font-size:13.5px;">
              <strong>{html.escape(t['agent_error_title'])}:</strong> {err}
            </div>
            """
        blocks.append(
            f"""
            <div style="background:#f8fafc;border:1px solid var(--lr-border);border-radius:12px;padding:12px 14px;margin-bottom:10px;">
              <div style="font-size:12.5px;font-weight:700;color:var(--lr-navy);margin-bottom:4px;">{html.escape(t['agent_user_label'])}</div>
              <div style="font-size:14px;color:var(--lr-ink);">{user_q}</div>
              {reply_html}
            </div>
            """
        )
    return f'<div class="{dcls}">{"".join(blocks)}</div>'
