import html
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src" / "agent") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src" / "agent"))

from src.agent.graph import build_agent_graph
from src.agent.pdf_report import build_triage_pdf_bytes
from src.vision_model.weights import ensure_champion_weights

TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "test" / "images"
TEST_MASKS_DIR = PROJECT_ROOT / "data" / "processed" / "test" / "masks"
UPLOAD_DIR = PROJECT_ROOT / "outputs" / "tmp_uploads"

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".nii", ".nii.gz")
SANDBOX_ENABLED = os.getenv("SHOW_SANDBOX", "0").strip().lower() in ("1", "true", "yes")

TIER_STYLES = {
    "HIGH": {"fg": "#B91C1C", "bg": "#FEF2F2", "border": "#DC2626", "label": "HIGH PRIORITY"},
    "MODERATE": {"fg": "#B45309", "bg": "#FFFBEB", "border": "#D97706", "label": "MODERATE PRIORITY"},
    "LOW": {"fg": "#15803D", "bg": "#F0FDF4", "border": "#16A34A", "label": "LOW PRIORITY"},
    "INDETERMINATE": {"fg": "#475569", "bg": "#F8FAFC", "border": "#64748B", "label": "INDETERMINATE"},
}

REFERENCE_HEALTHY_LABS: dict[str, float] = {
    "Age_Years": 48.0,
    "Sex": 0.0,
    "Ascites": 0.0,
    "Hepatomegaly": 0.0,
    "Spiders": 0.0,
    "Edema": 0.0,
    "Bilirubin": 0.6,
    "Cholesterol": 195.0,
    "Albumin": 4.1,
    "Copper": 45.0,
    "Alk_Phos": 95.0,
    "SGOT": 28.0,
    "Triglycerides": 110.0,
    "Platelets": 285.0,
    "Prothrombin": 10.5,
}

HIGH_RISK_CIRRHOSIS_LABS: dict[str, float] = {
    "Age_Years": 62.0,
    "Sex": 0.0,
    "Ascites": 1.0,
    "Hepatomegaly": 1.0,
    "Spiders": 1.0,
    "Edema": 0.5,
    "Bilirubin": 3.2,
    "Cholesterol": 310.0,
    "Albumin": 2.85,
    "Copper": 165.0,
    "Alk_Phos": 1980.0,
    "SGOT": 122.0,
    "Triglycerides": 215.0,
    "Platelets": 115.0,
    "Prothrombin": 12.6,
}

PRIMARY_LAB_FIELDS = [
    ("Bilirubin", "Bilirubin (mg/dL)", 0.1, 30.0, 0.1),
    ("Albumin", "Albumin (g/dL)", 1.5, 5.5, 0.05),
    ("Platelets", "Platelets (x10^3/uL)", 30.0, 600.0, 5.0),
    ("SGOT", "SGOT / AST (U/L)", 10.0, 500.0, 1.0),
    ("Prothrombin", "Prothrombin Time (s)", 8.0, 20.0, 0.1),
    ("Triglycerides", "Triglycerides (mg/dL)", 30.0, 600.0, 1.0),
]

SECONDARY_LAB_FIELDS = [
    ("Age_Years", "Age (Years)", 18.0, 95.0, 1.0),
    ("Cholesterol", "Cholesterol (mg/dL)", 80.0, 800.0, 5.0),
    ("Copper", "Urine Copper (ug/day)", 10.0, 600.0, 5.0),
    ("Alk_Phos", "Alkaline Phosphatase (U/L)", 30.0, 6000.0, 10.0),
]


def inject_clinical_css():
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .clinical-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid #DCE3EC;
            flex-wrap: wrap;
            gap: 10px;
        }
        .clinical-kicker {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.09em;
            color: #0F4C81;
            text-transform: uppercase;
            margin-bottom: 4px;
        }
        .clinical-title {
            font-size: 26px;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            margin: 0;
        }
        .clinical-subtitle {
            font-size: 13px;
            color: #64748B;
            margin-top: 4px;
        }
        .status-chip {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            padding: 4px 11px;
            border-radius: 999px;
            border: 1px solid #CBD5E1;
            background: #FFFFFF;
            color: #334155;
        }
        .status-chip-sandbox {
            border-color: #BAE6FD;
            background: #E0F2FE;
            color: #0369A1;
        }
        .section-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 10px;
            margin-bottom: 12px;
            border-bottom: 1px solid #EEF2F6;
        }
        .section-kicker {
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #64748B;
            text-transform: uppercase;
        }
        .section-title {
            font-size: 16px;
            font-weight: 700;
            color: #0F172A;
            margin-top: 2px;
        }
        .pill {
            font-size: 11px;
            font-weight: 700;
            padding: 3px 9px;
            border-radius: 999px;
            letter-spacing: 0.04em;
        }
        .pill-active {
            background: #E0F2FE;
            color: #0369A1;
            border: 1px solid #BAE6FD;
        }
        .pill-muted {
            background: #F1F5F9;
            color: #64748B;
            border: 1px solid #E2E8F0;
        }
        .empty-state {
            background: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 8px;
            padding: 18px 16px;
            color: #475569;
            font-size: 13.5px;
            line-height: 1.5;
        }
        .legend-item {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 8px 10px;
            border-radius: 8px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            margin-bottom: 8px;
        }
        .legend-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            margin-top: 5px;
            flex-shrink: 0;
        }
        .legend-title {
            font-size: 12px;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.3;
        }
        .legend-desc {
            font-size: 11.5px;
            color: #475569;
            line-height: 1.4;
            margin-top: 2px;
        }
        .ref-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            margin-top: 6px;
        }
        .ref-table tr {
            border-bottom: 1px solid #EEF2F6;
        }
        .ref-table td {
            padding: 6px 2px;
            color: #334155;
        }
        .ref-table td:last-child {
            text-align: right;
            font-weight: 600;
            color: #0F172A;
            white-space: nowrap;
        }
        .triage-banner {
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 18px;
        }
        .triage-meta {
            font-size: 12px;
            color: #475569;
            margin-bottom: 6px;
        }
        .triage-row {
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }
        .triage-heading {
            font-size: 20px;
            font-weight: 700;
            color: #0F172A;
        }
        .triage-rationale {
            font-size: 13.5px;
            color: #334155;
            margin-top: 8px;
            line-height: 1.5;
        }
        .notice-bar {
            background: #FFFFFF;
            border: 1px solid #DCE3EC;
            border-left: 4px solid #0F4C81;
            border-radius: 8px;
            padding: 12px 15px;
            font-size: 13px;
            color: #334155;
            line-height: 1.5;
            margin-bottom: 14px;
        }
        [data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 10px 12px;
        }
        [data-testid="stMetricLabel"] {
            font-size: 12px;
            color: #64748B;
        }
        [data-testid="stMetricValue"] {
            font-size: 21px;
            font-weight: 700;
            color: #0F172A;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #DCE3EC;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 14px;
            font-weight: 600;
            padding: 10px 18px;
            border-radius: 8px 8px 0 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(kicker: str, title: str, active: bool):
    pill_cls = "pill-active" if active else "pill-muted"
    pill_txt = "ACTIVE" if active else "OMITTED"
    st.markdown(
        f"""
        <div class="section-head">
            <div>
                <div class="section-kicker">{html.escape(kicker)}</div>
                <div class="section-title">{html.escape(title)}</div>
            </div>
            <span class="pill {pill_cls}">{pill_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_lab_record(values: dict[str, Any]) -> dict[str, float]:
    row: dict[str, float] = {}
    for k, default_v in REFERENCE_HEALTHY_LABS.items():
        raw = values.get(k, default_v)
        try:
            row[k] = float(raw) if raw is not None and not pd.isna(raw) else default_v
        except (TypeError, ValueError):
            row[k] = default_v

    bili = max(row["Bilirubin"], 0.05)
    alb = max(row["Albumin"], 0.5)
    plt_cnt = max(row["Platelets"], 10.0)
    sgot = max(row["SGOT"], 1.0)
    row["albi_score"] = 0.66 * math.log10(bili * 17.104) - 0.085 * (alb * 10.0)
    row["apri_score"] = ((sgot / 40.0) / plt_cnt) * 100.0
    row["bilirubin_albumin_ratio"] = bili / alb
    row["symptom_sign_count"] = float(
        (row["Ascites"] > 0)
        + (row["Hepatomegaly"] > 0)
        + (row["Spiders"] > 0)
        + (row["Edema"] > 0)
    )
    return row


def parse_uploaded_lab_file(uploaded_file) -> tuple[dict[str, float] | None, str | None]:
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".json"):
            payload = json.loads(uploaded_file.getvalue().decode("utf-8"))
            if isinstance(payload, list):
                if not payload or not isinstance(payload[0], dict):
                    return None, "JSON list must contain at least one patient lab object."
                payload = payload[0]
            if not isinstance(payload, dict):
                return None, "JSON file must contain a single patient lab object."
            return build_lab_record(payload), None

        if name.endswith(".csv"):
            df_in = pd.read_csv(uploaded_file)
            if df_in.empty:
                return None, "Uploaded CSV contains no rows."
            return build_lab_record(df_in.iloc[0].to_dict()), None

        return None, "Unsupported lab file type. Upload a 1-row .csv or .json file."
    except Exception as exc:
        return None, f"Could not parse lab report: {exc}"


@st.cache_resource
def load_graph():
    ensure_champion_weights(PROJECT_ROOT / "models" / "champion_unet.pth")
    return build_agent_graph()


@st.cache_data
def find_demo_slices() -> dict[str, Path | None]:
    sample_slices = sorted(TEST_IMAGES_DIR.glob("*.png")) if TEST_IMAGES_DIR.exists() else []
    if not sample_slices:
        return {"tumor": None, "healthy": None}

    tumor_path: Path | None = (
        TEST_IMAGES_DIR / "p044_z0097.png"
        if (TEST_IMAGES_DIR / "p044_z0097.png").exists()
        else None
    )
    healthy_path: Path | None = None
    best_healthy_liver = -1
    best_tumor_pixels = -1

    if TEST_MASKS_DIR.exists():
        for img_path in sample_slices:
            mask_path = TEST_MASKS_DIR / img_path.name
            if not mask_path.exists():
                continue
            try:
                arr = np.asarray(Image.open(mask_path).convert("L"))
            except Exception:
                continue

            uniq = set(np.unique(arr).tolist())
            if uniq.issubset({0, 1, 2}):
                liver_px = int(np.sum(arr >= 1))
                tumor_px = int(np.sum(arr == 2))
            else:
                liver_px = int(np.sum(arr > 20))
                tumor_px = int(np.sum(arr > 180))

            if tumor_px == 0 and liver_px > best_healthy_liver:
                best_healthy_liver = liver_px
                healthy_path = img_path
            if tumor_path is None and tumor_px > best_tumor_pixels and liver_px > 2000:
                best_tumor_pixels = tumor_px
                tumor_path = img_path

    if tumor_path is None:
        tumor_path = sample_slices[0]
    if healthy_path is None:
        healthy_path = sample_slices[0]

    return {"tumor": tumor_path, "healthy": healthy_path}


def resolve_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p
    alt = PROJECT_ROOT / p
    return alt if alt.exists() else None


def render_shap_chart(drivers: list[dict[str, Any]]):
    top = list(reversed(drivers[:6]))
    labels = [f"{d['feature']} ({d['value']})" for d in top]
    values = [float(d["shap_impact"]) for d in top]
    colors = ["#C62828" if v > 0 else "#0F4C81" for v in values]

    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, values, color=colors, height=0.56, edgecolor="none")
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)

    max_abs = max((abs(v) for v in values), default=0.1)
    pad = max_abs * 0.22
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for bar, val in zip(bars, values):
        offset = max_abs * 0.03
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            color="#334155",
            fontweight="semibold",
        )

    ax.set_xlabel("Attribution Impact on Stage 3\u20134 Log-Odds", fontsize=9, color="#475569")
    ax.set_title("Per-Patient Risk Drivers (Red = Elevates Risk)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax.tick_params(axis="both", labelsize=8.8, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_triage_results(
    result: dict[str, Any],
    context_line: str,
    banner_title: str,
    download_stem: str,
    tab_key: str,
):
    priority = result.get("overall_triage_priority", "INDETERMINATE")
    rationale = html.escape(str(result.get("triage_rationale", "")))
    style = TIER_STYLES.get(priority, TIER_STYLES["INDETERMINATE"])

    st.markdown(
        f"""
        <div class="triage-banner" style="background:{style['bg']};border:1px solid {style['border']}33;border-left:5px solid {style['border']};">
            <div class="triage-meta">{context_line}</div>
            <div class="triage-row">
                <span class="triage-heading">{html.escape(banner_title)}</span>
                <span class="pill" style="background:{style['border']};color:#FFFFFF;">{style['label']}</span>
            </div>
            <div class="triage-rationale">{rationale}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_vis, col_tab = st.columns(2, gap="medium")

    vis = result.get("vision_result")
    with col_vis:
        with st.container(border=True):
            render_section_header("Radiology", "CT Liver & Lesion Segmentation", bool(vis))
            if vis:
                m1, m2, m3 = st.columns([1.3, 0.85, 1.0])
                m1.metric("Imaging Tier", str(vis.get("imaging_risk_tier")))
                m2.metric("Lesions", int(vis.get("lesion_count", 0)))
                m3.metric("Tumor / Liver", f"{vis.get('tumor_to_liver_ratio_pct', 0.0)}%")

                overlay_file = resolve_path(vis.get("overlay_path"))
                if overlay_file:
                    st.image(
                        str(overlay_file),
                        caption=f"Segmentation Overlay \u2014 {Path(vis.get('input_path', '')).name}",
                        width="stretch",
                    )
                st.caption(
                    f"Input Mode: `{vis.get('input_type', 'unknown')}` \u2014 {vis.get('clinical_summary', '')}"
                )
            else:
                st.markdown(
                    """
                    <div class="empty-state">
                        <strong>CT imaging omitted for this assessment.</strong><br/>
                        Enable Abdominal CT Imaging above and attach a windowed 2D slice or
                        3D NIfTI volume to run liver and lesion segmentation.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    tab = result.get("tabular_result")
    with col_tab:
        with st.container(border=True):
            render_section_header("Hepatology", "Cirrhosis Risk Stratification", bool(tab))
            if tab:
                prob = float(tab.get("advanced_cirrhosis_probability", 0.0))
                group_label = str(tab.get("predicted_stage_group", "N/A")).split(" (")[0]
                t1, t2, t3 = st.columns([0.95, 1.0, 1.1])
                t1.metric("Clinical Tier", str(tab.get("clinical_risk_tier")))
                t2.metric("Stage 3\u20134 Prob", f"{prob:.1%}")
                t3.metric("Predicted Group", group_label)

                bio = tab.get("engineered_biomarkers") or {}
                if bio:
                    b1, b2, b3 = st.columns(3)
                    b1.metric("ALBI Score", bio.get("albi_score", "N/A"))
                    b2.metric("APRI Score", bio.get("apri_score", "N/A"))
                    b3.metric("Bili / Alb Ratio", bio.get("bilirubin_albumin_ratio", "N/A"))

                drivers = tab.get("top_shap_drivers") or []
                if drivers:
                    render_shap_chart(drivers)

                st.caption(tab.get("clinical_summary", ""))
            else:
                st.markdown(
                    """
                    <div class="empty-state">
                        <strong>No patient blood panel attached.</strong><br/>
                        Enable <em>Attach Patient Blood Report</em> (manual entry or 1-row
                        <code>.json</code>/<code>.csv</code> upload) to evaluate cirrhosis risk,
                        biomarker indices, and multimodal escalation.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    hits = result.get("rag_guidelines") or []
    with st.container(border=True):
        render_section_header("Evidence Synthesis", "Clinical Practice Guidelines", bool(hits))
        if hits:
            for idx, h in enumerate(hits):
                with st.expander(
                    f"{h['title']}   \u00b7   {h['id']}   (relevance distance: {h['distance']})",
                    expanded=(idx == 0),
                ):
                    st.write(h["excerpt"])
        else:
            st.markdown(
                '<div class="empty-state">No clinical guideline passages retrieved for this assessment.</div>',
                unsafe_allow_html=True,
            )

    errs = result.get("errors") or []
    if errs:
        st.warning("\n".join(errs))

    report_md = result.get("final_report", "")
    with st.container(border=True):
        r_left, r_right = st.columns([3, 1.2], vertical_alignment="center")
        with r_left:
            st.markdown("**Structured Triage Summary Report**")
            st.caption("Formatted PDF containing findings, embedded plots, guideline references, and clinical disclaimer.")
        with r_right:
            safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(download_stem))
            try:
                pdf_bytes = build_triage_pdf_bytes(
                    result=result,
                    patient_ref=str(download_stem),
                    context_text=context_line,
                    banner_title=banner_title,
                    project_root=PROJECT_ROOT,
                )
                st.download_button(
                    label="Export Clinical Report (.pdf)",
                    data=pdf_bytes,
                    file_name=f"{safe_stem}_triage_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    key=f"dl_report_pdf_{tab_key}",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"PDF export unavailable: {exc}")
        with st.expander("Preview Structured Text Summary", expanded=False):
            st.markdown(report_md)

    st.caption(
        "Clinical Decision-Support Prototype \u2014 For research and triage support only. "
        "Confirm all findings with board-certified radiology and hepatology specialists."
    )


def render_live_triage_tab(sample_slices: list[Path]):
    st.markdown(
        """
        <div class="notice-bar">
            <strong>Clinical Triage Workflow:</strong> Submit an abdominal CT study for imaging triage,
            a patient blood panel for cirrhosis risk stratification, or both for multimodal escalation.
            Unattached modalities are omitted rather than inferred from unrelated cohorts.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="medium")
    slice_names = [p.name for p in sample_slices]

    ct_image_path: str | None = None
    nifti_orientation = "canonical"

    with col_left:
        with st.container(border=True):
            include_ct = st.checkbox("Include CT Imaging Study", value=True, key="live_include_ct")
            render_section_header("Imaging Study", "Abdominal CT Scan", include_ct)
            if include_ct:
                imaging_sources = ["Upload Image / NIfTI", "Local File Path"]
                if slice_names:
                    imaging_sources.insert(1, "Sample Validation Slice")

                input_mode = st.radio(
                    "Imaging Source",
                    imaging_sources,
                    horizontal=True,
                    key="live_ct_source",
                )

                if input_mode == "Upload Image / NIfTI":
                    uploaded = st.file_uploader(
                        "Upload CT Slice (.png / .jpg) or 3D Volume (.nii / .nii.gz)",
                        type=["png", "jpg", "jpeg", "nii", "gz"],
                        key="live_ct_upload",
                    )
                    if uploaded is not None:
                        safe_name = Path(uploaded.name).name
                        if not safe_name.lower().endswith(ALLOWED_EXTENSIONS):
                            st.error("Unsupported file format. Use .png, .jpg, .jpeg, .nii, or .nii.gz.")
                        else:
                            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                            dest = UPLOAD_DIR / safe_name
                            dest.write_bytes(uploaded.getvalue())
                            ct_image_path = str(dest)
                            st.caption(f"Attached scan: `{safe_name}`")

                elif input_mode == "Sample Validation Slice":
                    default_idx = (
                        slice_names.index("p044_z0097.png")
                        if "p044_z0097.png" in slice_names
                        else 0
                    )
                    selected_slice = st.selectbox(
                        "Select Local Held-Out Slice",
                        slice_names,
                        index=default_idx,
                        key="live_sample_slice",
                    )
                    ct_image_path = str(TEST_IMAGES_DIR / selected_slice)

                else:
                    raw_path = st.text_input(
                        "Local Path (.nii, .nii.gz, or .png)",
                        placeholder=r"D:\path\to\scan.nii.gz",
                        key="live_local_path",
                    ).strip().strip('"')
                    if raw_path:
                        p = Path(raw_path)
                        if not p.exists():
                            st.error(f"File not found: {p}")
                        elif not p.name.lower().endswith(ALLOWED_EXTENSIONS):
                            st.error("Unsupported file format. Use .png, .jpg, .jpeg, .nii, or .nii.gz.")
                        else:
                            ct_image_path = str(p)
                            st.caption(f"Attached scan: `{p.name}`")

                if ct_image_path:
                    lower_ct = ct_image_path.lower()
                    if lower_ct.endswith((".nii", ".nii.gz")):
                        nifti_orientation = st.selectbox(
                            "NIfTI Axis Orientation",
                            ["canonical", "transpose", "lits_raw", "none"],
                            index=0,
                            key="live_nifti_orient",
                            help=(
                                "canonical: standard hospital / LiTS NIfTIs; "
                                "transpose: mislabelled-header exports (e.g., raw CHAOS); "
                                "lits_raw: raw LiTS rotation; none: already upright."
                            ),
                        )
                    elif lower_ct.endswith((".png", ".jpg", ".jpeg")) and input_mode != "Sample Validation Slice":
                        st.warning(
                            "2D PNG/JPG inputs should be axial abdominal CTs windowed to [-100, 200] HU. "
                            "For external hospital scans, prefer raw .nii / .nii.gz volumes."
                        )
            else:
                st.markdown(
                    '<div class="empty-state">CT imaging disabled. Attach a patient blood panel on the right to run lab-only risk stratification.</div>',
                    unsafe_allow_html=True,
                )

    patient_labs: dict[str, float] | None = None
    patient_ref = ""

    with col_right:
        with st.container(border=True):
            attach_labs = st.checkbox(
                "Attach Patient Blood Report",
                value=False,
                key="live_attach_labs",
                help="Leave unchecked when only CT imaging is available.",
            )
            render_section_header("Pathology Report", "Patient Blood Panel (Optional)", attach_labs)

            if not attach_labs:
                st.markdown(
                    """
                    <div class="empty-state">
                        <strong>Blood panel omitted.</strong><br/>
                        Assessment will run strictly on CT imaging and clinical guidelines,
                        with no synthetic or unrelated cohort lab values attached.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                patient_ref = st.text_input(
                    "Patient Reference / MRN (Optional)",
                    placeholder="e.g., MRN-2041",
                    key="live_patient_ref",
                ).strip()

                lab_entry_mode = st.radio(
                    "Blood Report Source",
                    ["Manual Lab Entry", "Upload Lab File (.json / .csv)"],
                    horizontal=True,
                    key="live_lab_method",
                )

                if lab_entry_mode == "Manual Lab Entry":
                    row = dict(REFERENCE_HEALTHY_LABS)
                    c1, c2 = st.columns(2)
                    for idx, (col, label, lo, hi, step) in enumerate(PRIMARY_LAB_FIELDS):
                        with (c1 if idx % 2 == 0 else c2):
                            row[col] = st.number_input(
                                label,
                                min_value=float(lo),
                                max_value=float(hi),
                                value=float(row[col]),
                                step=float(step),
                                key=f"live_lab_{col}",
                            )

                    with st.expander("Physical Exam Findings & Secondary Markers", expanded=False):
                        s1, s2 = st.columns(2)
                        with s1:
                            row["Hepatomegaly"] = 1.0 if st.checkbox("Hepatomegaly", value=False, key="live_hep") else 0.0
                            row["Ascites"] = 1.0 if st.checkbox("Ascites", value=False, key="live_asc") else 0.0
                        with s2:
                            row["Spiders"] = 1.0 if st.checkbox("Spider Angioma", value=False, key="live_spi") else 0.0
                            row["Edema"] = 1.0 if st.checkbox("Edema", value=False, key="live_ede") else 0.0

                        sex_choice = st.selectbox("Sex", ["Female", "Male"], index=0, key="live_sex")
                        row["Sex"] = 1.0 if sex_choice == "Male" else 0.0

                        ec1, ec2 = st.columns(2)
                        for idx, (col, label, lo, hi, step) in enumerate(SECONDARY_LAB_FIELDS):
                            with (ec1 if idx % 2 == 0 else ec2):
                                row[col] = st.number_input(
                                    label,
                                    min_value=float(lo),
                                    max_value=float(hi),
                                    value=float(row[col]),
                                    step=float(step),
                                    key=f"live_lab_{col}",
                                )

                    patient_labs = build_lab_record(row)

                else:
                    lab_file = st.file_uploader(
                        "Upload 1-patient blood report (.json or .csv)",
                        type=["json", "csv"],
                        key="live_lab_file",
                    )
                    sample_json = json.dumps(REFERENCE_HEALTHY_LABS, indent=2)
                    st.download_button(
                        "Download Sample Lab Schema (.json)",
                        data=sample_json,
                        file_name="sample_patient_labs.json",
                        mime="application/json",
                        key="live_sample_json_dl",
                    )
                    if lab_file is not None:
                        parsed, err = parse_uploaded_lab_file(lab_file)
                        if err:
                            st.error(err)
                        else:
                            patient_labs = parsed
                            st.success(f"Parsed blood panel from `{lab_file.name}`")
                            preview = {
                                k: round(patient_labs[k], 3)
                                for k in ("Bilirubin", "Albumin", "Platelets", "SGOT", "Prothrombin", "albi_score", "apri_score")
                            }
                            st.json(preview)

    run_live = st.button("Run Clinical Triage", type="primary", width="stretch", key="run_live_btn")

    if run_live:
        if not ct_image_path and not patient_labs:
            st.warning("Provide a CT scan and/or attach a patient blood report before running.")
        else:
            ct_label = Path(ct_image_path).name if ct_image_path else None
            effective_id = patient_ref or (ct_label if ct_label else "Manual-Lab-Patient")
            spinner_msg = (
                "Running 3D NIfTI slice-by-slice segmentation and guideline retrieval..."
                if ct_image_path and ct_image_path.lower().endswith((".nii", ".nii.gz"))
                else "Running clinical triage assessment..."
            )
            with st.spinner(spinner_msg):
                graph = load_graph()
                result = graph.invoke(
                    {
                        "patient_id": effective_id,
                        "ct_image_path": ct_image_path,
                        "nifti_orientation": nifti_orientation,
                        "patient_labs": patient_labs,
                    }
                )

            safe_ct = html.escape(ct_label) if ct_label else ""
            safe_id = html.escape(effective_id)
            if ct_label and not patient_labs:
                context_line = f"CT SCAN: <b>{safe_ct}</b> ?\u00b7? WORKFLOW: <b>CT Segmentation + Clinical Guidelines</b>"
                banner_title = "CT Imaging Triage Assessment"
            elif patient_labs and not ct_label:
                context_line = f"PATIENT: <b>{safe_id}</b> ?\u00b7? WORKFLOW: <b>Cirrhosis Risk + Clinical Guidelines</b>"
                banner_title = "Clinical Lab Triage Assessment"
            else:
                context_line = f"PATIENT: <b>{safe_id}</b> ?\u00b7? CT SCAN: <b>{safe_ct}</b> ?\u00b7? WORKFLOW: <b>Multimodal Fusion</b>"
                banner_title = "Multimodal Triage Assessment"

            st.session_state["live_triage_output"] = {
                "result": result,
                "context_line": context_line,
                "banner_title": banner_title,
                "download_stem": effective_id,
            }

    saved = st.session_state.get("live_triage_output")
    if saved:
        st.markdown("")
        render_triage_results(
            result=saved["result"],
            context_line=saved["context_line"],
            banner_title=saved["banner_title"],
            download_stem=saved["download_stem"],
            tab_key="live",
        )


def render_validation_sandbox_tab():
    st.markdown(
        """
        <div class="notice-bar">
            <strong>Pre-Deployment Validation Sandbox (<code>SHOW_SANDBOX=1</code>):</strong>
            Isolated environment pairing local held-out CT slices with curated blood profiles to
            verify conservative max-tier escalation across concordant and discordant scenarios.
        </div>
        """,
        unsafe_allow_html=True,
    )

    demo_slices = find_demo_slices()
    tumor_slice = demo_slices.get("tumor")
    healthy_slice = demo_slices.get("healthy")

    if not tumor_slice or not healthy_slice:
        st.warning(f"No held-out test slices found in `{TEST_IMAGES_DIR}` to run sandbox scenarios.")
        return

    vignettes = {
        "Scenario 01 \u2014 Silent Focal Lesion + Normal Labs (CT: HIGH | Labs: LOW -> HIGH)": {
            "id": "SANDBOX-01",
            "ct_path": str(tumor_slice),
            "labs": build_lab_record(REFERENCE_HEALTHY_LABS),
            "description": (
                "Focal hepatic lesion with normal liver function tests. Verifies that normal blood "
                "work never downgrades a suspicious CT finding."
            ),
        },
        "Scenario 02 \u2014 Clear CT + Advanced Cirrhosis (CT: LOW | Labs: HIGH -> HIGH)": {
            "id": "SANDBOX-02",
            "ct_path": str(healthy_slice),
            "labs": build_lab_record(HIGH_RISK_CIRRHOSIS_LABS),
            "description": (
                "Advanced Stage 3\u20134 cirrhosis without a visible focal mass yet. Verifies that a "
                "clear CT never suppresses high-priority cirrhosis surveillance."
            ),
        },
        "Scenario 03 \u2014 Concordant High-Risk (CT: HIGH | Labs: HIGH -> HIGH)": {
            "id": "SANDBOX-03",
            "ct_path": str(tumor_slice),
            "labs": build_lab_record(HIGH_RISK_CIRRHOSIS_LABS),
            "description": (
                "Focal hepatic lesion on a background of decompensated cirrhosis, triggering "
                "urgent multidisciplinary tumor-board escalation."
            ),
        },
        "Scenario 04 \u2014 Concordant Low-Risk Baseline (CT: LOW | Labs: LOW -> LOW)": {
            "id": "SANDBOX-04",
            "ct_path": str(healthy_slice),
            "labs": build_lab_record(REFERENCE_HEALTHY_LABS),
            "description": (
                "Clean liver CT paired with healthy liver function labs, confirming specificity "
                "with zero false escalation."
            ),
        },
    }

    with st.container(border=True):
        render_section_header("Validation Sandbox", "Paired Escalation Scenarios", True)
        selected_name = st.selectbox(
            "Validation Scenario",
            list(vignettes.keys()),
            index=0,
            key="demo_vignette_select",
            label_visibility="collapsed",
        )
        case = vignettes[selected_name]
        st.caption(case["description"])

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CT Slice", Path(case["ct_path"]).name)
        c2.metric("Bilirubin", f"{case['labs']['Bilirubin']:.1f}")
        c3.metric("Albumin", f"{case['labs']['Albumin']:.2f}")
        c4.metric("Platelets", f"{case['labs']['Platelets']:.0f}")
        c5.metric("SGOT", f"{case['labs']['SGOT']:.0f}")

        run_demo = st.button("Run Validation Scenario", type="primary", width="stretch", key="run_demo_btn")

    if run_demo:
        with st.spinner("Running multimodal validation scenario..."):
            graph = load_graph()
            result = graph.invoke(
                {
                    "patient_id": case["id"],
                    "ct_image_path": case["ct_path"],
                    "nifti_orientation": "canonical",
                    "patient_labs": case["labs"],
                }
            )
        st.session_state["demo_triage_output"] = {
            "result": result,
            "context_line": (
                f"SCENARIO: <b>{html.escape(case['id'])}</b> ?\u00b7? "
                f"CT SLICE: <b>{html.escape(Path(case['ct_path']).name)}</b> ?\u00b7? "
                f"<i>Validation Sandbox Pair</i>"
            ),
            "banner_title": "Multimodal Triage Assessment",
            "download_stem": case["id"],
        }

    saved_demo = st.session_state.get("demo_triage_output")
    if saved_demo:
        st.markdown("")
        render_triage_results(
            result=saved_demo["result"],
            context_line=saved_demo["context_line"],
            banner_title=saved_demo["banner_title"],
            download_stem=saved_demo["download_stem"],
            tab_key="demo",
        )


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style="margin-bottom:14px;">
                <div class="clinical-kicker">Clinical Reference</div>
                <div style="font-size:17px;font-weight:700;color:#0F172A;">Triage Escalation Protocol</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tiers = [
            ("#DC2626", "HIGH PRIORITY", "Suspicious focal hepatic lesion or elevated Stage 3\u20134 cirrhosis risk. Urgent hepatology/radiology review."),
            ("#D97706", "MODERATE PRIORITY", "Borderline imaging confidence or intermediate fibrosis risk. Short-interval diagnostic follow-up."),
            ("#16A34A", "LOW PRIORITY", "No focal lesion detected and baseline liver function within low-risk range. Routine surveillance."),
            ("#64748B", "INDETERMINATE", "Insufficient hepatic parenchyma or incomplete clinical inputs. Verify slice level or labs."),
        ]
        for color, label, desc in tiers:
            st.markdown(
                f"""
                <div class="legend-item">
                    <div class="legend-dot" style="background:{color};"></div>
                    <div>
                        <div class="legend-title">{html.escape(label)}</div>
                        <div class="legend-desc">{html.escape(desc)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("**Adult Liver Panel Reference**")
        st.markdown(
            """
            <table class="ref-table">
                <tr><td>Total Bilirubin</td><td>0.1 \u2013 1.2 mg/dL</td></tr>
                <tr><td>Serum Albumin</td><td>3.5 \u2013 5.0 g/dL</td></tr>
                <tr><td>Platelets</td><td>150 \u2013 400 x10\u00b3/uL</td></tr>
                <tr><td>SGOT / AST</td><td>10 \u2013 40 U/L</td></tr>
                <tr><td>Prothrombin Time</td><td>9.5 \u2013 13.5 s</td></tr>
                <tr><td>ALBI Grade 1</td><td>? -2.60</td></tr>
                <tr><td>APRI Low Risk</td><td>< 0.50</td></tr>
            </table>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("**Session Controls**")
        has_active = bool(
            st.session_state.get("live_triage_output")
            or st.session_state.get("demo_triage_output")
        )
        if st.button("Clear Active Results", width="stretch", disabled=not has_active):
            st.session_state.pop("live_triage_output", None)
            st.session_state.pop("demo_triage_output", None)
            st.rerun()

        st.caption(
            "Conservative escalation policy: when both imaging and blood panels are provided, "
            "the higher clinical risk tier governs triage priority."
        )


def main():
    st.set_page_config(
        page_title="Liver Pre-Cancer Clinical Triage",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_clinical_css()
    render_sidebar()

    chip_cls = "status-chip status-chip-sandbox" if SANDBOX_ENABLED else "status-chip"
    chip_txt = "Sandbox Enabled" if SANDBOX_ENABLED else "Clinical Workspace"

    st.markdown(
        f"""
        <div class="clinical-header">
            <div>
                <div class="clinical-kicker">Clinical Decision Support</div>
                <div class="clinical-title">Liver Pre-Cancer Multidisciplinary Triage</div>
                <div class="clinical-subtitle">
                    CT Liver & Lesion Segmentation ?\u00b7? Cirrhosis Risk Stratification ?\u00b7? Clinical Practice Guidelines
                </div>
            </div>
            <span class="{chip_cls}">{chip_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_slices = sorted(TEST_IMAGES_DIR.glob("*.png")) if TEST_IMAGES_DIR.exists() else []

    if SANDBOX_ENABLED:
        tab_live, tab_sandbox = st.tabs(["Clinical Triage", "Validation Sandbox"])
        with tab_live:
            render_live_triage_tab(sample_slices)
        with tab_sandbox:
            render_validation_sandbox_tab()
    else:
        render_live_triage_tab(sample_slices)


if __name__ == "__main__":
    main()
