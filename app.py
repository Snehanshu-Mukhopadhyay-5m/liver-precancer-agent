import json
import math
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

TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "test" / "images"
TEST_MASKS_DIR = PROJECT_ROOT / "data" / "processed" / "test" / "masks"
UPLOAD_DIR = PROJECT_ROOT / "outputs" / "tmp_uploads"

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".nii", ".nii.gz")

TIER_COLORS = {
    "HIGH": "#D93025",
    "MODERATE": "#E37400",
    "LOW": "#1E8E3E",
    "INDETERMINATE": "#5F6368",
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
    colors = ["#D93025" if v > 0 else "#1A73E8" for v in values]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(labels, values, color=colors, height=0.6)
    ax.axvline(0, color="#3C4043", linewidth=1)
    ax.set_xlabel("TreeSHAP Impact on Stage 3-4 Log-Odds")
    ax.set_title("Top Clinical Risk Drivers (Red = Increases Risk)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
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
    rationale = result.get("triage_rationale", "")
    badge_color = TIER_COLORS.get(priority, "#5F6368")

    st.markdown(
        f"""
        <div style="padding:14px 18px;border-radius:8px;background:{badge_color}18;border-left:6px solid {badge_color};margin-bottom:16px;">
            <div style="font-size:13px;color:#5F6368;">{context_line}</div>
            <div style="font-size:22px;font-weight:700;color:{badge_color};">{banner_title}: {priority}</div>
            <div style="font-size:14px;margin-top:4px;">{rationale}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_vis, col_tab = st.columns(2, gap="large")

    vis = result.get("vision_result")
    with col_vis:
        st.subheader("Tool 1 \u2014 CT Segmentation (2.5D U-Net)")
        if vis:
            m1, m2, m3 = st.columns([1.45, 0.85, 0.95])
            m1.metric("Imaging Tier", str(vis.get("imaging_risk_tier")))
            m2.metric("Lesions", int(vis.get("lesion_count", 0)))
            m3.metric("Tumor/Liver", f"{vis.get('tumor_to_liver_ratio_pct', 0.0)}%")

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
            st.info(
                "No CT scan attached for this run. Upload a CT slice or 3D NIfTI volume "
                "to enable liver and lesion segmentation."
            )

    tab = result.get("tabular_result")
    with col_tab:
        st.subheader("Tool 2 \u2014 Cirrhosis Risk (CatBoost)")
        if tab:
            prob = float(tab.get("advanced_cirrhosis_probability", 0.0))
            group_label = str(tab.get("predicted_stage_group", "N/A")).split(" (")[0]
            t1, t2, t3 = st.columns([0.9, 1.0, 1.1])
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
            st.info(
                "No patient blood report attached. Enable **Attach Patient Blood Report** "
                "above (manual entry or 1-row .json/.csv upload) to run cirrhosis risk "
                "inference and conservative multimodal fusion."
            )

    st.divider()
    st.subheader("Tool 3 \u2014 Retrieved Clinical Guidelines (ChromaDB)")
    hits = result.get("rag_guidelines") or []
    for h in hits:
        with st.expander(f"{h['title']} (`{h['id']}` | distance={h['distance']})", expanded=True):
            st.write(h["excerpt"])

    errs = result.get("errors") or []
    if errs:
        st.warning("\n".join(errs))

    report_md = result.get("final_report", "")
    with st.expander("Full Grounded Markdown Report", expanded=False):
        st.markdown(report_md)

    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(download_stem))
    st.download_button(
        label="Download Triage Report (.md)",
        data=report_md,
        file_name=f"{safe_stem}_triage.md",
        mime="text/markdown",
        key=f"dl_report_{tab_key}",
    )

    st.caption(
        "Decision-support prototype only; not a standalone medical diagnosis. "
        "Confirm findings with hepatology and radiology specialists."
    )


def render_live_triage_tab(sample_slices: list[Path]):
    st.markdown(
        "Evaluate an uploaded CT scan on its own (**CT Imaging Only**), or attach the "
        "patient's own blood work to run **Multimodal Fusion**. Blood labs are never "
        "fabricated or auto-linked from unrelated datasets."
    )

    col_left, col_right = st.columns(2, gap="large")
    slice_names = [p.name for p in sample_slices]

    ct_image_path: str | None = None
    nifti_orientation = "canonical"

    with col_left:
        st.subheader("1. CT Imaging Input (Tool 1)")
        include_ct = st.checkbox("Include CT Scan", value=True, key="live_include_ct")
        if include_ct:
            input_mode = st.radio(
                "CT Source",
                ["Upload Image / NIfTI", "Sample Test Slice", "Local File Path"],
                horizontal=True,
                key="live_ct_source",
            )

            if input_mode == "Upload Image / NIfTI":
                uploaded = st.file_uploader(
                    "Upload CT Slice (.png/.jpg) or 3D Volume (.nii/.nii.gz)",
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
                        st.caption(f"Ready: `{safe_name}`")

            elif input_mode == "Sample Test Slice":
                if slice_names:
                    default_idx = (
                        slice_names.index("p044_z0097.png")
                        if "p044_z0097.png" in slice_names
                        else 0
                    )
                    selected_slice = st.selectbox(
                        "Select Held-Out Test Slice",
                        slice_names,
                        index=default_idx,
                        key="live_sample_slice",
                    )
                    ct_image_path = str(TEST_IMAGES_DIR / selected_slice)
                else:
                    st.warning(f"No sample PNGs found in {TEST_IMAGES_DIR}")

            else:
                raw_path = st.text_input(
                    "Local path to .nii, .nii.gz, or .png",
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
                        st.caption(f"Ready: `{p.name}`")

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
                elif lower_ct.endswith((".png", ".jpg", ".jpeg")) and input_mode != "Sample Test Slice":
                    st.warning(
                        "2D PNG/JPG inputs must be axial abdominal CTs already windowed to [-100, 200] HU. "
                        "For external hospital scans, upload raw .nii / .nii.gz volumes."
                    )

    patient_labs: dict[str, float] | None = None
    patient_ref = ""

    with col_right:
        st.subheader("2. Patient Blood Report (Tool 2 \u2014 Optional)")
        attach_labs = st.checkbox(
            "Attach Patient Blood Report",
            value=False,
            key="live_attach_labs",
            help="Leave unchecked when only a CT scan is available.",
        )

        if not attach_labs:
            st.info(
                "Blood panel omitted. Triage will run strictly on CT imaging + clinical guidelines "
                "(no synthetic or unrelated cohort labs attached)."
            )
        else:
            patient_ref = st.text_input(
                "Patient Reference / MRN (Optional)",
                placeholder="e.g., MRN-2041",
                key="live_patient_ref",
            ).strip()

            lab_entry_mode = st.radio(
                "Blood Report Input Method",
                ["Manual Lab Entry", "Upload Lab Report (.json / .csv)"],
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

                with st.expander("Physical Exam Signs & Secondary Labs", expanded=False):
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
                    "Download Sample Lab Template (.json)",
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
                        st.success(f"Loaded blood panel from `{lab_file.name}`")
                        preview = {
                            k: round(patient_labs[k], 3)
                            for k in ("Bilirubin", "Albumin", "Platelets", "SGOT", "Prothrombin", "albi_score", "apri_score")
                        }
                        st.json(preview)

    run_live = st.button("Run Live Triage", type="primary", width="stretch", key="run_live_btn")

    if run_live:
        if not ct_image_path and not patient_labs:
            st.warning("Provide a CT scan and/or attach a patient blood report before running.")
        else:
            ct_label = Path(ct_image_path).name if ct_image_path else None
            effective_id = patient_ref or (ct_label if ct_label else "Manual-Lab-Patient")
            spinner_msg = (
                "Running 3D NIfTI slice-by-slice inference & LangGraph pipeline..."
                if ct_image_path and ct_image_path.lower().endswith((".nii", ".nii.gz"))
                else "Running LangGraph triage pipeline..."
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

            if ct_label and not patient_labs:
                context_line = f"CT SCAN: <b>{ct_label}</b> | MODE: <b>CT Imaging Only (Tool 1 + RAG)</b>"
                banner_title = "CT Imaging Triage Priority"
            elif patient_labs and not ct_label:
                context_line = f"PATIENT: <b>{effective_id}</b> | MODE: <b>Clinical Labs Only (Tool 2 + RAG)</b>"
                banner_title = "Clinical Lab Triage Priority"
            else:
                context_line = f"PATIENT: <b>{effective_id}</b> | CT SCAN: <b>{ct_label}</b> | MODE: <b>Multimodal Fusion</b>"
                banner_title = "Overall Multimodal Triage Priority"

            st.session_state["live_triage_output"] = {
                "result": result,
                "context_line": context_line,
                "banner_title": banner_title,
                "download_stem": effective_id,
            }

    saved = st.session_state.get("live_triage_output")
    if saved:
        st.divider()
        render_triage_results(
            result=saved["result"],
            context_line=saved["context_line"],
            banner_title=saved["banner_title"],
            download_stem=saved["download_stem"],
            tab_key="live",
        )


def render_case_studies_tab():
    st.info(
        "**Paired Multimodal Simulation Showcase:** Public CT segmentation datasets (LiTS, CHAOS) "
        "and cirrhosis blood-panel cohorts do not share patient IDs. The clinical vignettes below pair "
        "real held-out CT slices with curated blood-panel profiles to demonstrate live 3-tool execution "
        "(2.5D U-Net + Platt-Calibrated CatBoost/TreeSHAP + ChromaDB RAG) and conservative max-tier fusion."
    )

    demo_slices = find_demo_slices()
    tumor_slice = demo_slices.get("tumor")
    healthy_slice = demo_slices.get("healthy")

    if not tumor_slice or not healthy_slice:
        st.warning(f"No held-out test slices found in `{TEST_IMAGES_DIR}` to run demo vignettes.")
        return

    vignettes = {
        "Case 1: Silent Focal Lesion + Normal Labs (CT: HIGH | Labs: LOW -> HIGH)": {
            "id": "SIM-CASE-01",
            "ct_path": str(tumor_slice),
            "labs": build_lab_record(REFERENCE_HEALTHY_LABS),
            "description": (
                "Simulates a focal hepatic mass with normal liver function tests. "
                "Demonstrates why conservative max-tier fusion prevents normal labs from downgrading a suspicious CT lesion."
            ),
        },
        "Case 2: Clean CT + Advanced Cirrhosis (CT: LOW | Labs: HIGH -> HIGH)": {
            "id": "SIM-CASE-02",
            "ct_path": str(healthy_slice),
            "labs": build_lab_record(HIGH_RISK_CIRRHOSIS_LABS),
            "description": (
                "Simulates advanced Stage 3-4 cirrhosis without a visible focal tumor yet. "
                "Demonstrates why a clear CT never suppresses high-priority precancerous cirrhosis surveillance."
            ),
        },
        "Case 3: Concordant High-Risk (CT: HIGH | Labs: HIGH -> HIGH)": {
            "id": "SIM-CASE-03",
            "ct_path": str(tumor_slice),
            "labs": build_lab_record(HIGH_RISK_CIRRHOSIS_LABS),
            "description": (
                "Simulates a focal hepatic lesion on a background of decompensated cirrhosis, "
                "triggering urgent multidisciplinary tumor-board escalation."
            ),
        },
        "Case 4: Concordant Low-Risk Baseline (CT: LOW | Labs: LOW -> LOW)": {
            "id": "SIM-CASE-04",
            "ct_path": str(healthy_slice),
            "labs": build_lab_record(REFERENCE_HEALTHY_LABS),
            "description": (
                "Simulates a clean liver CT paired with healthy liver function labs, "
                "confirming specificity with zero false escalation."
            ),
        },
    }

    selected_name = st.selectbox(
        "Select Clinical Vignette",
        list(vignettes.keys()),
        index=0,
        key="demo_vignette_select",
    )
    case = vignettes[selected_name]
    st.caption(
        f"{case['description']}  \n"
        f"**Paired Inputs:** CT Slice `{Path(case['ct_path']).name}` + "
        f"Bilirubin `{case['labs']['Bilirubin']}`, Albumin `{case['labs']['Albumin']}`, "
        f"Platelets `{case['labs']['Platelets']}`, SGOT `{case['labs']['SGOT']}`"
    )

    if st.button("Run Selected Case Study", type="primary", width="stretch", key="run_demo_btn"):
        with st.spinner("Running live 3-tool LangGraph pipeline on selected vignette..."):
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
                f"VIGNETTE: <b>{case['id']}</b> | CT SLICE: <b>{Path(case['ct_path']).name}</b> | "
                f"<i>Simulated Multimodal Pair</i>"
            ),
            "banner_title": "Overall Multimodal Triage Priority",
            "download_stem": case["id"],
        }

    saved_demo = st.session_state.get("demo_triage_output")
    if saved_demo:
        st.divider()
        render_triage_results(
            result=saved_demo["result"],
            context_line=saved_demo["context_line"],
            banner_title=saved_demo["banner_title"],
            download_stem=saved_demo["download_stem"],
            tab_key="demo",
        )


def main():
    st.set_page_config(
        page_title="Liver Pre-Cancer Multimodal Triage Agent",
        layout="wide",
    )
    st.title("Liver Pre-Cancer Multidisciplinary Triage Agent")
    st.caption(
        "LangGraph Orchestrator | Tool 1: 2.5D U-Net (ResNet34) | "
        "Tool 2: Platt-Calibrated CatBoost + TreeSHAP | Tool 3: ChromaDB Guideline RAG"
    )

    with st.sidebar:
        st.header("System Architecture")
        st.markdown(
            """
            - **Tool 1 (Vision):** 2.5D ResNet34 U-Net supporting 2D windowed CT slices & 3D NIfTI volumes (`.nii`/`.nii.gz`)
            - **Tool 2 (Clinical):** Platt-calibrated CatBoost + TreeSHAP with live ALBI/APRI biomarkers
            - **Tool 3 (Guidelines):** ChromaDB vector RAG over AASLD / LI-RADS / EASL guidance
            - **Fusion Policy:** Conservative `max(Imaging_Tier, Clinical_Tier)` via LangGraph
            """
        )
        st.divider()
        st.subheader("Clinical Data Policy")
        st.caption(
            "In **Live Triage**, uploading a CT scan never attaches synthetic or unrelated cohort "
            "blood labs. In hospital deployments, both modalities bind automatically via a single "
            "Patient MRN across PACS and EHR/FHIR."
        )

    sample_slices = sorted(TEST_IMAGES_DIR.glob("*.png")) if TEST_IMAGES_DIR.exists() else []

    tab_live, tab_demo = st.tabs(
        ["Live Triage (CT & Optional Blood Report)", "Multimodal Case Studies (Demo)"]
    )
    with tab_live:
        render_live_triage_tab(sample_slices)
    with tab_demo:
        render_case_studies_tab()


if __name__ == "__main__":
    main()
