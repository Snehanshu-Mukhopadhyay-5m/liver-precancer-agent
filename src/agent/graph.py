import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

try:
    from rag_guidelines import GuidelineRAGTool
except ImportError:
    from src.agent.rag_guidelines import GuidelineRAGTool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TIER_RANK = {"INDETERMINATE": 0, "LOW": 1, "LOW_BORDERLINE": 1, "MODERATE": 2, "HIGH": 3}


class AgentState(TypedDict, total=False):
    patient_id: str | int | None
    ct_image_path: str | None
    nifti_orientation: str | None
    patient_labs: dict[str, Any] | None
    run_vision: bool
    run_tabular: bool
    vision_result: dict[str, Any] | None
    tabular_result: dict[str, Any] | None
    rag_guidelines: list[dict[str, Any]]
    overall_triage_priority: str
    triage_rationale: str
    errors: list[str]
    final_report: str


def _load_symbol(module_path: Path, module_name: str, attr_name: str):
    if str(module_path.parent) not in sys.path:
        sys.path.insert(0, str(module_path.parent))
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, attr_name)


def _compute_overall_triage(
    vis: dict[str, Any] | None,
    tab: dict[str, Any] | None,
) -> tuple[str, str]:
    """Conservative safety-first fusion: highest valid risk tier across modalities wins."""
    signals: list[tuple[str, str]] = []
    if vis:
        v_tier = str(vis.get("imaging_risk_tier", "INDETERMINATE")).upper()
        if v_tier in TIER_RANK:
            signals.append(("CT Imaging", v_tier))
    if tab:
        t_tier = str(tab.get("clinical_risk_tier", "INDETERMINATE")).upper()
        if t_tier in TIER_RANK:
            signals.append(("Clinical Panel", t_tier))

    if not signals:
        return "INDETERMINATE", "No valid modality risk scores available."

    overall_tier = max((tier for _, tier in signals), key=lambda t: TIER_RANK[t])
    rationale = " | ".join(f"{src}: {tier}" for src, tier in signals)
    return overall_tier, f"Conservative max-tier fusion ({rationale})"


def route_inputs(state: AgentState) -> dict[str, Any]:
    has_ct = bool(state.get("ct_image_path"))
    has_labs = bool(state.get("patient_labs"))
    errors = list(state.get("errors") or [])
    if not has_ct and not has_labs:
        errors.append("No CT image path or clinical lab dictionary provided.")
    return {
        "run_vision": has_ct,
        "run_tabular": has_labs,
        "errors": errors,
    }


def next_after_route(state: AgentState) -> str:
    if state.get("run_vision"):
        return "vision"
    if state.get("run_tabular"):
        return "tabular"
    return "rag"


def run_vision_tool(state: AgentState) -> dict[str, Any]:
    errors = list(state.get("errors") or [])
    ct_path = Path(state["ct_image_path"])  # type: ignore[arg-type]
    if not ct_path.exists():
        errors.append(f"CT image not found: {ct_path}")
        return {"vision_result": None, "errors": errors}

    try:
        vision_cls = _load_symbol(
            PROJECT_ROOT / "src" / "vision_model" / "predict.py",
            "vision_predict_tool",
            "LiverVisionTool",
        )
        orientation = str(state.get("nifti_orientation") or "canonical")
        result = vision_cls().predict(str(ct_path), orientation=orientation)
        return {"vision_result": result}
    except Exception as exc:
        errors.append(f"Tool 1 (vision) failed: {exc}")
        return {"vision_result": None, "errors": errors}


def next_after_vision(state: AgentState) -> str:
    return "tabular" if state.get("run_tabular") else "rag"


def run_tabular_tool(state: AgentState) -> dict[str, Any]:
    errors = list(state.get("errors") or [])
    labs = dict(state["patient_labs"] or {})
    if state.get("patient_id") is not None and "patient_id" not in labs:
        labs["patient_id"] = state["patient_id"]

    try:
        tabular_cls = _load_symbol(
            PROJECT_ROOT / "src" / "tabular_model" / "predict.py",
            "tabular_predict_tool",
            "CirrhosisRiskTool",
        )
        main_mod = sys.modules.get("__main__")
        tabular_mod = sys.modules.get("tabular_predict_tool")
        platt_cls = getattr(tabular_mod, "PlattCalibratedModel", None) if tabular_mod else None
        if main_mod is not None and platt_cls is not None and not hasattr(main_mod, "PlattCalibratedModel"):
            setattr(main_mod, "PlattCalibratedModel", platt_cls)

        result = tabular_cls().predict_patient(labs)
        return {"tabular_result": result}
    except Exception as exc:
        errors.append(f"Tool 2 (tabular) failed: {exc}")
        return {"tabular_result": None, "errors": errors}


def retrieve_rag_node(state: AgentState) -> dict[str, Any]:
    query_parts = ["liver pre-cancer cirrhosis HCC surveillance"]
    tab = state.get("tabular_result") or {}
    vis = state.get("vision_result") or {}

    if tab:
        query_parts.append(f"fibrosis ALBI APRI risk tier {tab.get('clinical_risk_tier', '')}")
        if tab.get("missing_raw_features"):
            query_parts.append("incomplete lab panel missing values")
    if vis:
        query_parts.append(f"CT lesion segmentation imaging tier {vis.get('imaging_risk_tier', '')}")
        if vis.get("tumor_detected"):
            query_parts.append("positive hepatic lesion multiphasic CT MRI tumor board")

    rag = GuidelineRAGTool()
    hits = rag.retrieve(" ".join(query_parts), n_results=3)
    return {"rag_guidelines": hits}


def synthesize_report(state: AgentState) -> dict[str, Any]:
    """Deterministic grounded report builder with conservative multimodal triage fusion."""
    vis = state.get("vision_result")
    tab = state.get("tabular_result")
    overall_tier, triage_rationale = _compute_overall_triage(vis, tab)

    lines = [
        "# Liver Pre-Cancer Multidisciplinary Triage Summary",
        f"**Patient ID:** {state.get('patient_id', 'N/A')}",
        f"**Overall Multimodal Triage Priority:** {overall_tier}",
        f"**Fusion Basis:** {triage_rationale}",
        "",
    ]

    if vis:
        m_info = vis.get("model_info") or {}
        slice_name = Path(vis.get("input_path") or "unknown").name
        lines.extend(
            [
                f"## Tool 1 — CT Segmentation Evidence (2.5D U-Net | {m_info.get('encoder', 'CNN').upper()} on {m_info.get('device', 'cpu').upper()})",
                f"- **Scan Slice:** `{slice_name}` ({vis.get('input_type', '2.5d_slice')})",
                f"- **Imaging Risk Tier:** {vis.get('imaging_risk_tier')}",
                f"- **Liver Detected:** {vis.get('liver_detected')} ({vis.get('liver_area_pixels')} px)",
                f"- **Tumor Detected:** {vis.get('tumor_detected')} ({vis.get('lesion_count')} lesion(s), {vis.get('tumor_area_pixels')} px)",
                f"- **Tumor-to-Liver Ratio:** {vis.get('tumor_to_liver_ratio_pct')}% | **Max Lesion Prob:** {vis.get('max_tumor_probability')}",
                f"- **Overlay Saved:** `{vis.get('overlay_path')}`",
                f"- **Summary:** {vis.get('clinical_summary', '')}",
                "",
            ]
        )

    if tab:
        model_name = (tab.get("model_info") or {}).get("champion_model", "GBDT").upper()
        lines.extend(
            [
                f"## Tool 2 — Clinical Fibrosis & Cirrhosis Risk ({model_name} + TreeSHAP)",
                f"- **Calibrated Stage 3–4 Probability:** {tab.get('advanced_cirrhosis_probability')}",
                f"- **Predicted Group:** {tab.get('predicted_stage_group')}",
                f"- **Risk Tier:** {tab.get('clinical_risk_tier')}",
                f"- **Biomarkers:** `{json.dumps(tab.get('engineered_biomarkers', {}))}`",
                f"- **Summary:** {tab.get('clinical_summary', '')}",
            ]
        )

        missing = tab.get("missing_raw_features") or []
        if missing:
            lines.append(f"- **Missing Lab Inputs ({len(missing)}):** `{', '.join(missing)}`")

        drivers = tab.get("top_shap_drivers") or []
        if drivers:
            lines.append("- **Top TreeSHAP Drivers:**")
            for d in drivers[:5]:
                sign = "+" if d["shap_impact"] > 0 else ""
                lines.append(
                    f"  - `{d['feature']}` = {d['value']} ({sign}{d['shap_impact']} | {d['direction']})"
                )

        lines.append("")

    hits = state.get("rag_guidelines") or []
    if hits:
        lines.append("## Tool 3 — Retrieved Guideline Excerpts (ChromaDB)")
        for h in hits:
            lines.append(f"- **{h['title']}** (`{h['id']}`): {h['excerpt']}")
        lines.append("")

    errs = state.get("errors") or []
    if errs:
        lines.append("## Execution Notes / Warnings")
        for e in errs:
            lines.append(f"- {e}")
        lines.append("")

    lines.append(
        "> *Decision-support prototype only; not a standalone medical diagnosis. "
        "Confirm findings with hepatology and radiology specialists.*"
    )
    return {
        "overall_triage_priority": overall_tier,
        "triage_rationale": triage_rationale,
        "final_report": "\n".join(lines),
    }


def build_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("route", route_inputs)
    builder.add_node("vision", run_vision_tool)
    builder.add_node("tabular", run_tabular_tool)
    builder.add_node("rag", retrieve_rag_node)
    builder.add_node("synthesize", synthesize_report)

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route",
        next_after_route,
        {"vision": "vision", "tabular": "tabular", "rag": "rag"},
    )
    builder.add_conditional_edges(
        "vision",
        next_after_vision,
        {"tabular": "tabular", "rag": "rag"},
    )
    builder.add_edge("tabular", "rag")
    builder.add_edge("rag", "synthesize")
    builder.add_edge("synthesize", END)
    return builder.compile()


def main():
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Run Phase 4 LangGraph liver triage agent.")
    parser.add_argument("--ct-image", type=str, default=None, help="Optional CT slice PNG path")
    parser.add_argument(
        "--csv",
        type=str,
        default="data/processed/tabular/cirrhosis_test.csv",
        help="Optional patient CSV for Tool 2",
    )
    parser.add_argument("--row-index", type=int, default=0, help="Row index in --csv")
    parser.add_argument("--no-tabular", action="store_true", help="Skip Tool 2")
    args = parser.parse_args()

    labs = None
    patient_id = None
    if not args.no_tabular and Path(args.csv).exists():
        df = pd.read_csv(args.csv)
        labs = df.iloc[args.row_index].to_dict()
        patient_id = labs.get("patient_id")

    graph = build_agent_graph()
    result = graph.invoke(
        {
            "patient_id": patient_id,
            "ct_image_path": args.ct_image,
            "patient_labs": labs,
        }
    )

    out_path = PROJECT_ROOT / "outputs" / "agent_reports" / f"patient_{patient_id}_triage.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result["final_report"], encoding="utf-8")
    print(result["final_report"])
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()