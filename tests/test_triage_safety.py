import inspect
import io
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src" / "agent") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src" / "agent"))

import app as clinical_app
import src.agent.graph as graph_mod
from src.agent.pdf_report import build_triage_pdf_bytes
from src.agent.rag_guidelines import SEED_GUIDELINES
import src.vision_model.weights as weights_mod


class _FakeUpload(io.BytesIO):
    """Minimal UploadedFile double matching Streamlit's .name and .getvalue() API."""

    def __init__(self, content: bytes, name: str):
        super().__init__(content)
        self.name = name


def _locate_fusion_node():
    """Find the production triage-fusion node in src/agent/graph.py."""
    for _, fn in inspect.getmembers(graph_mod, inspect.isfunction):
        if fn.__module__ != graph_mod.__name__:
            continue
        try:
            src = inspect.getsource(fn)
        except OSError:
            continue
        if "overall_triage_priority" in src:
            return fn
    raise AssertionError(
        "Could not locate a fusion node computing 'overall_triage_priority' in src/agent/graph.py."
    )


def _mock_vision(tier: str) -> dict:
    has_lesion = tier == "HIGH"
    return {
        "imaging_risk_tier": tier,
        "liver_detected": True,
        "liver_area_pixels": 12400,
        "tumor_detected": has_lesion,
        "lesion_count": 2 if has_lesion else 0,
        "tumor_area_pixels": 601 if has_lesion else 0,
        "tumor_to_liver_ratio_pct": 4.85 if has_lesion else 0.0,
        "max_tumor_probability": 0.91 if has_lesion else 0.04,
        "input_type": "2d_slice",
        "input_path": "synthetic_slice.png",
        "overlay_path": None,
        "model_info": {"encoder": "resnet34", "device": "cpu"},
        "clinical_summary": f"Mock CT imaging assessment ({tier}).",
    }


def _mock_tabular(tier: str) -> dict:
    prob_map = {"HIGH": 0.84, "MODERATE": 0.48, "LOW": 0.09, "INDETERMINATE": 0.0}
    return {
        "clinical_risk_tier": tier,
        "advanced_cirrhosis_probability": prob_map.get(tier, 0.0),
        "predicted_stage_group": (
            "Stage 3-4 (Advanced)" if tier == "HIGH" else "Stage 1-2 (Early)"
        ),
        "engineered_biomarkers": {
            "albi_score": -1.28 if tier == "HIGH" else -2.82,
            "apri_score": 2.65 if tier == "HIGH" else 0.25,
            "bilirubin_albumin_ratio": 1.12 if tier == "HIGH" else 0.15,
            "symptom_sign_count": 4.0 if tier == "HIGH" else 0.0,
        },
        "top_shap_drivers": [
            {
                "feature": "Hepatomegaly",
                "value": 1.0,
                "shap_impact": 0.42,
                "direction": "increases risk",
            },
            {
                "feature": "Albumin",
                "value": 2.85,
                "shap_impact": 0.29,
                "direction": "increases risk",
            },
        ],
        "missing_raw_features": [],
        "model_info": {"champion_model": "catboost"},
        "clinical_summary": f"Mock hepatology lab assessment ({tier}).",
    }


def _run_fusion(vision_result: dict | None, tabular_result: dict | None) -> dict:
    fusion_fn = _locate_fusion_node()
    state = {
        "patient_id": "SAFETY-TEST",
        "ct_image_path": "synthetic_slice.png" if vision_result else None,
        "nifti_orientation": "canonical",
        "patient_labs": clinical_app.REFERENCE_HEALTHY_LABS if tabular_result else None,
        "vision_result": vision_result,
        "tabular_result": tabular_result,
        "rag_guidelines": [],
        "errors": [],
    }
    out = fusion_fn(state)
    assert isinstance(out, dict)
    assert "overall_triage_priority" in out
    return out


class TestMultimodalEscalationQuadrants:
    """Verify conservative max(Imaging_Tier, Clinical_Tier) escalation safety."""

    @pytest.mark.parametrize(
        "scenario,vision_tier,clinical_tier,expected_priority",
        [
            ("Q1_silent_lesion_normal_labs", "HIGH", "LOW", "HIGH"),
            ("Q2_clear_ct_advanced_cirrhosis", "LOW", "HIGH", "HIGH"),
            ("Q3_concordant_high_risk", "HIGH", "HIGH", "HIGH"),
            ("Q4_concordant_low_risk", "LOW", "LOW", "LOW"),
            ("moderate_imaging_escalates_over_low_labs", "MODERATE", "LOW", "MODERATE"),
            ("moderate_labs_escalates_over_low_imaging", "LOW", "MODERATE", "MODERATE"),
            ("high_imaging_overrides_moderate_labs", "HIGH", "MODERATE", "HIGH"),
            ("high_labs_overrides_moderate_imaging", "MODERATE", "HIGH", "HIGH"),
        ],
    )
    def test_conservative_max_tier_fusion(
        self, scenario, vision_tier, clinical_tier, expected_priority
    ):
        out = _run_fusion(_mock_vision(vision_tier), _mock_tabular(clinical_tier))
        assert out["overall_triage_priority"] == expected_priority, (
            f"{scenario}: expected {expected_priority}, got {out['overall_triage_priority']}"
        )
        assert out.get("triage_rationale"), f"{scenario}: missing triage_rationale"


class TestSingleModalityExecution:
    """Verify unpaired modalities run independently without fabricating missing data."""

    @pytest.mark.parametrize("tier", ["HIGH", "MODERATE", "LOW"])
    def test_ct_only_preserves_imaging_tier_without_labs(self, tier):
        out = _run_fusion(_mock_vision(tier), None)
        assert out["overall_triage_priority"] == tier
        assert out.get("tabular_result") is None

    @pytest.mark.parametrize("tier", ["HIGH", "MODERATE", "LOW"])
    def test_labs_only_preserves_clinical_tier_without_ct(self, tier):
        out = _run_fusion(None, _mock_tabular(tier))
        assert out["overall_triage_priority"] == tier
        assert out.get("vision_result") is None

    def test_missing_both_modalities_returns_indeterminate(self):
        out = _run_fusion(None, None)
        assert out["overall_triage_priority"] == "INDETERMINATE"


class TestBiomarkerMathAndLabParsing:
    """Verify hepatology biomarker equations, clamping guards, and file upload parsing."""

    def test_healthy_baseline_biomarkers(self):
        rec = clinical_app.build_lab_record(clinical_app.REFERENCE_HEALTHY_LABS)
        expected_albi = 0.66 * math.log10(0.6 * 17.104) - 0.085 * (4.1 * 10.0)
        expected_apri = ((28.0 / 40.0) / 285.0) * 100.0
        expected_ratio = 0.6 / 4.1

        assert math.isclose(rec["albi_score"], expected_albi, rel_tol=1e-6)
        assert math.isclose(rec["apri_score"], expected_apri, rel_tol=1e-6)
        assert math.isclose(rec["bilirubin_albumin_ratio"], expected_ratio, rel_tol=1e-6)
        assert rec["albi_score"] <= -2.60  # ALBI Grade 1
        assert rec["apri_score"] < 0.50    # Low fibrosis risk
        assert rec["symptom_sign_count"] == 0.0

    def test_high_risk_cirrhosis_biomarkers(self):
        rec = clinical_app.build_lab_record(clinical_app.HIGH_RISK_CIRRHOSIS_LABS)
        expected_albi = 0.66 * math.log10(3.2 * 17.104) - 0.085 * (2.85 * 10.0)
        expected_apri = ((122.0 / 40.0) / 115.0) * 100.0

        assert math.isclose(rec["albi_score"], expected_albi, rel_tol=1e-6)
        assert math.isclose(rec["apri_score"], expected_apri, rel_tol=1e-6)
        assert rec["albi_score"] > -1.39   # ALBI Grade 3
        assert rec["apri_score"] > 2.0     # High cirrhosis probability
        assert rec["symptom_sign_count"] == 4.0

    def test_zero_and_invalid_values_clamp_safely(self):
        rec = clinical_app.build_lab_record(
            {
                "Bilirubin": 0.0,
                "Albumin": 0.0,
                "Platelets": -5.0,
                "SGOT": 0.0,
                "Ascites": "bad-value",
            }
        )
        assert math.isfinite(rec["albi_score"])
        assert math.isfinite(rec["apri_score"])
        assert math.isfinite(rec["bilirubin_albumin_ratio"])
        assert rec["symptom_sign_count"] == 0.0

    def test_json_and_csv_lab_upload_parsing(self):
        raw_json = json.dumps(clinical_app.HIGH_RISK_CIRRHOSIS_LABS).encode("utf-8")
        parsed_json, err_json = clinical_app.parse_uploaded_lab_file(
            _FakeUpload(raw_json, "patient.json")
        )
        assert err_json is None
        assert parsed_json is not None
        assert parsed_json["symptom_sign_count"] == 4.0

        csv_body = "Bilirubin,Albumin,Platelets,SGOT\n2.4,3.0,120,95\n".encode("utf-8")
        parsed_csv, err_csv = clinical_app.parse_uploaded_lab_file(
            _FakeUpload(csv_body, "patient.csv")
        )
        assert err_csv is None
        assert parsed_csv is not None
        assert math.isclose(parsed_csv["Bilirubin"], 2.4)
        assert math.isclose(parsed_csv["bilirubin_albumin_ratio"], 2.4 / 3.0, rel_tol=1e-6)

    def test_rejects_empty_csv_and_unsupported_extension(self):
        _, err_empty = clinical_app.parse_uploaded_lab_file(
            _FakeUpload(b"Bilirubin,Albumin\n", "empty.csv")
        )
        assert err_empty is not None

        _, err_ext = clinical_app.parse_uploaded_lab_file(
            _FakeUpload(b"plain text", "notes.txt")
        )
        assert err_ext is not None


class TestPDFReportAndDeploymentGuards:
    """Verify PDF report generation, weights download guard, RAG seeds, and Linux cloud deps."""

    @pytest.mark.parametrize("priority", ["HIGH", "MODERATE", "LOW", "INDETERMINATE"])
    def test_pdf_report_renders_valid_bytes_for_all_tiers(self, priority):
        pdf_bytes = build_triage_pdf_bytes(
            result={
                "overall_triage_priority": priority,
                "triage_rationale": f"Priority {priority} \u2014 ALBI \u2264 -2.60.",
                "vision_result": _mock_vision(priority) if priority != "INDETERMINATE" else None,
                "tabular_result": _mock_tabular(priority) if priority != "INDETERMINATE" else None,
                "rag_guidelines": [
                    {
                        "id": SEED_GUIDELINES[0]["id"],
                        "title": SEED_GUIDELINES[0]["title"],
                        "distance": 0.21,
                        "excerpt": SEED_GUIDELINES[0]["text"],
                    }
                ],
            },
            patient_ref=f"CI-{priority}",
            context_text=f"PATIENT: <b>CI-{priority}</b> &nbsp;\u00b7&nbsp; WORKFLOW: <b>CI</b>",
            banner_title="Multimodal Triage Assessment",
            project_root=PROJECT_ROOT,
        )
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 1500

    def test_weights_guard_reuses_valid_file_and_rejects_truncated_download(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(weights_mod, "MIN_VALID_BYTES", 32)
        existing = tmp_path / "champion_unet.pth"
        existing.write_bytes(b"0" * 64)
        assert weights_mod.ensure_champion_weights(existing) == existing

        class _TinyResponse:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, n=-1):
                return self._buf.read(n)

        monkeypatch.setattr(
            weights_mod.urllib.request,
            "urlopen",
            lambda req, timeout=120: _TinyResponse(b"<html>404</html>"),
        )
        missing = tmp_path / "missing_weights.pth"
        with pytest.raises(RuntimeError, match="too small"):
            weights_mod.ensure_champion_weights(missing, url="https://example.test/404.pth")
        assert not missing.exists()
        assert not missing.with_suffix(".pth.part").exists()

    def test_rag_seed_guidelines_integrity(self):
        ids = [doc["id"] for doc in SEED_GUIDELINES]
        assert len(ids) >= 4
        assert len(ids) == len(set(ids))
        for doc in SEED_GUIDELINES:
            assert doc["title"].strip()
            assert len(doc["text"].strip()) > 40

    def test_linux_cloud_requirements_guard(self):
        req_lines = [
            ln.strip().lower()
            for ln in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert any(ln.startswith("opencv-python-headless") for ln in req_lines)
        assert not any(ln.startswith("opencv-python>=") or ln == "opencv-python" for ln in req_lines)
        assert any(ln.startswith("fpdf2") for ln in req_lines)
