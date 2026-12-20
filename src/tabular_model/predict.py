import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from features import MODEL_FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, encode_and_engineer_features

TABULAR_MODEL_DIR = Path("models/tabular")
DEFAULT_MODEL_PATH = TABULAR_MODEL_DIR / "champion_tabular.joblib"
DEFAULT_CONFIG_PATH = TABULAR_MODEL_DIR / "champion_tabular_config.json"
DEFAULT_OUT_DIR = Path("outputs/tabular_predictions")


def extract_sample_shap(shap_vals: Any, n_features: int) -> np.ndarray:
    """Normalize TreeSHAP output to a 1D vector of length n_features for the positive class."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            arr = arr[:, :, 1]

    if arr.ndim == 2:
        return arr[0]
    if arr.ndim == 1 and arr.shape[0] == n_features:
        return arr
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def classify_clinical_risk(prob: float, missing_raw_count: int) -> tuple[str, str]:
    """Convert calibrated Stage 3-4 probability into a deterministic triage tier and note."""
    if prob >= 0.75:
        tier = "HIGH"
        note = "High probability of advanced fibrosis/cirrhosis (Stage 3-4); prioritize hepatology escalation and surveillance imaging."
    elif prob >= 0.55:
        tier = "MODERATE"
        note = "Moderate pre-cancer fibrosis risk; correlate with CT segmentation findings and repeat LFT/coagulation panel."
    else:
        tier = "LOW"
        note = "Lower probability of advanced cirrhosis on baseline markers; interpret alongside CT findings and clinical history."

    if missing_raw_count >= 5:
        note += f" Note: {missing_raw_count} raw clinical inputs were missing, so confidence may shift with a full panel."
    return tier, note

from sklearn.linear_model import LogisticRegression


class PlattCalibratedModel:
    """Required for joblib to unpickle champion_tabular.joblib saved from train.py."""

    def __init__(self, base_model, calibrator: LogisticRegression):
        self.base_model = base_model
        self.calibrator = calibrator

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_p = self.base_model.predict_proba(X)[:, 1]
        cal_p = self.calibrator.predict_proba(self._to_logits(raw_p))[:, 1]
        return np.column_stack([1.0 - cal_p, cal_p])

    
class CirrhosisRiskTool:
    """Tool 2 wrapper around the calibrated GBDT champion + TreeSHAP explainer."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ):
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Champion tabular model not found: {self.model_path}. Run src/tabular_model/train.py first."
            )

        self.model = joblib.load(self.model_path)
        self.model_name = "champion_gbdt"
        self.feature_columns = list(MODEL_FEATURE_COLUMNS)

        if self.config_path.exists():
            cfg = json.loads(self.config_path.read_text())
            self.model_name = cfg.get("champion_model", self.model_name)
            self.feature_columns = cfg.get("feature_columns", self.feature_columns)

        base_estimator = getattr(self.model, "base_model", self.model)
        self.explainer = shap.TreeExplainer(base_estimator)

    def predict_patient(
        self,
        patient_data: dict[str, Any],
        top_k_drivers: int = 6,
    ) -> dict[str, Any]:
        """Score a single patient dict (raw labs/signs, with optional engineered fields) + SHAP."""
        raw_df = pd.DataFrame([patient_data])
        engineered_df = encode_and_engineer_features(raw_df)
        X = engineered_df[self.feature_columns]

        prob_advanced = float(self.model.predict_proba(X)[0, 1])

        shap_raw = self.explainer.shap_values(X)
        shap_vec = extract_sample_shap(shap_raw, len(self.feature_columns))

        drivers = []
        for feat, val in zip(self.feature_columns, shap_vec):
            raw_val = X.iloc[0][feat]
            drivers.append(
                {
                    "feature": feat,
                    "value": None if pd.isna(raw_val) else round(float(raw_val), 4),
                    "shap_impact": round(float(val), 4),
                    "direction": "increases_risk" if val > 0 else "decreases_risk",
                }
            )

        drivers.sort(key=lambda item: abs(item["shap_impact"]), reverse=True)
        top_drivers = drivers[:top_k_drivers]

        missing_raw = [col for col in RAW_FEATURE_COLUMNS if pd.isna(X.iloc[0][col])]
        risk_tier, clinical_note = classify_clinical_risk(prob_advanced, len(missing_raw))

        engineered_summary = {
            "albi_score": None if pd.isna(X.iloc[0].get("albi_score")) else round(float(X.iloc[0]["albi_score"]), 4),
            "apri_score": None if pd.isna(X.iloc[0].get("apri_score")) else round(float(X.iloc[0]["apri_score"]), 4),
            "bilirubin_albumin_ratio": (
                None
                if pd.isna(X.iloc[0].get("bilirubin_albumin_ratio"))
                else round(float(X.iloc[0]["bilirubin_albumin_ratio"]), 4)
            ),
            "symptom_sign_count": (
                None if pd.isna(X.iloc[0].get("symptom_sign_count")) else float(X.iloc[0]["symptom_sign_count"])
            ),
        }

        return {
            "status": "success",
            "tool": "cirrhosis_tabular_risk",
            "model_info": {
                "champion_model": self.model_name,
                "model_path": str(self.model_path),
                "calibration": "platt_sigmoid",
            },
            "patient_id": patient_data.get("patient_id"),
            "advanced_cirrhosis_probability": round(prob_advanced, 4),
            "predicted_stage_group": "Stage 3-4 (Advanced)" if prob_advanced >= 0.65 else "Stage 1-2 (Early)",
            "clinical_risk_tier": risk_tier,
            "engineered_biomarkers": engineered_summary,
            "missing_raw_features": missing_raw,
            "top_shap_drivers": top_drivers,
            "clinical_summary": clinical_note,
        }

    def predict_from_csv_row(self, csv_path: str | Path, row_index: int = 0) -> dict[str, Any]:
        """Score a specific row from cirrhosis_test.csv or cirrhosis_train.csv."""
        df = pd.read_csv(csv_path)
        if row_index < 0 or row_index >= len(df):
            raise IndexError(f"row_index {row_index} out of range for dataset with {len(df)} rows.")
        row_dict = df.iloc[row_index].to_dict()
        return self.predict_patient(row_dict)


def main():
    parser = argparse.ArgumentParser(
        description="Tool 2: Run calibrated GBDT + TreeSHAP inference on a cirrhosis patient."
    )
    parser.add_argument(
        "--csv",
        default="data/processed/tabular/cirrhosis_test.csv",
        help="CSV containing patient features (used when --json-input is omitted)",
    )
    parser.add_argument("--row-index", type=int, default=0, help="Row index inside --csv")
    parser.add_argument(
        "--json-input",
        type=str,
        default=None,
        help="Optional JSON string or path to JSON file with patient lab/exam fields",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory to save JSON report")
    args = parser.parse_args()

    tool = CirrhosisRiskTool()

    if args.json_input:
        json_path = Path(args.json_input)
        payload = json.loads(json_path.read_text()) if json_path.exists() else json.loads(args.json_input)
        result = tool.predict_patient(payload)
        tag = f"patient_{result.get('patient_id') or 'custom'}"
    else:
        result = tool.predict_from_csv_row(args.csv, row_index=args.row_index)
        tag = f"test_row_{args.row_index}_pid_{result.get('patient_id')}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{tag}_risk_report.json"
    report_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    print(f"\nSaved JSON report to: {report_path}")


if __name__ == "__main__":
    main()