import json
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from features import MODEL_FEATURE_COLUMNS

DATA_DIR = Path("data/processed/tabular")
OUT_DIR = Path("models/tabular")
RANDOM_STATE = 42
N_SPLITS = 5


def build_model(name: str, scale_pos_weight: float):
    """Return a regularized GBDT configured for small clinical tabular data (~329 train rows)."""
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=7,
            max_depth=3,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    if name == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=120,
            learning_rate=0.04,
            max_depth=3,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=4,
        )

    if name == "catboost":
        return CatBoostClassifier(
            loss_function="Logloss",
            iterations=200,
            learning_rate=0.04,
            depth=4,
            l2_leaf_reg=5.0,
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
        )

    raise ValueError(f"Unknown model name: {name}")


class PlattCalibratedModel:
    """
    Lightweight Platt (sigmoid) calibrator around any GBDT.
    Keeps `base_model` directly accessible for exact shap.TreeExplainer
    and avoids scikit-learn version tag conflicts with CatBoost/XGBoost.
    """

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


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.50) -> dict[str, float]:
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def extract_binary_shap(shap_vals: np.ndarray | list) -> np.ndarray:
    """Normalize SHAP output across versions to 2D (n_samples, n_features) for class 1."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def evaluate_and_fit_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: StratifiedKFold,
    scale_pos_weight: float,
) -> tuple[PlattCalibratedModel, dict[str, float]]:
    """Run out-of-fold CV, fit Platt calibrator on OOF logits, and refit base model on full train."""
    oof_raw = np.zeros(len(X_train), dtype=np.float64)

    for tr_idx, va_idx in cv.split(X_train, y_train):
        fold_model = build_model(name, scale_pos_weight)
        fold_model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_raw[va_idx] = fold_model.predict_proba(X_train.iloc[va_idx])[:, 1]

    # Fit Platt calibrator on unbiased out-of-fold logits
    oof_logits = PlattCalibratedModel._to_logits(oof_raw)
    calibrator = LogisticRegression(C=1.0, max_iter=1000)
    calibrator.fit(oof_logits, y_train)
    oof_cal = calibrator.predict_proba(oof_logits)[:, 1]

    cv_metrics = compute_metrics(y_train, oof_cal)

    # Fit final base model on all 329 training patients
    full_model = build_model(name, scale_pos_weight)
    full_model.fit(X_train, y_train)

    return PlattCalibratedModel(full_model, calibrator), cv_metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "cirrhosis_train.csv")
    test_df = pd.read_csv(DATA_DIR / "cirrhosis_test.csv")

    X_train = train_df[MODEL_FEATURE_COLUMNS]
    y_train = train_df["target_advanced_cirrhosis"].to_numpy()
    X_test = test_df[MODEL_FEATURE_COLUMNS]
    y_test = test_df["target_advanced_cirrhosis"].to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    model_names = ["lightgbm", "xgboost", "catboost"]

    leaderboard = []
    fitted_models = {}

    print(
        f"Benchmarking {model_names} on {len(X_train)} train patients "
        f"({N_SPLITS}-fold Stratified CV)...\n"
    )

    for name in model_names:
        wrapped_model, cv_metrics = evaluate_and_fit_model(
            name, X_train, y_train, cv, scale_pos_weight
        )
        fitted_models[name] = wrapped_model
        leaderboard.append({"model": name, **{f"cv_{k}": v for k, v in cv_metrics.items()}})

        print(
            f"[{name:<10}] CV ROC-AUC={cv_metrics['roc_auc']:.4f} | "
            f"PR-AUC={cv_metrics['pr_auc']:.4f} | Brier={cv_metrics['brier']:.4f} | "
            f"Recall={cv_metrics['recall']:.4f} | Precision={cv_metrics['precision']:.4f} | "
            f"F1={cv_metrics['f1']:.4f}"
        )

    # Select champion by highest CV ROC-AUC, tie-breaking by lowest Brier score
    lb_df = pd.DataFrame(leaderboard).sort_values(
        by=["cv_roc_auc", "cv_brier"], ascending=[False, True]
    )
    champion_name = lb_df.iloc[0]["model"]
    champion_model = fitted_models[champion_name]

    # Evaluate champion once on the locked 83-patient test split
    test_probs = champion_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_probs)

    print(f"\n=== CHAMPION SELECTED: {champion_name.upper()} ===")
    print(
        f"Locked Test (n={len(X_test)}) -> "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"Brier={test_metrics['brier']:.4f} | "
        f"Recall={test_metrics['recall']:.4f} | "
        f"Precision={test_metrics['precision']:.4f} | "
        f"F1={test_metrics['f1']:.4f}"
    )

    # Exact TreeSHAP on the winning model's underlying tree ensemble
    explainer = shap.TreeExplainer(champion_model.base_model)
    shap_matrix = extract_binary_shap(explainer.shap_values(X_test))
    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
    shap_ranking = (
        pd.Series(mean_abs_shap, index=MODEL_FEATURE_COLUMNS)
        .sort_values(ascending=False)
    )

    # Save global TreeSHAP feature importance chart
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    top_k = shap_ranking.head(12)[::-1]
    ax.barh(top_k.index, top_k.values, color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds of Stage 3–4 Cirrhosis)")
    ax.set_title(f"Top Clinical & Biomarker Drivers ({champion_name.upper()} + TreeSHAP)")
    plt.tight_layout()
    shap_plot_path = OUT_DIR / "shap_feature_importance.png"
    plt.savefig(shap_plot_path, dpi=150)
    plt.close(fig)

    # Persist artifacts
    champion_path = OUT_DIR / "champion_tabular.joblib"
    lb_path = OUT_DIR / "tabular_experiments.csv"
    config_path = OUT_DIR / "champion_tabular_config.json"

    joblib.dump(champion_model, champion_path)
    lb_df.to_csv(lb_path, index=False)

    config = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "champion_model": champion_name,
        "models_benchmarked": model_names,
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "train_patients": int(len(X_train)),
        "test_patients": int(len(X_test)),
        "cv_folds": N_SPLITS,
        "cv_metrics": lb_df.iloc[0].to_dict(),
        "locked_test_metrics": test_metrics,
        "top_5_shap_features": shap_ranking.head(5).round(4).to_dict(),
        "artifacts": {
            "champion_model": str(champion_path),
            "experiments_csv": str(lb_path),
            "shap_plot": str(shap_plot_path),
        },
    }
    config_path.write_text(json.dumps(config, indent=2))

    print("\n--- Top 5 Clinical Risk Drivers (Mean |SHAP|) ---")
    for feat, val in shap_ranking.head(5).items():
        print(f"  {feat:<25}: {val:.4f}")

    print(f"\nSaved champion model   -> {champion_path}")
    print(f"Saved leaderboard      -> {lb_path}")
    print(f"Saved SHAP chart       -> {shap_plot_path}")
    print(f"Saved config           -> {config_path}")


if __name__ == "__main__":
    main()