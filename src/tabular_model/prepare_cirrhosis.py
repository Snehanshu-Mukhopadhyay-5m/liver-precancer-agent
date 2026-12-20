import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from features import (
    LEAKAGE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    encode_and_engineer_features,
)

RAW_DIR = Path("data/raw/cirrhosis")
OUT_DIR = Path("data/processed/tabular")
RANDOM_STATE = 42
TEST_SIZE = 0.20


def find_raw_csv() -> Path:
    preferred = RAW_DIR / "cirrhosis.csv"
    if preferred.exists():
        return preferred
    csvs = sorted(RAW_DIR.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV found under {RAW_DIR}. Download fedesoriano/cirrhosis-prediction-dataset first."
        )
    return csvs[0]


def main():
    raw_path = find_raw_csv()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path)
    print(f"Loaded raw dataset: {raw_path} -> shape={raw_df.shape}")

    # 1. Audit raw missingness & target availability
    missing_stage = int(raw_df["Stage"].isna().sum())
    df = raw_df.dropna(subset=["Stage"]).copy()
    df["stage_raw"] = df["Stage"].astype(int)
    df["patient_id"] = df["ID"].astype(int)

    # Pre-cancer clinical risk target:
    # Stage 3 (bridging fibrosis) & Stage 4 (cirrhosis) = High-risk HCC precursor (1)
    # Stage 1 & Stage 2 = Early histologic stage (0)
    df["target_advanced_cirrhosis"] = (df["stage_raw"] >= 3).astype(int)

    # 2. Strip future/trial leakage columns explicitly
    dropped_leakage = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    df = df.drop(columns=dropped_leakage)
    print(f"Dropped leakage columns ({len(dropped_leakage)}): {dropped_leakage}")
    print(f"Dropped rows with missing Stage: {missing_stage} -> usable patients: {len(df)}")

    # 3. Check duplicate patient IDs
    dup_ids = int(df["patient_id"].duplicated().sum())
    if dup_ids > 0:
        raise ValueError(f"Found {dup_ids} duplicate patient_id records!")

    # 4. Apply shared deterministic encoding + hepatology feature engineering
    # NOTE: No imputation here; NaNs stay intact to prevent train->test leakage.
    df = encode_and_engineer_features(df)

    # Track full-panel (clinical trial) vs partial-panel (observational) rows for auditing
    partial_panel_count = int(df["Ascites"].isna().sum())
    full_panel_count = int(len(df) - partial_panel_count)

    keep_cols = ["patient_id", "stage_raw", "target_advanced_cirrhosis"] + MODEL_FEATURE_COLUMNS
    clean_df = df[keep_cols].copy()

    # 5. Stratified 80/20 split on exact histologic Stage (1, 2, 3, 4)
    train_df, test_df = train_test_split(
        clean_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=clean_df["stage_raw"],
    )

    # 6. Strict zero-overlap verification
    overlap = set(train_df["patient_id"]) & set(test_df["patient_id"])
    assert len(overlap) == 0, f"Patient leakage detected across splits: {overlap}"

    train_path = OUT_DIR / "cirrhosis_train.csv"
    test_path = OUT_DIR / "cirrhosis_test.csv"
    audit_path = OUT_DIR / "cirrhosis_audit.json"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Missingness report across model features
    missing_pct = (clean_df[MODEL_FEATURE_COLUMNS].isna().mean() * 100.0).round(2).to_dict()

    audit_summary = {
        "raw_file": str(raw_path),
        "raw_rows": int(len(raw_df)),
        "dropped_missing_stage_rows": missing_stage,
        "usable_patients": int(len(clean_df)),
        "dropped_leakage_columns": dropped_leakage,
        "full_panel_patients": full_panel_count,
        "partial_panel_patients": partial_panel_count,
        "target_definition": "1 = Advanced Fibrosis/Cirrhosis (Stage 3-4), 0 = Early (Stage 1-2)",
        "stage_distribution_all": clean_df["stage_raw"].value_counts().sort_index().to_dict(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": round(float(train_df["target_advanced_cirrhosis"].mean()), 4),
        "test_positive_rate": round(float(test_df["target_advanced_cirrhosis"].mean()), 4),
        "patient_overlap": len(overlap),
        "feature_count": len(MODEL_FEATURE_COLUMNS),
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "missing_pct_by_feature": missing_pct,
    }
    audit_path.write_text(json.dumps(audit_summary, indent=2))

    print("\n--- Cirrhosis Tabular Audit Summary ---")
    print(f"Usable Patients : {len(clean_df)} ({full_panel_count} full-panel | {partial_panel_count} partial-panel)")
    print(f"Stage Counts    : {audit_summary['stage_distribution_all']}")
    print(f"Train Split     : {len(train_df)} patients | Advanced (Stage 3-4) rate = {audit_summary['train_positive_rate']:.2%}")
    print(f"Test Split      : {len(test_df)} patients | Advanced (Stage 3-4) rate = {audit_summary['test_positive_rate']:.2%}")
    print(f"Patient Overlap : {len(overlap)}")

    print("\n--- Missingness (%) by Feature ---")
    miss_series = pd.Series(missing_pct).sort_values(ascending=False)
    for feat, pct in miss_series.items():
        if pct > 0:
            print(f"  {feat:<25}: {pct:5.2f}%")

    print(f"\nSaved train split  -> {train_path}")
    print(f"Saved locked test  -> {test_path}")
    print(f"Saved audit report -> {audit_path}")


if __name__ == "__main__":
    main()