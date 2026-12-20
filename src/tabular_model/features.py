import numpy as np
import pandas as pd

# Post-baseline trial outcomes/assignments that MUST be stripped to prevent leakage
LEAKAGE_COLUMNS = ["N_Days", "Status", "Drug"]

# Raw clinical/lab inputs accepted at inference time (Tool 2 schema)
RAW_FEATURE_COLUMNS = [
    "Age_Years",
    "Sex",
    "Ascites",
    "Hepatomegaly",
    "Spiders",
    "Edema",
    "Bilirubin",
    "Cholesterol",
    "Albumin",
    "Copper",
    "Alk_Phos",
    "SGOT",
    "Triglycerides",
    "Platelets",
    "Prothrombin",
]

# Engineered clinical hepatology biomarkers (computed row-wise, no dataset leakage)
ENGINEERED_FEATURE_COLUMNS = [
    "albi_score",
    "apri_score",
    "bilirubin_albumin_ratio",
    "symptom_sign_count",
]

MODEL_FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS

ENCODING_MAP = {
    "Sex": {"F": 0.0, "M": 1.0},
    "Ascites": {"N": 0.0, "Y": 1.0},
    "Hepatomegaly": {"N": 0.0, "Y": 1.0},
    "Spiders": {"N": 0.0, "Y": 1.0},
    "Edema": {"N": 0.0, "S": 1.0, "Y": 2.0},  # None=0, Slight/resolved=1, Severe=2
}

AST_ULN = 40.0  # Standard upper limit of normal for SGOT/AST (U/L)


def standardize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known Kaggle CSV typos and convert Age from days to years when needed."""
    out = df.copy()
    if "Tryglicerides" in out.columns and "Triglycerides" not in out.columns:
        out = out.rename(columns={"Tryglicerides": "Triglycerides"})

    if "Age_Years" not in out.columns and "Age" in out.columns:
        age_vals = pd.to_numeric(out["Age"], errors="coerce")
        # Mayo dataset stores Age in days (~9,500–29,000); handle both days and years safely
        out["Age_Years"] = np.where(age_vals > 150, age_vals / 365.25, age_vals)
        out["Age_Years"] = np.round(out["Age_Years"], 2)

    return out


def encode_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode clinical flags and engineer validated hepatology biomarkers.
    Preserves NaNs cleanly so imputation/handling stays strictly inside model CV folds.
    """
    out = standardize_raw_columns(df)

    # Ensure all expected raw columns exist (missing columns become NaN)
    for col in RAW_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan

    # Encode categorical clinical signs to ordered floats (preserving NaN)
    # Encode categorical clinical signs to ordered floats (preserving NaN)
    for col, mapping in ENCODING_MAP.items():
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        else:
            cleaned = out[col].astype(str).str.strip().str.upper()
            mapped = cleaned.map(mapping)
            numeric_fallback = pd.to_numeric(cleaned, errors="coerce")
            out[col] = pd.to_numeric(
                mapped.where(mapped.notna(), numeric_fallback),
                errors="coerce",
            ).astype("float64")

    # Enforce numeric types on labs
    numeric_cols = [c for c in RAW_FEATURE_COLUMNS if c not in ENCODING_MAP]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # 1. ALBI Score (Albumin-Bilirubin grade, validated for cirrhosis/HCC liver reserve)
    # Bilirubin mg/dL -> umol/L (*17.104), Albumin g/dL -> g/L (*10.0)
    bili_umol = out["Bilirubin"] * 17.104
    alb_gl = out["Albumin"] * 10.0
    valid_albi = (bili_umol > 0) & alb_gl.notna()
    out["albi_score"] = np.where(
        valid_albi,
        (np.log10(np.where(valid_albi, bili_umol, 1.0)) * 0.66) + (alb_gl * -0.085),
        np.nan,
    )

    # 2. APRI (AST-to-Platelet Ratio Index, non-invasive fibrosis/cirrhosis marker)
    valid_apri = out["SGOT"].notna() & (out["Platelets"] > 0)
    out["apri_score"] = np.where(
        valid_apri,
        ((out["SGOT"] / AST_ULN) / np.where(valid_apri, out["Platelets"], 1.0)) * 100.0,
        np.nan,
    )

    # 3. Bilirubin-to-Albumin Ratio (synthetic dysfunction vs. excretory impairment)
    valid_ba = out["Bilirubin"].notna() & (out["Albumin"] > 0)
    out["bilirubin_albumin_ratio"] = np.where(
        valid_ba,
        out["Bilirubin"] / np.where(valid_ba, out["Albumin"], 1.0),
        np.nan,
    )

    # 4. Decompensated physical exam sign count (Ascites, Hepatomegaly, Spiders, Edema>0)
    edema_pos = np.where(out["Edema"].notna(), (out["Edema"] > 0).astype(float), np.nan)
    sign_frame = pd.DataFrame(
        {
            "Ascites": out["Ascites"],
            "Hepatomegaly": out["Hepatomegaly"],
            "Spiders": out["Spiders"],
            "Edema_Pos": edema_pos,
        },
        index=out.index,
    )
    # Return NaN only if ALL four exam signs are missing; else sum observed signs
    all_missing = sign_frame.isna().all(axis=1)
    out["symptom_sign_count"] = np.where(all_missing, np.nan, sign_frame.fillna(0.0).sum(axis=1))

    return out