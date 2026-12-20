# Liver Pre-Cancer Multidisciplinary Triage Summary
**Patient ID:** 8.0
**Overall Multimodal Triage Priority:** HIGH
**Fusion Basis:** Conservative max-tier fusion (CT Imaging: HIGH | Clinical Panel: MODERATE)

## Tool 1 — CT Segmentation Evidence (2.5D U-Net | RESNET34 on CUDA)
- **Scan Slice:** `p044_z0097.png` (2.5d_slice)
- **Imaging Risk Tier:** HIGH
- **Liver Detected:** True (7074 px)
- **Tumor Detected:** True (3 lesion(s), 1382 px)
- **Tumor-to-Liver Ratio:** 19.536% | **Max Lesion Prob:** 1.0
- **Overlay Saved:** `outputs\vision_predictions\p044_z0097_overlay.png`
- **Summary:** Suspicious focal liver lesion(s) detected (3 cluster(s) on peak slice; lesion-to-liver burden=19.54%; peak confidence=1.00). Combine with tabular blood-panel risk and clinical guidelines for triage.

## Tool 2 — Clinical Fibrosis & Cirrhosis Risk (CATBOOST + TreeSHAP)
- **Calibrated Stage 3–4 Probability:** 0.4332
- **Predicted Group:** Stage 1-2 (Early)
- **Risk Tier:** MODERATE
- **Biomarkers:** `{"albi_score": -2.9313, "apri_score": 0.1902, "bilirubin_albumin_ratio": 0.075, "symptom_sign_count": 0.0}`
- **Summary:** Moderate pre-cancer fibrosis risk; correlate with CT segmentation findings and repeat LFT/coagulation panel.
- **Top TreeSHAP Drivers:**
  - `Triglycerides` = 189.0 (+0.3967 | increases_risk)
  - `bilirubin_albumin_ratio` = 0.075 (-0.3932 | decreases_risk)
  - `apri_score` = 0.1902 (-0.3877 | decreases_risk)
  - `Hepatomegaly` = 0.0 (-0.2927 | decreases_risk)
  - `albi_score` = -2.9313 (-0.2477 | decreases_risk)

## Tool 3 — Retrieved Guideline Excerpts (ChromaDB)
- **CT Lesion Segmentation Correlation** (`ct_lesion_correlation`): Automated CT segmentation masks highlight candidate hepatic lesions for radiologist review. Any positive lesion probability or non-zero tumor-to-liver ratio requires multiphasic contrast CT/MRI correlation and multidisciplinary tumor-board verification before intervention.
- **Cirrhosis & HCC Surveillance Escalation** (`hcc_surveillance_cirrhosis`): Patients with bridging fibrosis or cirrhosis (histologic Stage 3-4) carry elevated hepatocellular carcinoma (HCC) risk and generally warrant structured hepatology review, baseline alpha-fetoprotein (AFP) assessment, and 6-month cross-sectional surveillance.
- **ALBI & APRI Hepatic Reserve Interpretation** (`albi_apri_reserve`): Albumin-Bilirubin (ALBI) and AST-to-Platelet Ratio Index (APRI) contextualize synthetic liver reserve and fibrosis likelihood. Rising bilirubin, falling albumin, or elevated prothrombin time alongside clinical signs (ascites, encephalopathy) require urgent specialist triage.

> *Decision-support prototype only; not a standalone medical diagnosis. Confirm findings with hepatology and radiology specialists.*