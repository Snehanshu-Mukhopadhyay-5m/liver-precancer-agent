# Liver Pre-Cancer Multimodal Triage Agent

[![Live Clinical Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://liver-precancer-agent.streamlit.app/) [![Clinical Triage CI](https://github.com/Snehanshu-Mukhopadhyay-5m/liver-precancer-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Snehanshu-Mukhopadhyay-5m/liver-precancer-agent/actions/workflows/ci.yml)

**Live Application:** [liver-precancer-agent.streamlit.app](https://liver-precancer-agent.streamlit.app/)

An end-to-end clinical decision-support prototype for liver lesion and cirrhosis precancer triage, orchestrated with **LangGraph** and served via **Streamlit**. The system combines **2.5D CT liver/lesion segmentation**, **Platt-calibrated cirrhosis risk modeling with TreeSHAP explainability**, and **ChromaDB clinical guideline RAG** under a conservative max-tier safety fusion policy.

> **Clinical Disclaimer:** Decision-support research prototype only—not a standalone medical diagnosis. All outputs require verification by qualified radiology and hepatology specialists.

---

## System Architecture

```mermaid
flowchart LR
    CT["CT Scan<br/>.png / .nii / .nii.gz"] --> T1["Tool 1: 2.5D U-Net (ResNet34)<br/>Liver & Lesion Segmentation"]
    LAB["Patient Blood Panel (Optional)<br/>Manual Entry or .json / .csv"] --> T2["Tool 2: Calibrated CatBoost + SHAP<br/>ALBI, APRI & Bili/Alb Biomarkers"]
    T1 --> FUSE["LangGraph Fusion Node<br/>max(Imaging_Tier, Clinical_Tier)"]
    T2 --> FUSE
    FUSE --> T3["Tool 3: ChromaDB Guideline RAG<br/>AASLD / LI-RADS / EASL Report"]
```

### Core Components
1. **Tool 1 — CT Segmentation (`src/vision_model/`):** 2.5D ResNet34 U-Net trained with Focal Tversky loss on patient-split LiTS abdominal CT slices (`[-100, 200]` HU windowing). Supports single 2D axial slices and full 3D NIfTI volumes (`.nii` / `.nii.gz`) with configurable axis orientation (`canonical`, `transpose`, `lits_raw`, `none`).
2. **Tool 2 — Clinical Cirrhosis Risk (`src/tabular_model/`):** Platt-calibrated CatBoost classifier (benchmarked against XGBoost and LightGBM) trained on 15 clinical/lab inputs plus 4 engineered hepatology biomarkers (`albi_score`, `apri_score`, `bilirubin_albumin_ratio`, `symptom_sign_count`), paired with live TreeSHAP risk-driver attribution.
3. **Tool 3 — Grounded Guideline RAG (`src/agent/rag_guidelines.py`):** Local persistent ChromaDB vector store retrieving AASLD, LI-RADS, and EASL triage guidance conditioned on the fused risk tier and modality findings.
4. **LangGraph Orchestrator (`src/agent/graph.py`):** Runs available modalities independently and applies **conservative max-tier fusion** (`max(Imaging_Tier, Clinical_Tier)`), ensuring neither a clean CT downgrades advanced cirrhosis surveillance nor normal blood work suppresses a suspicious focal lesion.

---

## Handling Unpaired Public Medical Datasets (Data Honesty Design)

Public liver CT segmentation benchmarks (LiTS, CHAOS) do not ship with paired patient blood panels, and public cirrhosis lab cohorts do not include paired CT scans. Rather than fabricating links between unrelated patients, the Streamlit UI (`app.py`) enforces strict separation across two tabs:

| Tab | Workflow | Data Policy |
| :--- | :--- | :--- |
| **Live Triage** | Real-world clinical flow | Uploading a CT runs **Tool 1 + RAG** strictly on imaging by default. Tool 2 activates only when a clinician explicitly attaches the patient's own blood report via manual entry or a 1-row `.json`/`.csv` lab file (mirroring PACS + EHR/FHIR MRN binding in hospital deployments). |
| **Multimodal Case Studies** | Recruiter & reviewer showcase | Four clearly labeled **simulated multimodal vignettes** (*Silent Focal Lesion + Normal Labs*, *Clean CT + Advanced Cirrhosis*, *Concordant High-Risk*, *Concordant Low-Risk*) pairing real held-out CT slices with curated clinical lab profiles to demonstrate live 3-tool execution and max-tier escalation in one click. |

---

## Validation & Benchmark Results

### Tool 1 — 2.5D U-Net (ResNet34, Focal Tversky Loss)
Trained on `4,577` slices and validated on `2,061` slices across `13` held-out validation patients, then evaluated on `8` locked test patients (`1,313` slices):

| Split | Liver Dice | Tumor Dice | Tumor Recall | Tumor Precision | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Validation (13 patients, 2,061 slices)** | `0.9590` | `0.7663` | `0.8407` | `0.8155` | Best epoch `3` (combined score `0.8145`) |
| **Locked Test (8 patients, 1,313 slices)** | `0.9567` | `0.5830`\* | `100%` (7/7 patients) | — | \*Mean across 7 tumor-positive patients (`0.1419`–`0.8354`) |

* **Error Analysis & Domain Shift Transparency:** On locked test patient `41` (tumor-negative) and external raw CHAOS 3D CT volumes, small boundary false positives can trigger conservative `HIGH` triage alerts (e.g., `0.103%` lesion-to-liver ratio on CHAOS healthy scan `30`), reflecting high-sensitivity screening tuning and cross-scanner HU/orientation shift. Raw `.nii`/`.nii.gz` inputs with explicit orientation selection are recommended for external hospital scans.

![2.5D U-Net Held-Out Test Predictions](models/champion_test_predictions.png)

### Tool 2 — Cirrhosis Stage 3–4 Risk Model (`329` Train / `83` Locked Test Patients)

#### 5-Fold Cross-Validation Benchmark
| Model | CV ROC-AUC | CV PR-AUC | CV Brier | CV Recall | CV Precision | CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost (Champion)** | **`0.7106`** | **`0.8530`** | **`0.1777`** | `0.9582` | `0.7484` | `0.8404` |
| XGBoost | `0.6976` | `0.8411` | `0.1799` | `0.9623` | `0.7516` | `0.8440` |
| LightGBM | `0.6899` | `0.8389` | `0.1818` | `0.9665` | `0.7357` | `0.8354` |

#### Locked Held-Out Test Set (`83` Patients, Platt-Calibrated CatBoost)
* **ROC-AUC:** `0.6674` | **PR-AUC:** `0.8153` | **Brier Score:** `0.1861` | **Recall:** `0.9667` | **Precision:** `0.7532` | **F1:** `0.8467`
* **Top 5 Global TreeSHAP Drivers:** `Hepatomegaly` (`0.3249`), `Triglycerides` (`0.2502`), `apri_score` (`0.2409`), `bilirubin_albumin_ratio` (`0.1688`), `Age_Years` (`0.1544`).

![CatBoost Global TreeSHAP Feature Importance](models/tabular/shap_feature_importance.png)

---

## Project Structure

```text
liver-precancer-agent/
├── app.py                              # Two-tab Streamlit UI (Live Triage + Multimodal Case Studies)
├── requirements.txt                    # Core Python dependencies
├── src/
│   ├── preprocessing/
│   │   ├── audit_raw.py                # Raw LiTS NIfTI integrity & HU audit
│   │   ├── prepare_dataset.py          # Patient-level train/val/test split & 2.5D slice extraction
│   │   └── visualize_hu.py             # Windowing & overlay inspection utilities
│   ├── vision_model/
│   │   ├── dataset.py                  # 2.5D triplet dataset & Albumentations pipeline
│   │   ├── train.py                    # ResNet34 U-Net training loop (Focal Tversky + AMP)
│   │   ├── evaluate.py                 # Per-patient Dice & overlay evaluation
│   │   └── predict.py                  # Tool 1 inference (2D slices & 3D NIfTI volumes)
│   ├── tabular_model/
│   │   ├── prepare_cirrhosis.py        # Patient-level cirrhosis split & cleaning
│   │   ├── features.py                 # ALBI, APRI, Bili/Alb ratio & symptom count engineering
│   │   ├── train.py                    # CatBoost / XGBoost / LightGBM CV + Platt calibration + SHAP
│   │   └── predict.py                  # Tool 2 inference & per-patient TreeSHAP attribution
│   └── agent/
│       ├── rag_guidelines.py           # Tool 3 local ChromaDB guideline retriever
│       └── graph.py                    # LangGraph state machine & conservative max-tier fusion
└── models/
    ├── champion_config.json            # Vision champion hyperparameters & validation metrics
    ├── champion_test_per_patient.csv   # Locked per-patient vision test breakdown
    ├── experiments.csv                 # Vision experiment tracker
    └── tabular/
        ├── champion_tabular.joblib     # Calibrated CatBoost artifact
        ├── champion_tabular_config.json
        ├── tabular_experiments.csv
        └── shap_feature_importance.png
```

*Note: Raw/processed CT datasets (`data/raw/`, `data/processed/`), local ChromaDB indices (`data/chroma_db/`), and `~93 MB` PyTorch `.pth` checkpoints are excluded from Git tracking via `.gitignore`.*

---

## Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/Snehanshu-Mukhopadhyay-5m/liver-precancer-agent.git
cd liver-precancer-agent
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Place trained vision weights at models/champion_unet.pth
#    (download from GitHub Releases or retrain via src/vision_model/train.py)

# 3. Launch the Streamlit triage application
streamlit run app.py
```

### Training Pipelines (Optional)
```bash
# Vision pipeline (requires LiTS NIfTI data in data/raw/)
python src/preprocessing/prepare_dataset.py
python src/vision_model/train.py
python src/vision_model/evaluate.py

# Tabular pipeline (requires cirrhosis dataset in data/raw/)
python src/tabular_model/prepare_cirrhosis.py
python src/tabular_model/train.py
```

## System Architecture

![Liver Pre-Cancer Multimodal Triage Architecture](docs/assets/pipeline_architecture.svg)

*End-to-end multimodal pipeline: parallel 2.5D CT segmentation and Platt-calibrated hepatology risk scoring converge in LangGraph under conservative `max(Imaging_Tier, Clinical_Tier)` escalation, grounded via ChromaDB RAG and delivered through Streamlit and automated `fpdf2` clinical PDF reports.*
