# CardioSense AI — Technical Documentation

> End-to-end cardiovascular disease risk prediction with deep learning, SHAP explainability, and local LLM clinical insights.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [System Architecture & Data Flow](#system-architecture--data-flow)
4. [Module Reference](#module-reference)
5. [Pipeline Walkthrough](#pipeline-walkthrough)
6. [Model Architecture Deep Dive](#model-architecture-deep-dive)
7. [Feature Engineering Details](#feature-engineering-details)
8. [Explainability Layer](#explainability-layer)
9. [Web Application](#web-application)
10. [File Structure](#file-structure)
11. [Run Order](#run-order)

---

## Project Overview

CardioSense AI is a full-stack machine learning system that predicts cardiovascular disease (CVD) risk from patient vitals and lifestyle data. It combines:

- A **CNN-BiLSTM-Attention** deep learning ensemble trained with 5-fold cross-validation
- A **LightGBM** gradient boosting model blended with the neural network for maximum accuracy
- **SHAP** (SHapley Additive exPlanations) for per-patient feature attribution
- **Ollama** (local LLM, no API key) for generating human-readable clinical explanations
- A **FastAPI + vanilla JS** website and a **Gradio** fallback UI

The system is entirely local — no cloud inference, no external API calls.

---

## Tech Stack

### Core ML / Data

| Library | Version | Purpose |
|---------|---------|---------|
| **PyTorch** | ≥2.0 | Deep learning model, training loop, inference |
| **LightGBM** | ≥4.0 | Gradient boosting model for ensemble blending |
| **scikit-learn** | ≥1.3 | Preprocessing, cross-validation, metrics |
| **NumPy** | ≥1.24 | Array operations, feature assembly |
| **Pandas** | ≥2.0 | Data loading, cleaning, EDA |
| **SHAP** | ≥0.44 | Model explainability, KernelExplainer |
| **joblib** | ≥1.3 | Scaler serialisation / deserialisation |

### Visualisation

| Library | Purpose |
|---------|---------|
| **Matplotlib** | Training curves, SHAP plots, ROC/PRC curves |
| **Seaborn** | Confusion matrix heatmap, correlation plots |
| **Chart.js** (CDN) | Interactive SHAP bar chart in the website |

### Backend / API

| Library | Purpose |
|---------|---------|
| **FastAPI** | REST API (`/api/predict`, `/api/health`), static file serving |
| **Uvicorn** | ASGI server for FastAPI |
| **Pydantic** | Request/response schema validation |
| **requests** | HTTP calls to Ollama REST API |

### Frontend

| Technology | Purpose |
|-----------|---------|
| **HTML5 / CSS3** | Single-page layout, responsive grid |
| **Vanilla JavaScript (ES2020)** | Form state, API calls, gauge animation, chart rendering |
| **Chart.js 4** | SHAP horizontal bar chart |
| **SVG** | Animated risk gauge arc |
| **Canvas API** | Scrolling ECG waveform animation |
| **Google Fonts** | Inter (body) + JetBrains Mono (data values) |

### Local LLM

| Tool | Purpose |
|------|---------|
| **Ollama** | Local LLM runtime (no API key needed) |
| **llama3:latest** | Model used for clinical narrative generation |

### Development / Notebook

| Tool | Purpose |
|------|---------|
| **Jupyter Notebook** | End-to-end interactive pipeline (`cvd_notebook.ipynb`) |
| **Gradio** | Fallback UI (`app.py`) |
| **tqdm** | Progress bars in training loops |

---

## System Architecture & Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                               │
│                                                                 │
│   cardio_train.csv (70,000 rows)                                │
│         │                                                       │
│         ▼                                                       │
│   preprocess.py ──► Cleaned DataFrame (68,335 rows)            │
│         │                                                       │
│         ▼                                                       │
│   feature_engineering.py ──► 20-feature matrix                 │
└────────────────────┬────────────────────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
┌────────────────┐     ┌─────────────────────┐
│   DEEP LEARNING│     │   LIGHTGBM          │
│                │     │                     │
│  train.py      │     │  (inside notebook / │
│  5-fold CV     │     │   cvd_notebook.ipynb)│
│  CVDModel      │     │   5-fold OOF        │
│  (CNN-BiLSTM-  │     │   predict_proba     │
│   Attention)   │     │                     │
│  model_fold*.pt│     │   lgb_models list   │
└───────┬────────┘     └──────────┬──────────┘
        │                         │
        └──────────┬──────────────┘
                   │  40% DL + 60% LGB
                   ▼
         ┌──────────────────┐
         │   ENSEMBLE       │
         │   evaluate.py    │
         │   Youden-J thr   │
         │   Accuracy ~74%  │
         │   AUROC   ~82%   │
         └────────┬─────────┘
                  │
        ┌─────────┴──────────┐
        ▼                    ▼
┌──────────────┐    ┌──────────────────┐
│  SHAP LAYER  │    │  LLM LAYER       │
│              │    │                  │
│  explainer.py│    │  llm_explainer.py│
│  KernelExpl. │    │  Ollama REST API │
│  500 samples │    │  llama3:latest   │
│  shap_values │    │  Clinical text   │
│  .npz        │    │  + 4 recs        │
└──────┬───────┘    └────────┬─────────┘
       │                     │
       └──────────┬───────────┘
                  ▼
     ┌─────────────────────────┐
     │     PRESENTATION        │
     │                         │
     │  server.py (FastAPI)    │
     │  └── /api/predict       │
     │  └── /api/health        │
     │  └── /static → web/     │
     │                         │
     │  web/index.html         │  ← http://localhost:8000
     │  web/style.css          │
     │  web/app.js             │
     │                         │
     │  app.py (Gradio UI)     │  ← http://localhost:7860
     │                         │
     │  cvd_notebook.ipynb     │  ← Jupyter (interactive)
     └─────────────────────────┘
```

---

## Module Reference

### `src/preprocess.py`
**Role:** Raw data ingestion, cleaning, normalisation, train/test split.

| Function | What it does |
|----------|-------------|
| `load_and_clean(csv_path)` | Reads `cardio_train.csv`, converts age from days→years, removes physiologically impossible BP/height/weight values (~1.8% of rows) |
| `normalize_continuous(df, scaler, fit)` | Applies Min-Max scaling to `[age_years, height, weight, ap_hi, ap_lo]`. Fits on train, transforms on test. |
| `split_and_save(df)` | 80/20 stratified split, saves `data/train.csv` and `data/test.csv` |
| `run_preprocessing()` | Orchestrates all above, saves `base_scaler.pkl` |

**Outputs:** `outputs/model_weights/base_scaler.pkl`

---

### `src/feature_engineering.py`
**Role:** Creates 9 new features from the 11 raw ones, producing the final 20-feature matrix fed to all models.

| Feature | Derivation | Why it matters |
|---------|-----------|----------------|
| `BMI` | `weight / height_m²` | Core obesity indicator |
| `blood_diff` | `ap_hi − ap_lo` | Pulse pressure — arterial stiffness proxy |
| `MAP` | `(2×ap_lo + ap_hi) / 3` | Mean arterial pressure — perfusion indicator |
| `obese` | `BMI ≥ 30` | Binary obesity flag |
| `hypertense` | `ap_hi ≥ 140 or ap_lo ≥ 90` | AHA Stage-2 hypertension flag |
| `bp_category` | AHA 4-tier scale normalised 0→1 | Ordinal BP severity |
| `bmi_category` | Underweight/Normal/Overweight/Obese 0→1 | Ordinal BMI severity |
| `age_hypertense` | `age_years × hypertense` | Interaction: age amplifies HT risk |
| `risk_score` | Weighted sum of 6 risk flags / 10 | Composite clinical risk index |

**Key exports:** `FEATURE_COLS` (list of 20 column names), `apply_feature_engineering(df, ...)`

**Outputs:** `outputs/model_weights/feat_scaler.pkl`

---

### `src/model.py`
**Role:** Defines the `CVDModel` PyTorch architecture and `FocalBCELoss`.

| Component | Details |
|-----------|---------|
| `MultiScaleCNN` | Three parallel Conv1D branches (kernel 1, 3, 5) concatenated → 96 channels |
| `ResidualConvBlock` | 2-layer residual conv block with BN + ReLU + Dropout |
| Conv stack | 96 → 192 → 256 channels with residual blocks at each stage |
| `AdaptiveAvgPool1d(4)` | Compresses any sequence length to 4 time-steps (MPS-safe) |
| `nn.LSTM` | 3-layer Bidirectional LSTM, hidden=128 → output 256-dim per step |
| `nn.MultiheadAttention` | 8-head MHA with residual + LayerNorm |
| `SelfAttentionPooling` | Learnable weighted sum over sequence dimension |
| Dual pooling | AvgPool + SelfAttentionPool concatenated → 512-dim context vector |
| FC head | 512 → 256 → 128 (skip connection from 512) → 64 → 1 |
| `FocalBCELoss` | `alpha=0.50` (balanced dataset), `gamma=1.5`, `smooth=0.02` |

Total parameters: **~2.56M**

---

### `src/train.py`
**Role:** 5-fold StratifiedKFold training loop with early stopping, Mixup augmentation, and cosine LR scheduling.

| Hyperparameter | Value | Reason |
|---------------|-------|--------|
| Batch size | 1024 | Large batch = stable gradients, faster on MPS |
| Max epochs | 100 | Early stopping prevents running full |
| Early stopping patience | 10 | Stops once val_loss plateaus for 10 epochs |
| Optimizer | AdamW, lr=1e-3, wd=1e-3 | Weight decay prevents overfitting |
| Scheduler | CosineAnnealingWarmRestarts, T₀=20 | Cyclic LR escapes local minima |
| Mixup alpha | 0.15 | Light augmentation (tabular data, not images) |
| Dropout | 0.20 (CNN/LSTM), 0.25 (FC) | Low dropout — 20-feature input has limited redundancy |

**Outputs:** `outputs/model_weights/model_fold{1-5}.pt`, training curve PNGs

---

### `src/evaluate.py`
**Role:** Loads all fold weights, runs ensemble inference on the held-out 20% test set, computes and saves all metrics.

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision / Recall / F1 | Class-level performance |
| Sensitivity / Specificity | True positive / true negative rates |
| Cohen's Kappa | Agreement beyond chance |
| MCC | Matthews Correlation Coefficient — robust to imbalance |
| AUROC | Area under ROC curve |
| AUPRC | Area under Precision-Recall curve |

**Threshold selection:** Youden's J statistic (`argmax(TPR − FPR)`) — better than fixed 0.5 for clinical use.

**Outputs:** `outputs/reports/metrics.txt`, `confusion_matrix.png`, `roc_curve.png`, `prc_curve.png`, `X_test.npy`, `test_probs.npy`

---

### `src/explainer.py`
**Role:** SHAP-based model explainability using `KernelExplainer`.

**How it works:**
1. Loads 200 background samples from the test set as the SHAP baseline
2. Selects 300 explanation samples (stratified: 100 high / 100 medium / 100 low risk)
3. Runs `KernelExplainer` with `nsamples=100` perturbations per sample
4. Generates summary bar plot, beeswarm plot, and 3 waterfall plots

`KernelExplainer` is model-agnostic — it works by masking subsets of features and measuring prediction changes, making it valid for the neural network ensemble.

**Outputs:** `shap_values.npz`, `shap_summary.png`, `shap_beeswarm.png`, `shap_waterfall_1/2/3.png`

---

### `src/llm_explainer.py`
**Role:** Generates clinical narrative and actionable recommendations using a locally running LLM via Ollama.

**Flow per patient:**
```
patient_data (dict)
    + shap_values (array)
    + feature_names (list)
    + prediction_prob (float)
            │
            ▼
    _build_prompt()   ← structured clinical prompt with top-3 SHAP drivers
            │
            ▼
    POST http://localhost:11434/api/generate
    model=llama3:latest, temperature=0.3, top_p=0.9, max_tokens=512
            │
            ▼
    parse_response()  ← extract EXPLANATION and RECOMMENDATIONS sections
            │
            ▼
    {"explanation": str, "recommendations": [4 strings]}
```

**Key functions:**

| Function | Purpose |
|----------|---------|
| `check_ollama_running()` | GET to localhost:11434, returns bool |
| `generate_clinical_explanation(...)` | Single patient → LLM response dict |
| `parse_response(raw_text)` | Splits on section markers, extracts text |
| `batch_explain(...)` | Loops over N patients, saves JSON report |

**Outputs:** `outputs/reports/llm_explanations.json`

---

### `server.py`
**Role:** FastAPI backend serving both the REST API and the static website.

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serves `web/index.html` |
| `/static/*` | GET | Serves `web/style.css`, `web/app.js` |
| `/api/predict` | POST | Full inference pipeline: features → model → SHAP → LLM |
| `/api/health` | GET | Returns model count, device, Ollama status |

**Request body (`/api/predict`):**
```json
{
  "age": 52, "ap_hi": 130, "ap_lo": 85,
  "height": 168, "weight": 75,
  "cholesterol": "Normal", "glucose": "Normal",
  "gender": "Male", "smoker": "No", "active": "Yes"
}
```

**Response:**
```json
{
  "risk_label": "HIGH RISK",
  "risk_probability": 0.712,
  "risk_percent": 71.2,
  "engineered": {"bmi": 26.6, "blood_diff": 45, "map": 100.0, "hypertense": true},
  "shap": {"labels": ["ap_hi", "hypertense", ...], "values": [0.081, 0.064, ...]},
  "explanation": "This patient's elevated...",
  "recommendations": ["Reduce sodium...", "..."],
  "ollama_available": true
}
```

---

### `web/index.html` + `web/style.css` + `web/app.js`
**Role:** Single-page website frontend.

| File | Responsibility |
|------|---------------|
| `index.html` | Page structure: Navbar, Hero, Predictor, Architecture, Footer |
| `style.css` | Design tokens, dark navy theme, animations, responsive grid |
| `app.js` | ECG canvas animation, slider state, form submission, gauge update, SHAP chart render |

**JavaScript modules (inside `app.js`):**

| Module | What it does |
|--------|-------------|
| `initECG()` | Draws animated scrolling ECG waveform on hero canvas using `requestAnimationFrame` |
| `initSliders()` | Syncs range inputs to live value labels and CSS fill gradient |
| `initSegments()` | Manages 3-option segmented buttons (cholesterol, glucose) |
| `initToggles()` | Manages 2-option toggle pills (gender, smoker, active) |
| `updateGauge(prob)` | Animates SVG arc via `stroke-dashoffset`, rotates needle, changes color |
| `renderShapChart(labels, values)` | Renders Chart.js horizontal bar chart with red/teal coloring |
| `fillResults(data)` | Populates all result panels from API response |
| `submitPrediction()` | Manages loading state, calls `/api/predict`, handles errors |
| `checkHealth()` | Polls `/api/health` on load, updates navbar status dot |

---

### `app.py` (Gradio UI — fallback)
**Role:** Alternative interface using Gradio `gr.Blocks()`. Runs on port 7860.
Same inference logic as `server.py` but with Gradio widgets. Useful for quick testing without a browser.

---

### `cvd_notebook.ipynb`
**Role:** Self-contained interactive notebook running the entire pipeline end-to-end with visualisations.

| Section | Cells | Content |
|---------|-------|---------|
| 1. Load Data | 2 | Raw CSV load, `describe()` styled table |
| 2. EDA | 6 | Target balance, feature distributions, categorical bar charts, correlation heatmap, age analysis, BP outlier cleaning |
| 3. Preprocessing | 2 | Full clean + feature engineering, engineered feature distributions |
| 4. Architecture | 1 | Model summary, parameter count |
| 5. Training | 2 | 5-fold DL training loop + training curves |
| 5b. LightGBM | 1 | 5-fold LGB training + feature importance chart |
| 6. Evaluation | 3 | Ensemble metrics table, confusion matrix + ROC + PRC plots, calibration curve |
| 7. SHAP | 3 | SHAP value computation, bar + beeswarm, waterfall panel |
| 8. LLM | 1 | Ollama batch explanations |

---

## Pipeline Walkthrough

```
Step 1  cardio_train.csv
              │
              ▼
Step 2  preprocess.py
        • Age: days → years
        • Drop outlier BP/height/weight rows
        • Min-Max scale 5 continuous columns
        • Save base_scaler.pkl
              │
              ▼
Step 3  feature_engineering.py
        • Compute BMI, blood_diff, MAP, hypertense,
          obese, bp_category, bmi_category,
          age_hypertense, risk_score
        • Min-Max scale 4 new continuous columns
        • Save feat_scaler.pkl
        • Final matrix: (68335, 20)
              │
              ▼
Step 4  train.py
        • 5-fold StratifiedKFold
        • Per fold: AdamW + CosineAnnealing + Mixup
        • Early stopping (patience=10)
        • Save model_fold{1-5}.pt
              │
              ▼
Step 5  evaluate.py
        • Load all 5 fold models
        • Average predictions (ensemble)
        • Youden-J optimal threshold
        • Save metrics, confusion matrix, ROC, PRC
              │
              ▼
Step 6  explainer.py
        • SHAP KernelExplainer
        • Background: 200 samples
        • Explain: 300 stratified samples
        • Save shap_values.npz + plots
              │
              ▼
Step 7  llm_explainer.py (optional)
        • For each patient:
          – Build structured clinical prompt
          – POST to Ollama API
          – Parse EXPLANATION + RECOMMENDATIONS
        • Save llm_explanations.json
              │
              ▼
Step 8  server.py
        • FastAPI on port 8000
        • Loads models + scalers + SHAP background
        • /api/predict runs steps 3+4+5+6+7 live
        • Serves web/ frontend
```

---

## Model Architecture Deep Dive

```
Input: (batch, 1, 20)          ← 20 features treated as 1D sequence
         │
         ▼
 ┌─────────────────────────────────────────┐
 │  Multi-Scale CNN                        │
 │  Branch k=1 → 32ch                     │
 │  Branch k=3 → 32ch   → concat → 96ch   │
 │  Branch k=5 → 32ch                     │
 └──────────────┬──────────────────────────┘
                │
         ResidualConvBlock(96)
                │
         Conv1d: 96 → 192 + ResBlock
                │
         Conv1d: 192 → 256 + ResBlock
                │
         AdaptiveAvgPool1d(4)    → (batch, 256, 4)
                │
         Dropout(0.20)
                │
         ▼
 ┌──────────────────────────────┐
 │  Bidirectional LSTM × 3     │
 │  input=256, hidden=128      │
 │  → output: (batch, 4, 256)  │
 └──────────────┬───────────────┘
                │
 ┌──────────────▼───────────────┐
 │  MultiHeadAttention(heads=8) │
 │  + residual + LayerNorm      │
 │  → (batch, 4, 256)           │
 └──────────────┬───────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
  AvgPool over T   SelfAttnPool
  → (batch, 256)   → (batch, 256)
       └────────┬────────┘
                │ concat
                ▼
          (batch, 512)
                │
         FC 512 → 256  (GELU + BN + Dropout)
                │
         FC 256 → 128  (GELU + BN + Dropout)
           + skip from 512 → 128
                │
         FC 128 → 64   (GELU + BN + Dropout)
                │
         FC 64  → 1    → Sigmoid
                │
              P(CVD)
```

---

## Feature Engineering Details

| Feature | Formula | Range after scaling |
|---------|---------|-------------------|
| `age_years` | `age_days / 365` | [0, 1] |
| `height` | raw cm | [0, 1] |
| `weight` | raw kg | [0, 1] |
| `ap_hi` | systolic mmHg | [0, 1] |
| `ap_lo` | diastolic mmHg | [0, 1] |
| `cholesterol` | 1/2/3 ordinal | unchanged |
| `gluc` | 1/2/3 ordinal | unchanged |
| `smoke` | 0/1 binary | unchanged |
| `alco` | 0/1 binary | unchanged |
| `active` | 0/1 binary | unchanged |
| `gender` | 1=F, 2=M | unchanged |
| `BMI` | kg/m² | [0, 1] |
| `blood_diff` | ap_hi − ap_lo | [0, 1] |
| `obese` | BMI ≥ 30 | 0/1 |
| `hypertense` | ap_hi≥140 or ap_lo≥90 | 0/1 |
| `MAP` | (2×ap_lo + ap_hi)/3 | [0, 1] |
| `bp_category` | AHA tier / 3 | [0, 1] |
| `bmi_category` | WHO tier / 3 | [0, 1] |
| `age_hypertense` | age_years × hypertense | [0, 1] |
| `risk_score` | composite sum / 10 | [0, 1] |

---

## Explainability Layer

### SHAP

SHAP (SHapley Additive exPlanations) computes the contribution of each feature to a specific prediction relative to a baseline (the average prediction over 200 background samples).

- **Positive SHAP value** → feature pushes prediction toward CVD
- **Negative SHAP value** → feature pushes prediction away from CVD
- **`KernelExplainer`** is used because it is model-agnostic (works with any black-box)

### Ollama LLM

The LLM prompt is structured as:
1. Patient demographics and vitals (human-readable)
2. Model prediction + risk tier
3. Top-3 SHAP-ranked features with their values
4. Explicit instructions for format: EXPLANATION paragraph + 4 RECOMMENDATIONS

`temperature=0.3` keeps the output deterministic and clinical. `top_p=0.9` allows some vocabulary variety.

---

## Web Application

```
Browser                    FastAPI (port 8000)
   │                              │
   │  GET /                       │
   │ ─────────────────────────►  │
   │ ◄─────────── index.html ─── │
   │                              │
   │  GET /static/style.css       │
   │  GET /static/app.js          │
   │ ─────────────────────────►  │
   │ ◄──────── static files ───── │
   │                              │
   │  GET /api/health             │
   │ ─────────────────────────►  │
   │ ◄── {models, device, ollama} │
   │                              │
   │  POST /api/predict           │
   │  {age, ap_hi, ...}           │
   │ ─────────────────────────►  │
   │                    ┌────────┤
   │                    │ scale  │
   │                    │ infer  │
   │                    │ SHAP   │
   │                    │ LLM    │
   │                    └────────┤
   │ ◄── {risk, shap, explain} ── │
   │                              │
   │  updateGauge(prob)           │
   │  renderShapChart(labels,vals)│
   │  fillLLMCard(text, recs)     │
```

---

## File Structure

```
cvd_prediction/
│
├── data/
│   └── cardio_train.csv              ← Kaggle dataset (place here)
│
├── src/
│   ├── preprocess.py                 ← Step 1: clean + normalise
│   ├── feature_engineering.py        ← Step 2: 20-feature matrix
│   ├── model.py                      ← CNN-BiLSTM-Attention + FocalBCELoss
│   ├── train.py                      ← 5-fold training loop
│   ├── evaluate.py                   ← Ensemble metrics + plots
│   ├── explainer.py                  ← SHAP KernelExplainer
│   └── llm_explainer.py              ← Ollama clinical explanations
│
├── web/
│   ├── index.html                    ← Website HTML (hero + predictor + arch)
│   ├── style.css                     ← Dark navy theme, animations
│   └── app.js                        ← ECG canvas, gauge, SHAP chart, API calls
│
├── outputs/
│   ├── model_weights/
│   │   ├── base_scaler.pkl           ← MinMaxScaler for raw features
│   │   ├── feat_scaler.pkl           ← MinMaxScaler for engineered features
│   │   └── model_fold{1-5}.pt        ← PyTorch fold checkpoints
│   ├── plots/
│   │   ├── training_curves_fold*.png
│   │   ├── evaluation_panel.png
│   │   ├── shap_summary.png
│   │   ├── shap_beeswarm.png
│   │   └── shap_waterfall_{1,2,3}.png
│   └── reports/
│       ├── metrics.txt
│       ├── shap_values.npz
│       ├── X_test.npy
│       ├── test_probs.npy
│       └── llm_explanations.json
│
├── server.py                         ← FastAPI backend (port 8000)
├── app.py                            ← Gradio fallback UI (port 7860)
├── cvd_notebook.ipynb                ← Interactive Jupyter notebook
├── requirements.txt
├── README.md                         ← Quick-start guide
└── TECHNICAL_README.md               ← This file
```

---

## Run Order

```bash
# 1. Install dependencies
pip install -r requirements.txt
pip install lightgbm fastapi uvicorn

# 2. Train (or run everything in the notebook)
python src/train.py       # 5-fold DL training  (~5-10 min on Apple Silicon)
python src/evaluate.py    # Ensemble evaluation + plots
python src/explainer.py   # SHAP values         (~2-3 min)

# 3. Optional: LLM explanations
ollama serve              # in a separate terminal
python src/llm_explainer.py

# 4a. Website (recommended)
python server.py          # → http://localhost:8000

# 4b. Gradio UI (alternative)
python app.py             # → http://localhost:7860

# 4c. Notebook (interactive / EDA)
jupyter notebook cvd_notebook.ipynb
```

---

*CardioSense AI — For research and educational purposes only. Not a medical device.*
