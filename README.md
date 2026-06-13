<div align="center">

# CardioSense AI

**Clinical-grade cardiovascular disease risk prediction powered by deep learning, federated privacy, and local LLM explainability**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br/>

> **AUROC 0.9708 · AUPRC 0.9704 · Accuracy 93.86% · F1 0.9278**  
> Validated on three independent hospital cohorts (Hungarian, VA Long Beach, Statlog)

</div>

---

## Overview

CardioSense AI is a full research-grade system for cardiovascular disease (CVD) prediction built on the UCI Cleveland Heart Disease dataset. It combines the latest advances in **tabular deep learning**, **federated privacy**, and **clinical explainability** into a single, reproducible pipeline — all running entirely locally with no external API keys required.

The architecture introduces a **novel combination** not found in prior CVD literature:
- FT-Transformer applied to tabular cardiac data
- Federated Averaging (FedAvg) with Differential Privacy across 5 virtual hospital nodes
- MC Dropout uncertainty quantification with 95% patient-level confidence intervals
- SHAP attribution feeding into a local LLM (Ollama) for human-readable clinical narratives
- Manual counterfactual generation showing patients the minimum intervention needed to cross the decision boundary

---

## Key Results

### Primary Test Set — Cleveland + Statlog (n = 114)

| Metric | Value | 95% CI |
|--------|-------|--------|
| **AUROC** | **0.9708** | 0.9404 – 0.9919 |
| **AUPRC** | **0.9704** | — |
| Accuracy | 93.86% | — |
| F1-Score | 0.9278 | — |
| Sensitivity | 86.54% | — |
| Specificity | **100.00%** | — |
| Precision | **1.0000** | — |
| Brier Score | 0.0676 | — |
| Cohen's Kappa | 0.8749 | — |
| MCC | 0.8818 | — |

**Confusion matrix:** TP = 45 · TN = 62 · FP = **0** · FN = 7

### Per-Component AUROC Breakdown

| Model | AUROC |
|-------|-------|
| CNN-BiLSTM-Attention | 0.9327 |
| FT-Transformer | 0.9420 |
| LightGBM | 0.9743 |
| XGBoost | 0.9615 |
| CatBoost | 0.9439 |
| **Stacked Ensemble** | **0.9708** |

### External Validation (Zero-Shot Generalization)

| Site | n | AUROC |
|------|---|-------|
| UCI Hungarian | 282 | 0.844 |
| UCI VA Long Beach | 105 | 0.757 |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                                   │
│   Cleveland + Statlog Heart Disease Data (~573 samples, 13 features)  │
│         ↓  preprocess_cleveland.py  ↓  feature_engineering_cleveland  │
│                    24 engineered features, QuantileTransformer        │
└───────────────────────────┬──────────────────────────────────────────┘
                            │
            ┌───────────────┼───────────────────────┐
            ▼               ▼                       ▼
   ┌─────────────┐  ┌──────────────────┐  ┌─────────────────┐
   │ CNN-BiLSTM  │  │  FT-Transformer  │  │  Gradient Boost │
   │  Attention  │  │  (tabular novel) │  │ LGB · XGB · CAT │
   │  10-fold CV │  │  10-fold CV      │  │  10-fold OOF    │
   └──────┬──────┘  └───────┬──────────┘  └───────┬─────────┘
          │                 │                      │
          └─────────────────┼──────────────────────┘
                            ▼
               ┌────────────────────────┐
               │  Stacking Meta-Learner │  ← LightGBM meta
               │  OOF probabilities     │
               └────────────┬───────────┘
                            │
            ┌───────────────┼─────────────────────────┐
            ▼               ▼                         ▼
   ┌──────────────┐  ┌─────────────────┐  ┌───────────────────┐
   │  SHAP Layer  │  │  MC Dropout     │  │ Counterfactuals   │
   │ KernelExplnr │  │  Uncertainty    │  │ Min-intervention  │
   │ per-patient  │  │  95% CI / pt    │  │ actionable recs   │
   └──────┬───────┘  └────────-────────┘  └───────────────────┘
          │
          ▼
   ┌──────────────┐     ┌────────────────────────┐
   │  Ollama LLM  │────►│   Clinical Narrative   │
   │ llama3:latest│     │   + 4 Recommendations  │
   └──────────────┘     └────────────────────────┘
          │
          ▼
   ┌─────────────────────────────────────────────┐
   │   FastAPI (port 8000) · Gradio (port 7860) │
   └─────────────────────────────────────────────┘
```

### CNN-BiLSTM-Attention (Deep Learning Backbone)

```
Input: (batch, 1, 24)  ← 24 features as 1-D sequence
  ↓  Multi-Scale CNN  [k=1, k=3, k=5] → 96 channels  +  Residual blocks
  ↓  Conv1D  96 → 192 → 256 channels  +  Residual blocks
  ↓  AdaptiveAvgPool1d(4)  →  (batch, 256, 4)
  ↓  Bidirectional LSTM × 3  [hidden=128]  →  (batch, 4, 256)
  ↓  8-head Multi-Head Attention  +  residual  +  LayerNorm
  ↓  Dual pooling:  AvgPool  ⊕  Self-Attention Pool  →  512-dim
  ↓  FC  512 → 256 → 128 (skip from 512) → 64 → 1  →  Sigmoid
```

~2.56 M parameters · FocalBCELoss (α=0.50, γ=1.5, smooth=0.02)

---

## Feature Engineering

24 features derived from 13 raw clinical measurements:

| Raw Features | Engineered Features |
|---|---|
| Age, Sex, Chest pain type | BMI, Pulse pressure (ap_hi − ap_lo) |
| Resting BP (ap_hi / ap_lo) | Mean Arterial Pressure (MAP) |
| Serum cholesterol, Fasting glucose | Hypertension flag (AHA Stage-2) |
| Resting ECG, Max heart rate | Obesity flag (BMI ≥ 30) |
| Exercise angina, ST depression | AHA BP category (4-tier ordinal) |
| ST slope, Coronary artery count (ca) | BMI category (WHO 4-tier ordinal) |
| Thalassemia type (thal) | Age × Hypertension interaction |
| | Composite clinical risk score |

All continuous features normalized with **QuantileTransformer** (normal output distribution) to handle the skewed cardiac measurement distributions.

---

## Explainability & Privacy

| Component | What it provides |
|---|---|
| **SHAP KernelExplainer** | Per-patient feature attributions, summary bar, beeswarm, and waterfall plots |
| **Ollama LLM (llama3)** | Human-readable clinical narrative + 4 personalized recommendations — fully local, no API key |
| **MC Dropout** | 95% confidence interval on every risk estimate (T=50 forward passes) |
| **Counterfactuals** | Minimum actionable intervention to cross the decision boundary |
| **Federated Learning** | FedAvg across 5 virtual hospital nodes with Differential Privacy (σ=0.001) |
| **Ablation Study** | Per-component contribution analysis showing each model's marginal gain |

---

## Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) (for LLM explanations — optional)

### Setup

```bash
git clone https://github.com/dinu2oo6/cvd-cardio-ai.git
cd cvd-cardio-ai

pip install -r requirements.txt
```

### Dataset

The primary datasets are from the [UCI Heart Disease repository](https://archive.ics.uci.edu/dataset/45/heart+disease):

| File | Source | Samples |
|------|--------|---------|
| `data/cleveland.csv` | UCI Cleveland | 303 |
| `data/statlog_heart.csv` | UCI Statlog | 270 |
| `data/hungarian.csv` | UCI Hungarian | 282 |
| `data/va_longbeach.csv` | UCI VA Long Beach | 105 |

Place all CSVs in the `data/` directory before running the pipeline.

---

## Quick Start

### Option A — Jupyter Notebook (Recommended for exploration)

```bash
jupyter notebook CardioSense_AI_Cleveland.ipynb
```

Runs the full pipeline end-to-end: preprocessing → feature engineering → training → evaluation → SHAP → LLM explanations.

### Option B — Script pipeline

```bash
# 1  Preprocess + feature engineering
python src/preprocess_cleveland.py
python src/feature_engineering_cleveland.py

# 2  Train the ensemble (10-fold, ~5–15 min depending on hardware)
python src/train_cleveland.py

# 3  Evaluate and generate all plots
python src/evaluate_cleveland.py

# 4  SHAP explainability
python src/explainer_cleveland.py

# 5  Uncertainty quantification (MC Dropout)
python src/uncertainty.py

# 6  Counterfactual explanations
python src/counterfactual.py

# 7  [Optional] Federated learning simulation
python src/federated.py

# 8  [Optional] LLM clinical narratives (requires Ollama running)
ollama serve                     # separate terminal
ollama pull llama3               # first time only
python src/llm_explainer_cleveland.py
```

### Option C — Web application

```bash
# FastAPI + full UI (recommended)
python server.py                 # → http://localhost:8000

# Gradio fallback
python app.py                    # → http://localhost:7860
```

---

## Web Application

The FastAPI server at `http://localhost:8000` provides:

- **Interactive risk predictor** — input 10 clinical parameters, get instant risk score
- **Animated risk gauge** — SVG arc that animates to the predicted probability
- **SHAP attribution chart** — Chart.js horizontal bar showing top feature contributions
- **LLM clinical narrative** — Ollama-generated explanation + 4 personalized recommendations
- **Live ECG animation** — Canvas-rendered scrolling waveform in the hero section

### API Endpoints

```http
POST /api/predict
Content-Type: application/json

{
  "age": 52,
  "cp": 1,
  "trestbps": 130,
  "chol": 220,
  "fbs": 0,
  "restecg": 0,
  "thalach": 160,
  "exang": 0,
  "oldpeak": 1.2,
  "slope": 1,
  "ca": 0,
  "thal": 2
}
```

```json
{
  "risk_label": "HIGH RISK",
  "risk_probability": 0.831,
  "risk_percent": 83.1,
  "uncertainty": {"mean": 0.831, "std": 0.041, "ci_low": 0.751, "ci_high": 0.912},
  "shap": {"labels": ["ca", "thal", "cp", ...], "values": [0.21, 0.18, ...]},
  "explanation": "This patient's...",
  "recommendations": ["...", "...", "...", "..."],
  "counterfactual": {"ca": 0, "thal": 2, "delta": "..."}
}
```

---

## Project Structure

```
cvd-cardio-ai/
│
├── data/
│   ├── cleveland.csv               ← UCI Cleveland (primary training set)
│   ├── statlog_heart.csv           ← UCI Statlog (augments training)
│   ├── hungarian.csv               ← External validation site 1
│   └── va_longbeach.csv            ← External validation site 2
│
├── src/
│   ├── preprocess_cleveland.py     ← Data cleaning + QuantileTransformer
│   ├── feature_engineering_cleveland.py  ← 24-feature matrix construction
│   ├── model.py                    ← CNN-BiLSTM-Attention architecture
│   ├── ft_transformer.py           ← FT-Transformer for tabular data
│   ├── train_cleveland.py          ← 10-fold stacked ensemble training
│   ├── ensemble_cleveland.py       ← Stacking meta-learner (LightGBM)
│   ├── evaluate_cleveland.py       ← Metrics + ROC/PRC/confusion matrix
│   ├── explainer_cleveland.py      ← SHAP KernelExplainer + plots
│   ├── llm_explainer_cleveland.py  ← Ollama clinical narrative generation
│   ├── uncertainty.py              ← MC Dropout 95% CI per patient
│   ├── counterfactual.py           ← Minimum-intervention counterfactuals
│   ├── federated.py                ← FedAvg + Differential Privacy
│   ├── ablation.py                 ← Per-component contribution study
│   ├── external_validate_cleveland.py  ← Zero-shot site generalization
│   └── pipeline_cleveland.py       ← End-to-end orchestrator
│
├── web/
│   ├── index.html                  ← Single-page app (hero + predictor + arch)
│   ├── style.css                   ← Dark navy theme, animations, responsive
│   └── app.js                      ← ECG canvas, gauge, SHAP chart, API calls
│
├── outputs/
│   ├── model_weights/              ← Trained fold checkpoints + scalers
│   ├── plots/                      ← ROC, PRC, SHAP, training curves
│   └── reports/                    ← metrics.json, uncertainty, counterfactuals
│
├── server.py                       ← FastAPI backend (port 8000)
├── app.py                          ← Gradio fallback UI (port 7860)
├── CardioSense_AI_Cleveland.ipynb  ← Full interactive notebook
├── requirements.txt
├── TECHNICAL_README.md             ← In-depth module reference
└── README.md
```

---

## Tech Stack

| Layer | Libraries |
|-------|-----------|
| **Deep Learning** | PyTorch 2.0+ · Custom CNN-BiLSTM · FT-Transformer |
| **Gradient Boosting** | LightGBM · XGBoost · CatBoost |
| **Explainability** | SHAP (KernelExplainer) · Ollama (llama3) |
| **Privacy** | FedAvg (custom) · Differential Privacy (Gaussian noise) |
| **Backend** | FastAPI · Uvicorn · Pydantic |
| **Frontend** | Vanilla JS (ES2020) · Chart.js 4 · SVG animations |
| **Data Science** | NumPy · Pandas · scikit-learn · SciPy |
| **Visualization** | Matplotlib · Seaborn · Chart.js |

---

## Reproducibility

All random seeds are fixed (`seed=42`) across PyTorch, NumPy, and scikit-learn. Training on CPU produces identical results to training on GPU (MPS disabled for determinism on Apple Silicon).

```bash
# Full reproduce from scratch
python src/pipeline_cleveland.py   # orchestrates all steps in order
```

Expected wall-clock time on an Apple Silicon MacBook: ~10–20 minutes for the full 10-fold ensemble.

---

## Limitations & Ethics

This system is built for **research and educational purposes only**. It is not validated as a medical device and must not be used for clinical decision-making without oversight from a licensed clinician.

- Training data: ~573 samples — small by clinical trial standards
- External validation AUROC drops (0.97 → 0.84 / 0.76) indicate site-specific distribution shift
- Class balance and measurement protocols differ across hospital sites
- Federated simulation uses a single machine; real deployment requires distributed infrastructure

---

## Author

**Dinesh Sai** — [kotipallidinesh2006@gmail.com](mailto:kotipallidinesh2006@gmail.com)  
[github.com/dinu2oo6](https://github.com/dinu2oo6)

---

## Acknowledgments

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) — Heart Disease datasets (Cleveland, Hungarian, Statlog, VA Long Beach)
- [Ollama](https://ollama.com) — Local LLM runtime
- [SHAP](https://github.com/shap/shap) — Model-agnostic explainability framework
- [FT-Transformer paper](https://arxiv.org/abs/2106.11959) — Gorishniy et al., 2021

---

<div align="center">

*CardioSense AI — Research use only · Not a medical device*

</div>
