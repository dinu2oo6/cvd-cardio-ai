"""
draw_architecture.py — Generates two publication-quality diagrams:
  1. Full pipeline flow diagram (data → output)
  2. Model architecture diagram (CNN-BiLSTM + FT-Transformer + Stacking)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Color palette ──────────────────────────────────────────────────────────────
C_DATA      = "#2196F3"   # blue    — data layer
C_PREP      = "#4CAF50"   # green   — preprocessing
C_DEEP      = "#9C27B0"   # purple  — deep learning
C_GBDT      = "#FF9800"   # orange  — GBDT models
C_ENSEMBLE  = "#F44336"   # red     — ensemble / meta
C_OUTPUT    = "#009688"   # teal    — output / explainability
C_EXTERNAL  = "#607D8B"   # grey    — external validation
C_TEXT      = "#FFFFFF"
C_ARROW     = "#424242"
C_BG        = "#FAFAFA"


def _box(ax, x, y, w, h, label, sublabel=None, color=C_DATA, fontsize=9, radius=0.03):
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        linewidth=1.2, edgecolor="white",
        facecolor=color, zorder=3,
    )
    ax.add_patch(box)
    if sublabel:
        ax.text(x, y + h * 0.12, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=C_TEXT, zorder=4)
        ax.text(x, y - h * 0.22, sublabel, ha="center", va="center",
                fontsize=fontsize - 1.5, color=C_TEXT, alpha=0.9, zorder=4)
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=C_TEXT, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label=None, color=C_ARROW, lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=12),
                zorder=2)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx + 0.015, my, label, fontsize=7, color=color,
                ha="left", va="center", style="italic", zorder=5)


def _line(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.2, ls="-"):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=2)


# ══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 1 — Full Pipeline Flow
# ══════════════════════════════════════════════════════════════════════════════

def draw_pipeline():
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    fig.text(0.5, 0.97, "CardioSense AI — Full Pipeline Flow",
             ha="center", va="top", fontsize=16, fontweight="bold", color="#212121")
    fig.text(0.5, 0.945, "Cleveland + Statlog → Feature Engineering → Deep Learning + GBDT Ensemble → Clinical Explainability",
             ha="center", va="top", fontsize=10, color="#616161")

    BW, BH = 0.11, 0.065  # default box width/height

    # ── Row 1: Data Sources (y=0.85) ──────────────────────────────────────────
    y1 = 0.85
    _box(ax, 0.15, y1, BW, BH, "UCI Cleveland", "303 rows", C_DATA)
    _box(ax, 0.28, y1, BW, BH, "UCI Statlog",   "270 rows", C_DATA)
    _box(ax, 0.72, y1, BW, BH, "UCI Hungarian", "282 rows\n(external)", C_EXTERNAL)
    _box(ax, 0.85, y1, BW, BH, "VA Long Beach", "105 rows\n(external)", C_EXTERNAL)

    # merge arrow
    _arrow(ax, 0.15, y1 - BH/2, 0.195, 0.76)
    _arrow(ax, 0.28, y1 - BH/2, 0.235, 0.76)

    # ── Row 2: Preprocessing (y=0.72) ─────────────────────────────────────────
    y2 = 0.72
    _box(ax, 0.215, y2, 0.17, BH,
         "Preprocessing",
         "Impute ? | Sanity filters | QuantileTransformer", C_PREP)
    _arrow(ax, 0.215, y2 - BH/2, 0.215, 0.655)

    # ── Row 3: Feature Engineering (y=0.625) ─────────────────────────────────
    y3 = 0.625
    _box(ax, 0.215, y3, 0.20, BH,
         "Feature Engineering",
         "13 raw → 27 clinical features  |  feat_scaler_cleveland", C_PREP)
    _arrow(ax, 0.215, y3 - BH/2, 0.215, 0.555)

    # ── Row 4: Cross-Val Split note ───────────────────────────────────────────
    y4 = 0.535
    _box(ax, 0.215, y4, 0.20, 0.05,
         "10-Fold Stratified CV  (80% train / 20% test)", None, "#78909C", fontsize=8)
    _arrow(ax, 0.215, y4 - 0.025, 0.215, 0.473)

    # ── Row 5: Model Training (y=0.44) ───────────────────────────────────────
    y5 = 0.44
    _box(ax, 0.08,  y5, 0.10, BH, "CNN-BiLSTM\nAttention",  "10 folds", C_DEEP)
    _box(ax, 0.20,  y5, 0.10, BH, "FT-Transformer",         "10 folds", C_DEEP)
    _box(ax, 0.315, y5, 0.09, BH, "LightGBM",   "Optuna 100", C_GBDT)
    _box(ax, 0.405, y5, 0.09, BH, "XGBoost",    "Optuna 100", C_GBDT)
    _box(ax, 0.495, y5, 0.09, BH, "CatBoost",   "default",    C_GBDT)

    # fan-out arrows from CV split
    for xm in [0.08, 0.20, 0.315, 0.405, 0.495]:
        _arrow(ax, 0.215, y4 - 0.025, xm, y5 + BH/2, color="#90A4AE", lw=1.0)

    # arrows down to OOF
    for xm in [0.08, 0.20, 0.315, 0.405, 0.495]:
        _arrow(ax, xm, y5 - BH/2, xm, 0.345, color="#B0BEC5", lw=1.0)

    # ── Row 6: OOF Probabilities (y=0.32) ────────────────────────────────────
    y6 = 0.32
    _box(ax, 0.08,  y6, 0.10, 0.05, "CNN OOF probs",  None, C_DEEP,   fontsize=7.5)
    _box(ax, 0.20,  y6, 0.10, 0.05, "FT OOF probs",   None, C_DEEP,   fontsize=7.5)
    _box(ax, 0.315, y6, 0.09, 0.05, "LGB OOF probs",  None, C_GBDT,   fontsize=7.5)
    _box(ax, 0.405, y6, 0.09, 0.05, "XGB OOF probs",  None, C_GBDT,   fontsize=7.5)
    _box(ax, 0.495, y6, 0.09, 0.05, "CAT OOF probs",  None, C_GBDT,   fontsize=7.5)

    for xm in [0.08, 0.20, 0.315, 0.405, 0.495]:
        _arrow(ax, xm, y6 - 0.025, 0.29, 0.258, color="#90A4AE", lw=1.0)

    # ── Row 7: Meta-learner (y=0.235) ────────────────────────────────────────
    y7 = 0.235
    _box(ax, 0.29, y7, 0.22, BH,
         "Stacked Meta-Learner",
         "LogisticRegression + Isotonic Calibration", C_ENSEMBLE)
    _arrow(ax, 0.29, y7 - BH/2, 0.29, 0.168)

    # ── Row 8: Outputs (y=0.14) ───────────────────────────────────────────────
    y8 = 0.14
    _box(ax, 0.10, y8, 0.10, BH, "Risk Score\n+ 95% CI", "MC Dropout", C_OUTPUT)
    _box(ax, 0.22, y8, 0.10, BH, "SHAP\nExplanation", "Feature impact", C_OUTPUT)
    _box(ax, 0.34, y8, 0.10, BH, "Counterfactual", "What-if actions", C_OUTPUT)
    _box(ax, 0.46, y8, 0.10, BH, "LLM Narrative", "Clinical text", C_OUTPUT)

    for xo in [0.10, 0.22, 0.34, 0.46]:
        _arrow(ax, 0.29, y7 - BH/2, xo, y8 + BH/2, color="#80CBC4", lw=1.0)

    # ── External validation branch ────────────────────────────────────────────
    # arrow from Hungarian/VA Long Beach down to external validation box
    _arrow(ax, 0.72, y1 - BH/2, 0.72, 0.44)
    _arrow(ax, 0.85, y1 - BH/2, 0.85, 0.44)
    _box(ax, 0.785, 0.415, 0.17, BH,
         "External Validation",
         "Same scalers, no retraining", C_EXTERNAL)
    _arrow(ax, 0.785, 0.415 - BH/2, 0.785, 0.32)
    _box(ax, 0.785, 0.295, 0.17, BH,
         "AUROC 0.8441 (HU)\nAUROC 0.7571 (VA)",
         "Cross-site generalizability", C_EXTERNAL)

    # dashed line connecting trained ensemble to external validation
    _line(ax, 0.40, y7, 0.70, y7, color=C_EXTERNAL, lw=1.2, ls="--")
    _arrow(ax, 0.70, y7, 0.785, 0.415 + BH/2, color=C_EXTERNAL, lw=1.2)
    ax.text(0.545, y7 + 0.015, "Trained ensemble applied →", fontsize=7.5,
            color=C_EXTERNAL, ha="center", style="italic")

    # ── Metric badge ──────────────────────────────────────────────────────────
    badge = FancyBboxPatch((0.60, 0.08), 0.18, 0.09,
                           boxstyle="round,pad=0.01,rounding_size=0.02",
                           linewidth=2, edgecolor=C_ENSEMBLE,
                           facecolor="#FFEBEE", zorder=3)
    ax.add_patch(badge)
    ax.text(0.69, 0.145, "Internal Test Set", ha="center", fontsize=8,
            fontweight="bold", color=C_ENSEMBLE, zorder=4)
    ax.text(0.69, 0.118, "AUROC  0.9708", ha="center", fontsize=9,
            fontweight="bold", color="#B71C1C", zorder=4)
    ax.text(0.69, 0.095, "Acc 93.9%  |  FP = 0", ha="center", fontsize=7.5,
            color="#C62828", zorder=4)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color=C_DATA,     label="Data Sources"),
        mpatches.Patch(color=C_PREP,     label="Preprocessing & Features"),
        mpatches.Patch(color=C_DEEP,     label="Deep Learning Models"),
        mpatches.Patch(color=C_GBDT,     label="GBDT Models"),
        mpatches.Patch(color=C_ENSEMBLE, label="Ensemble / Meta-learner"),
        mpatches.Patch(color=C_OUTPUT,   label="Output & Explainability"),
        mpatches.Patch(color=C_EXTERNAL, label="External Validation"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=8,
              framealpha=0.9, edgecolor="#BDBDBD", bbox_to_anchor=(1.0, 0.0))

    plt.tight_layout()
    out = OUT_DIR / "pipeline_flow.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 2 — Model Architecture Detail
# ══════════════════════════════════════════════════════════════════════════════

def draw_model_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))
    fig.patch.set_facecolor(C_BG)
    fig.suptitle("CardioSense AI — Model Architecture Detail",
                 fontsize=15, fontweight="bold", color="#212121", y=0.98)

    # ── Left: CNN-BiLSTM-Attention ────────────────────────────────────────────
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(C_BG)
    ax.set_title("CNN-BiLSTM-Attention Architecture",
                 fontsize=11, fontweight="bold", color=C_DEEP, pad=8)

    layers = [
        (0.5, 0.90, 0.55, 0.065, "Input",
         "Shape: (batch, 1, 27)  —  27 clinical features", C_DATA),
        (0.5, 0.79, 0.55, 0.065, "Conv1D Block × 3",
         "64→128→256 filters  |  kernel=3  |  ReLU + BatchNorm + Dropout(0.2)", C_DEEP),
        (0.5, 0.68, 0.55, 0.065, "BiLSTM Layer",
         "hidden=128  |  bidirectional  |  captures forward + backward patterns", C_DEEP),
        (0.5, 0.57, 0.55, 0.065, "Multi-Head Self-Attention",
         "heads=4  |  dim=128  |  learns feature interactions", C_DEEP),
        (0.5, 0.46, 0.55, 0.065, "Global Average Pooling",
         "Reduces sequence → single vector", C_DEEP),
        (0.5, 0.35, 0.55, 0.065, "Dense Head",
         "256 → 128 → 1  |  GELU activation  |  Dropout(0.3)", C_DEEP),
        (0.5, 0.24, 0.55, 0.065, "Sigmoid Output",
         "P(CVD)  ∈  [0, 1]", C_ENSEMBLE),
        (0.5, 0.12, 0.60, 0.065, "Loss: Focal BCE",
         "α=0.55  |  γ=2.0  |  label_smoothing=0.02  |  pos_weight balancing", C_GBDT),
    ]

    ys = [l[1] for l in layers]
    for i, (x, y, w, h, label, sub, color) in enumerate(layers):
        _box(ax, x, y, w, h, label, sub, color, fontsize=8.5)
        if i < len(layers) - 1:
            _arrow(ax, x, y - h/2, x, ys[i+1] + h/2, color="#9575CD", lw=1.5)

    # 10-fold badge
    badge2 = FancyBboxPatch((0.72, 0.85), 0.24, 0.075,
                             boxstyle="round,pad=0.01,rounding_size=0.02",
                             linewidth=1.5, edgecolor=C_DEEP,
                             facecolor="#EDE7F6", zorder=3)
    ax.add_patch(badge2)
    ax.text(0.84, 0.900, "Training", ha="center", fontsize=8,
            fontweight="bold", color=C_DEEP, zorder=4)
    ax.text(0.84, 0.876, "10-Fold CV", ha="center", fontsize=8, color=C_DEEP, zorder=4)
    ax.text(0.84, 0.855, "AdamW + CosineAnnealingLR", ha="center", fontsize=7,
            color=C_DEEP, zorder=4)

    # ── Right: FT-Transformer + Stacking ─────────────────────────────────────
    ax2 = axes[1]
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_facecolor(C_BG)
    ax2.set_title("FT-Transformer + Stacking Ensemble",
                  fontsize=11, fontweight="bold", color="#FF6F00", pad=8)

    # FT-Transformer column (left side of right panel)
    ft_layers = [
        (0.28, 0.90, 0.48, 0.065, "Input",
         "27 numeric features  (tabular)", C_DATA),
        (0.28, 0.79, 0.48, 0.065, "Feature Tokenizer",
         "Each feature → learned embedding  |  dim=64", "#5C6BC0"),
        (0.28, 0.68, 0.48, 0.065, "Transformer Encoder × 3",
         "Self-Attention + FFN  |  heads=8  |  dim=64  |  LayerNorm", "#5C6BC0"),
        (0.28, 0.57, 0.48, 0.065, "[CLS] Token Readout",
         "Classification token aggregates all features", "#5C6BC0"),
        (0.28, 0.46, 0.48, 0.065, "Dense + Sigmoid",
         "64 → 1  |  P(CVD)", C_ENSEMBLE),
    ]
    ft_ys = [l[1] for l in ft_layers]
    for i, (x, y, w, h, label, sub, color) in enumerate(ft_layers):
        _box(ax2, x, y, w, h, label, sub, color, fontsize=8.5)
        if i < len(ft_layers) - 1:
            _arrow(ax2, x, y - h/2, x, ft_ys[i+1] + h/2, color="#7986CB", lw=1.5)

    ax2.text(0.28, 0.38, "↓ 10-fold OOF probabilities",
             ha="center", fontsize=8, color="#5C6BC0", style="italic")

    # Stacking section
    y_stack_top = 0.30
    ax2.plot([0.04, 0.96], [y_stack_top + 0.01, y_stack_top + 0.01],
             color="#BDBDBD", lw=1, ls="--")
    ax2.text(0.5, y_stack_top + 0.03, "── Stacking Meta-Learner ──",
             ha="center", fontsize=8.5, color="#424242", fontweight="bold")

    # 5 input boxes
    inputs = [
        (0.10, "CNN\nOOF",  C_DEEP),
        (0.25, "FT\nOOF",   "#5C6BC0"),
        (0.40, "LGB\nOOF",  C_GBDT),
        (0.56, "XGB\nOOF",  C_GBDT),
        (0.72, "CAT\nOOF",  C_GBDT),
    ]
    for xi, lbl, col in inputs:
        _box(ax2, xi, 0.215, 0.10, 0.06, lbl, None, col, fontsize=8)
        _arrow(ax2, xi, 0.185, 0.50, 0.132, color="#B0BEC5", lw=1.0)

    _box(ax2, 0.50, 0.105, 0.55, 0.065,
         "Logistic Regression Meta-Learner",
         "Isotonic calibration  |  5-feature input  |  CV=5", C_ENSEMBLE)
    _arrow(ax2, 0.50, 0.072, 0.50, 0.022)
    _box(ax2, 0.50, 0.010, 0.55, 0.040,
         "Final CVD Risk Score  (calibrated probability)", None, C_OUTPUT, fontsize=9)

    # Performance annotation
    ax2.text(0.84, 0.215, "AUROC", ha="center", fontsize=8,
             color="#424242", fontweight="bold")
    scores = [("CNN",  "0.9327"), ("FT",   "0.9420"),
              ("LGB",  "0.9743"), ("XGB",  "0.9615"), ("CAT", "0.9439")]
    for i, (name, score) in enumerate(scores):
        ax2.text(0.78, 0.185 - i*0.028, f"{name}:", ha="left",
                 fontsize=7.5, color="#616161")
        ax2.text(0.92, 0.185 - i*0.028, score, ha="right",
                 fontsize=7.5, color="#212121", fontweight="bold")
    ax2.text(0.78, 0.185 - 5*0.028, "Ensemble:", ha="left",
             fontsize=7.5, color=C_ENSEMBLE, fontweight="bold")
    ax2.text(0.92, 0.185 - 5*0.028, "0.9708", ha="right",
             fontsize=8.5, color=C_ENSEMBLE, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / "model_architecture.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# DIAGRAM 3 — Feature Engineering Visual
# ══════════════════════════════════════════════════════════════════════════════

def draw_feature_engineering():
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    fig.suptitle("Feature Engineering — 13 Raw → 27 Clinical Features",
                 fontsize=14, fontweight="bold", color="#212121")

    # Raw features (left column)
    raw = [
        "age", "sex", "cp (chest pain)",
        "trestbps (resting BP)", "chol (cholesterol)",
        "fbs (fasting glucose)", "restecg (ECG)",
        "thalach (max HR)", "exang (exercise angina)",
        "oldpeak (ST depression)", "slope (ST slope)",
        "ca (# vessels)", "thal (thallium scan)",
    ]
    for i, feat in enumerate(raw):
        y = 0.91 - i * 0.065
        _box(ax, 0.13, y, 0.22, 0.055, feat, None, C_DATA, fontsize=8)

    ax.text(0.13, 0.96, "13 Raw UCI Features", ha="center",
            fontsize=10, fontweight="bold", color=C_DATA)

    # Engineered features (right column)
    engineered = [
        ("cp_asymptomatic + cp_typical",    "Chest pain type flags",         C_PREP),
        ("thal_reversible + thal_fixed",     "Thalassemia severity flags",    C_PREP),
        ("high_ca  (ca ≥ 2)",               "Multi-vessel disease marker",   C_PREP),
        ("hr_reserve = 220−age−thalach",     "Chronotropic reserve (cardiac)", C_DEEP),
        ("exang × oldpeak",                  "Combined stress test marker",   C_DEEP),
        ("slope × oldpeak",                  "ST morphology severity",        C_DEEP),
        ("clinical_risk_score",              "Weighted cardiologist formula", C_ENSEMBLE),
        ("chol × age / 1000",               "Age-adjusted cholesterol",      "#FF7043"),
        ("trestbps × age / 1000",           "Age-adjusted blood pressure",   "#FF7043"),
        ("age × sex",                        "Male sex risk amplifier",       "#FF7043"),
        ("thalach / (220 − age)",            "% theoretical max HR",         "#FF7043"),
        ("fbs × chol / 100",                "Diabetic hypercholesterolaemia","#FF7043"),
        ("QuantileTransformer norm",         "All 9 derived features scaled", C_GBDT),
        ("→ 27-feature matrix",              "Input to all 5 models",        C_OUTPUT),
    ]
    for i, (feat, desc, color) in enumerate(engineered):
        y = 0.91 - i * 0.062
        _box(ax, 0.65, y, 0.38, 0.052, feat, desc, color, fontsize=7.5)

    ax.text(0.65, 0.96, "14 Engineered Features (+13 raw = 27 total)",
            ha="center", fontsize=10, fontweight="bold", color=C_PREP)

    # Arrow in middle
    ax.annotate("", xy=(0.43, 0.50), xytext=(0.25, 0.50),
                arrowprops=dict(arrowstyle="-|>", color=C_PREP,
                                lw=3, mutation_scale=20), zorder=2)
    ax.text(0.34, 0.535, "Feature\nEngineering", ha="center",
            fontsize=9, fontweight="bold", color=C_PREP)

    plt.tight_layout()
    out = OUT_DIR / "feature_engineering_diagram.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    print("Drawing diagrams...")
    draw_pipeline()
    draw_model_architecture()
    draw_feature_engineering()
    print("\nAll diagrams saved to outputs/plots/")
    print("  pipeline_flow.png")
    print("  model_architecture.png")
    print("  feature_engineering_diagram.png")
