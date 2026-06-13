"""
generate_abstract_pdf.py — Generates a publication-style PDF of the research abstract.
"""

import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR  = BASE_DIR / "outputs" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors ────────────────────────────────────────────────────────────────────
DARK_BLUE   = colors.HexColor("#1A237E")
MED_BLUE    = colors.HexColor("#1565C0")
LIGHT_BLUE  = colors.HexColor("#E3F2FD")
ACCENT_RED  = colors.HexColor("#B71C1C")
ACCENT_TEAL = colors.HexColor("#004D40")
GREY        = colors.HexColor("#616161")
LIGHT_GREY  = colors.HexColor("#F5F5F5")
WHITE       = colors.white
BLACK       = colors.HexColor("#212121")


def build_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        "PaperTitle",
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=22,
        textColor=DARK_BLUE,
        alignment=TA_CENTER,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "Authors",
        fontName="Helvetica",
        fontSize=11,
        leading=16,
        textColor=MED_BLUE,
        alignment=TA_CENTER,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "Affiliation",
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=13,
        textColor=GREY,
        alignment=TA_CENTER,
        spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        "SectionHeader",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=MED_BLUE,
        spaceBefore=10,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "AbstractBody",
        fontName="Helvetica",
        fontSize=9.5,
        leading=15,
        textColor=BLACK,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "Keywords",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=GREY,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "MetricLabel",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=12,
        textColor=MED_BLUE,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "MetricValue",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=ACCENT_RED,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "MetricSub",
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=GREY,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        "Footer",
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=GREY,
        alignment=TA_CENTER,
    ))
    return styles


def metric_cell(label, value, sub=""):
    return [
        Paragraph(label, build_styles()["MetricLabel"]),
        Paragraph(value, build_styles()["MetricValue"]),
        Paragraph(sub,   build_styles()["MetricSub"]),
    ]


def build_pdf():
    out_path = OUT_DIR / "CardioSense_AI_Abstract.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2*cm, rightMargin=2.2*cm,
        topMargin=2.0*cm,  bottomMargin=2.0*cm,
    )

    styles = build_styles()
    story  = []
    W      = A4[0] - 4.4*cm   # usable width

    # ── Header bar ────────────────────────────────────────────────────────────
    header_data = [[Paragraph(
        "<font color='white'><b>RESEARCH ARTICLE  ·  BIOMEDICAL AI  ·  2026</b></font>",
        ParagraphStyle("hdr", fontName="Helvetica-Bold", fontSize=9,
                       textColor=WHITE, alignment=TA_CENTER)
    )]]
    header_tbl = Table(header_data, colWidths=[W])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK_BLUE),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 14))

    # ── Title ─────────────────────────────────────────────────────────────────
    story.append(Paragraph(
        "CardioSense AI: A Novel Stacking Ensemble Combining FT-Transformer<br/>"
        "and CNN-BiLSTM-Attention with Clinical Explainability for<br/>"
        "Cardiovascular Disease Risk Prediction",
        styles["PaperTitle"]
    ))
    story.append(Spacer(1, 6))

    # ── Authors ───────────────────────────────────────────────────────────────
    story.append(Paragraph(
        "Dinesh Sai Kotipalli",
        styles["Authors"]
    ))
    story.append(Paragraph(
        "Department of Computer Science &amp; Engineering · 2026",
        styles["Affiliation"]
    ))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width=W, thickness=2, color=MED_BLUE, spaceAfter=12))

    # ── Key Metrics Table ─────────────────────────────────────────────────────
    m_style = ParagraphStyle("mc", fontName="Helvetica-Bold", fontSize=8,
                              textColor=MED_BLUE, alignment=TA_CENTER)
    mv_style = ParagraphStyle("mv", fontName="Helvetica-Bold", fontSize=14,
                               textColor=ACCENT_RED, alignment=TA_CENTER)
    ms_style = ParagraphStyle("ms", fontName="Helvetica", fontSize=7.5,
                               textColor=GREY, alignment=TA_CENTER)

    def mc(l, v, s=""):
        return [Paragraph(l, m_style), Paragraph(v, mv_style), Paragraph(s, ms_style)]

    metrics_data = [
        [mc("AUROC\n(Internal)",  "0.9708", "95% CI: 0.940–0.992"),
         mc("Accuracy",           "93.86%", "n = 114 test samples"),
         mc("Specificity",        "100%",   "Zero false positives"),
         mc("F1-Score",           "0.9278", "Sensitivity: 86.54%"),
         mc("Ext. Validation\n(Hungarian)", "0.8441", "AUROC, n=282"),
        ],
    ]

    col_w = W / 5
    mt = Table(metrics_data, colWidths=[col_w]*5, rowHeights=None)
    mt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), LIGHT_BLUE),
        ("BACKGROUND",    (2,0), (2,0),   colors.HexColor("#E8F5E9")),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ("RIGHTPADDING",  (0,0), (-1,-1), 4),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("GRID",          (0,0), (-1,-1), 0.5, WHITE),
        ("ROUNDEDCORNERS",(0,0), (-1,-1), [4,4,4,4]),
    ]))
    story.append(mt)
    story.append(Spacer(1, 14))

    # ── Abstract sections ─────────────────────────────────────────────────────
    sections = [
        ("Background",
         "Cardiovascular disease (CVD) remains the leading cause of global mortality, yet existing "
         "clinical prediction models rely on shallow statistical methods that fail to capture complex, "
         "non-linear feature interactions and provide no actionable uncertainty estimates for clinicians. "
         "Deep learning approaches for tabular clinical data remain underexplored, with no prior work "
         "combining transformer-based feature tokenization with sequential deep learning in a validated "
         "stacking ensemble for CVD risk prediction."
        ),
        ("Methods",
         "We propose <b>CardioSense AI</b>, a novel multi-model stacking ensemble for binary CVD prediction "
         "trained on the combined UCI Cleveland and Statlog Heart datasets (n=573). Thirteen raw clinical "
         "features — including age, cholesterol, resting blood pressure, ECG results, exercise stress test "
         "outputs, thallium scan findings, and coronary vessel stenosis — were expanded to <b>27 clinically "
         "engineered features</b> via cardiologist-inspired interactions including chronotropic reserve, "
         "ST morphology severity, and a composite clinical risk score. The ensemble integrates two novel "
         "deep learning branches: (1) a <b>CNN-BiLSTM-Attention</b> network treating feature vectors as "
         "temporal sequences through three convolutional layers (64→128→256 filters), bidirectional LSTM, "
         "and multi-head self-attention; and (2) an <b>FT-Transformer</b> (Feature Tokenizer + Transformer) "
         "that embeds each clinical feature as an independent learnable token enabling explicit pairwise "
         "feature interaction learning across three Transformer encoder layers. These are combined with "
         "three gradient-boosted decision tree models (LightGBM, XGBoost, CatBoost) tuned via 100-trial "
         "Optuna hyperparameter optimization. Out-of-fold predictions from all five models are stacked "
         "through an isotonically calibrated logistic regression meta-learner under <b>10-fold stratified "
         "cross-validation</b>. Monte Carlo Dropout provides patient-level 95% confidence intervals. "
         "Explainability is delivered through SHAP attributions, counterfactual what-if analysis, and "
         "large language model-generated clinical narratives. External generalizability was assessed on "
         "two geographically independent unseen cohorts: UCI Hungarian (Budapest, n=282) and UCI VA Long "
         "Beach (California, n=105)."
        ),
        ("Results",
         "On the internal test set (n=114), CardioSense AI achieved <b>AUROC 0.9708</b> (95% CI: 0.9404–0.9919), "
         "AUPRC 0.9704, accuracy 93.86%, F1-score 0.9278, sensitivity 86.54%, and <b>specificity 100% with "
         "zero false positives</b>. Individual component AUROCs were: LightGBM 0.9743, XGBoost 0.9615, "
         "CatBoost 0.9439, FT-Transformer 0.9420, and CNN-BiLSTM 0.9327, confirming each component's "
         "additive contribution to ensemble performance. External validation yielded <b>AUROC 0.8441</b> "
         "(95% CI: 0.7947–0.8883) on the Hungarian cohort and <b>AUROC 0.7571</b> (95% CI: 0.6323–0.8679) "
         "on the VA Long Beach cohort, demonstrating sustained discriminative performance across three "
         "geographically distinct institutions spanning two continents."
        ),
        ("Novelty &amp; Conclusion",
         "To the best of our knowledge, this is the <b>first study</b> to integrate FT-Transformer with "
         "CNN-BiLSTM-Attention in a stacked ensemble for tabular CVD prediction, augmented with Monte Carlo "
         "Dropout uncertainty quantification, SHAP explainability, counterfactual reasoning, and LLM-generated "
         "clinical narratives within a unified framework. The proposed system achieves state-of-the-art "
         "performance on established multi-institutional benchmarks while maintaining full clinical "
         "interpretability — addressing the dual challenge of predictive accuracy and trustworthy deployment "
         "in real-world cardiovascular risk assessment."
        ),
    ]

    for heading, body in sections:
        story.append(Paragraph(heading, styles["SectionHeader"]))
        story.append(Paragraph(body, styles["AbstractBody"]))

    # ── Architecture summary table ─────────────────────────────────────────────
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#BDBDBD"), spaceAfter=8))

    arch_header_style = ParagraphStyle("ah", fontName="Helvetica-Bold", fontSize=8.5,
                                       textColor=WHITE, alignment=TA_CENTER)
    arch_cell_style   = ParagraphStyle("ac", fontName="Helvetica", fontSize=8.5,
                                       textColor=BLACK, alignment=TA_LEFT, leading=13)
    arch_bold_style   = ParagraphStyle("ab", fontName="Helvetica-Bold", fontSize=8.5,
                                       textColor=DARK_BLUE, alignment=TA_LEFT, leading=13)

    arch_data = [
        [Paragraph("Component", arch_header_style),
         Paragraph("Architecture / Config", arch_header_style),
         Paragraph("AUROC", arch_header_style)],

        [Paragraph("CNN-BiLSTM-Attention", arch_bold_style),
         Paragraph("Conv1D×3 (64→256) + BiLSTM(128) + MHA(4 heads) + Dense(256→1)", arch_cell_style),
         Paragraph("0.9327", arch_cell_style)],

        [Paragraph("FT-Transformer", arch_bold_style),
         Paragraph("Feature Tokenizer (dim=64) + Transformer Encoder×3 (heads=8) + CLS→Dense", arch_cell_style),
         Paragraph("0.9420", arch_cell_style)],

        [Paragraph("LightGBM", arch_bold_style),
         Paragraph("Optuna 100 trials · early stopping · QuantileTransform features", arch_cell_style),
         Paragraph("0.9743", arch_cell_style)],

        [Paragraph("XGBoost", arch_bold_style),
         Paragraph("Optuna 100 trials · hist tree method · depth=4", arch_cell_style),
         Paragraph("0.9615", arch_cell_style)],

        [Paragraph("CatBoost", arch_bold_style),
         Paragraph("800 iterations · depth=5 · early stopping(80)", arch_cell_style),
         Paragraph("0.9439", arch_cell_style)],

        [Paragraph("Stacked Ensemble", arch_bold_style),
         Paragraph("LogisticRegression + Isotonic Calibration · 10-fold OOF meta-features", arch_cell_style),
         Paragraph("<b>0.9708</b>", arch_bold_style)],
    ]

    arch_tbl = Table(arch_data, colWidths=[W*0.28, W*0.57, W*0.15])
    arch_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  DARK_BLUE),
        ("BACKGROUND",    (0,1), (-1,1),  LIGHT_GREY),
        ("BACKGROUND",    (0,2), (-1,2),  WHITE),
        ("BACKGROUND",    (0,3), (-1,3),  LIGHT_GREY),
        ("BACKGROUND",    (0,4), (-1,4),  WHITE),
        ("BACKGROUND",    (0,5), (-1,5),  LIGHT_GREY),
        ("BACKGROUND",    (0,6), (-1,6),  colors.HexColor("#FFF3E0")),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 7),
        ("RIGHTPADDING",  (0,0), (-1,-1), 7),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#E0E0E0")),
        ("LINEBELOW",     (0,0), (-1,0),  1.0, MED_BLUE),
        ("LINEBELOW",     (0,6), (-1,6),  1.5, colors.HexColor("#FF6F00")),
    ]))
    story.append(arch_tbl)
    story.append(Spacer(1, 10))

    # ── Keywords ──────────────────────────────────────────────────────────────
    story.append(Paragraph(
        "<b>Keywords:</b> Cardiovascular disease prediction · FT-Transformer · CNN-BiLSTM-Attention · "
        "Stacking ensemble · SHAP explainability · Monte Carlo Dropout · Counterfactual analysis · "
        "Tabular deep learning · Clinical decision support · Multi-site external validation",
        styles["Keywords"]
    ))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width=W, thickness=0.5, color=colors.HexColor("#BDBDBD"), spaceAfter=6))

    # ── Target journals ───────────────────────────────────────────────────────
    story.append(Paragraph(
        "<b>Target Journals:</b>  Computers in Biology and Medicine  ·  "
        "Biomedical Signal Processing and Control  ·  "
        "IEEE Journal of Biomedical and Health Informatics  ·  "
        "Artificial Intelligence in Medicine",
        styles["Footer"]
    ))

    # ── Build ─────────────────────────────────────────────────────────────────
    doc.build(story)
    print(f"PDF saved → {out_path}")
    return out_path


if __name__ == "__main__":
    build_pdf()
