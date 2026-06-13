"""
app.py — Gradio UI for CVD prediction with SHAP + Ollama explanations.
Run:  python app.py   then open http://localhost:7860
"""

import sys
import numpy as np
import torch
import joblib
import shap
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from feature_engineering import FEATURE_COLS
from model import CVDModel
from llm_explainer import (
    check_ollama_running,
    generate_clinical_explanation,
    MODEL_NAME,  # used in not-running message below
)

BASE_DIR    = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
def _get_device():
    if torch.cuda.is_available():   return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")
DEVICE = _get_device()
N_FOLDS     = 5

# ── module-level state ────────────────────────────────────────────────────────
_models      = []
_base_scaler = None
_feat_scaler = None
_bg_data     = None
_ollama_ok   = False
_explainer   = None


def _load_resources():
    global _models, _base_scaler, _feat_scaler, _bg_data, _ollama_ok, _explainer

    print("Loading model weights …")
    for fold in range(1, N_FOLDS + 1):
        wp = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if wp.exists():
            m = CVDModel(num_features=len(FEATURE_COLS), dropout=0.0).to(DEVICE)
            m.load_state_dict(torch.load(wp, map_location=DEVICE))
            m.eval()
            _models.append(m)
    if not _models:
        print("  [warn] No model weights found. Run train.py first.")

    bs_path = WEIGHTS_DIR / "base_scaler.pkl"
    fs_path = WEIGHTS_DIR / "feat_scaler.pkl"
    if bs_path.exists():
        _base_scaler = joblib.load(bs_path)
        print("  Base scaler loaded.")
    if fs_path.exists():
        _feat_scaler = joblib.load(fs_path)
        print("  Feature scaler loaded.")

    shap_path = REPORTS_DIR / "shap_values.npz"
    if shap_path.exists():
        data   = np.load(shap_path, allow_pickle=True)
        _bg_data = data["X_explain"][:200].astype(np.float32)
        print(f"  SHAP background: {_bg_data.shape}")

        @torch.no_grad()
        def _predict_fn(X):
            Xt  = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(DEVICE)
            res = [m(Xt).cpu().numpy() for m in _models]
            return np.mean(res, axis=0).flatten()

        _explainer = shap.KernelExplainer(_predict_fn, _bg_data)
    else:
        print("  [warn] shap_values.npz not found. Run explainer.py first.")

    _ollama_ok = check_ollama_running()


# ── normalisation helpers ─────────────────────────────────────────────────────

def _scale_base(age_y, height, weight, ap_hi, ap_lo):
    """Apply base MinMax scaler to the 5 continuous inputs."""
    if _base_scaler is None:
        # Fallback: rough manual normalisation
        return (
            (age_y  - 20) / 80,
            (height - 100) / 120,
            (weight - 30)  / 170,
            (ap_hi  - 60)  / 190,
            (ap_lo  - 40)  / 160,
        )
    row = np.array([[age_y, height, weight, ap_hi, ap_lo]])
    scaled = _base_scaler.transform(row)[0]
    return tuple(scaled)


def _scale_new(bmi, blood_diff, map_val, age_hyp):
    """Apply feat scaler to the 4 new continuous features."""
    if _feat_scaler is None:
        return bmi / 50.0, blood_diff / 100.0, map_val / 150.0, age_hyp
    row = np.array([[bmi, blood_diff, map_val, age_hyp]])
    scaled = _feat_scaler.transform(row)[0]
    return tuple(scaled)


# ── prediction pipeline ───────────────────────────────────────────────────────

@torch.no_grad()
def _ensemble_prob(X: np.ndarray) -> float:
    if not _models:
        return 0.5
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    probs = [m(Xt).item() for m in _models]
    return float(np.mean(probs))


def predict(
    age, ap_hi, ap_lo, height, weight,
    cholesterol, glucose, gender, smoker, active,
):
    # ── 1. map dropdown strings to numbers ───────────────────────────────────
    chol_val = {"Normal": 1, "Above normal": 2, "Well above normal": 3}[cholesterol]
    gluc_val = {"Normal": 1, "Above normal": 2, "Well above normal": 3}[glucose]
    gen_val  = {"Female": 1, "Male": 2}[gender]
    smk_val  = {"No": 0, "Yes": 1}[smoker]
    act_val  = {"No": 0, "Yes": 1}[active]

    # ── 2. engineered features (raw) ─────────────────────────────────────────
    height_m   = height / 100.0
    bmi_raw    = weight / (height_m ** 2)
    blood_diff_raw = ap_hi - ap_lo
    map_raw    = (2 * ap_lo + ap_hi) / 3.0
    hypertense = int(ap_hi >= 140 or ap_lo >= 90)
    obese      = int(bmi_raw >= 30)
    bmi_cat    = (0 if bmi_raw < 18.5 else 1 if bmi_raw < 25 else 2 if bmi_raw < 30 else 3) / 3.0
    bp_cat_raw = (
        0 if ap_hi < 120 and ap_lo < 80 else
        1 if ap_hi < 130 else
        2 if ap_hi < 140 else 3
    ) / 3.0

    risk_score = (
        hypertense * 3.0
        + (chol_val - 1)
        + (gluc_val - 1)
        + smk_val
        + obese
        + (1 - act_val)
    ) / 10.0

    # ── 3. scale ─────────────────────────────────────────────────────────────
    age_s, h_s, w_s, ap_hi_s, ap_lo_s = _scale_base(age, height, weight, ap_hi, ap_lo)
    age_hyp_raw = (age / 80.0) * hypertense      # un-scaled proxy
    bmi_s, bd_s, map_s, ah_s = _scale_new(bmi_raw, blood_diff_raw, map_raw, age_hyp_raw)

    # ── 4. assemble feature vector in FEATURE_COLS order ─────────────────────
    feat_dict = {
        "age_years"    : age_s,
        "gender"       : gen_val,
        "height"       : h_s,
        "weight"       : w_s,
        "ap_hi"        : ap_hi_s,
        "ap_lo"        : ap_lo_s,
        "cholesterol"  : chol_val,
        "gluc"         : gluc_val,
        "smoke"        : smk_val,
        "alco"         : 0,          # not in UI; default no alcohol
        "active"       : act_val,
        "BMI"          : bmi_s,
        "blood_diff"   : bd_s,
        "obese"        : obese,
        "hypertense"   : hypertense,
        "MAP"          : map_s,
        "bp_category"  : bp_cat_raw,
        "bmi_category" : bmi_cat,
        "age_hypertense": ah_s,
        "risk_score"   : risk_score,
    }
    X_vec = np.array([feat_dict[c] for c in FEATURE_COLS], dtype=np.float32)

    # ── 5. model inference ───────────────────────────────────────────────────
    prob       = _ensemble_prob(X_vec)
    risk_label = (
        "HIGH RISK"     if prob >= 0.65 else
        "MODERATE RISK" if prob >= 0.40 else
        "LOW RISK"
    )
    risk_display = f"{risk_label} — {prob*100:.1f}%"

    eng_info = (
        f"BMI: {bmi_raw:.1f}  |  "
        f"Blood diff: {blood_diff_raw:.0f} mmHg  |  "
        f"Hypertension: {'Yes' if hypertense else 'No'}"
    )

    # ── 6. SHAP ───────────────────────────────────────────────────────────────
    shap_fig = None
    shap_vals_for_llm = np.zeros(len(FEATURE_COLS))

    if _explainer is not None:
        try:
            print("Computing SHAP values, this may take 1-2 minutes…")
            sv = _explainer.shap_values(X_vec.reshape(1, -1), nsamples=50, silent=True)
            sv = np.array(sv).flatten()
            shap_vals_for_llm = sv

            top_n = min(12, len(FEATURE_COLS))
            top_idx = np.argsort(np.abs(sv))[::-1][:top_n]

            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ["#e74c3c" if v >= 0 else "#3498db" for v in sv[top_idx]]
            ax.barh(
                [FEATURE_COLS[i] for i in top_idx[::-1]],
                sv[top_idx[::-1]],
                color=colors[::-1],
            )
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP value")
            ax.set_title("Feature contribution (SHAP)")
            plt.tight_layout()
            shap_fig = fig
        except Exception as e:
            print(f"  SHAP error: {e}")

    # ── 7. LLM explanation ───────────────────────────────────────────────────
    explanation    = ""
    recommendations_text = ""

    if not _ollama_ok:
        explanation = (
            f"Ollama not running. "
            f"Start with: ollama serve && ollama pull {MODEL_NAME}"
        )
        recommendations_text = explanation
    else:
        llm_result = generate_clinical_explanation(
            patient_data   = feat_dict,
            shap_values    = shap_vals_for_llm,
            feature_names  = FEATURE_COLS,
            prediction_prob= prob,
        )
        explanation          = llm_result.get("explanation", "")
        recs                 = llm_result.get("recommendations", [])
        recommendations_text = "\n".join(f"• {r}" for r in recs)

    return risk_display, eng_info, shap_fig, explanation, recommendations_text


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(title="CVD Risk Predictor", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# Cardiovascular Disease Risk Predictor\n"
            "Powered by CNN-BiLSTM-Attention + SHAP + Ollama (local LLM)\n"
        )

        with gr.Row():
            # ── LEFT: inputs ─────────────────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### Patient Information")
                age    = gr.Slider(30, 70, value=52, step=1,  label="Age (years)")
                ap_hi  = gr.Slider(60, 250, value=120, step=1, label="Systolic BP (mmHg)")
                ap_lo  = gr.Slider(40, 150, value=80, step=1,  label="Diastolic BP (mmHg)")
                height = gr.Slider(140, 200, value=165, step=1, label="Height (cm)")
                weight = gr.Slider(40, 150, value=70, step=1,  label="Weight (kg)")
                chol   = gr.Dropdown(
                    ["Normal", "Above normal", "Well above normal"],
                    value="Normal", label="Cholesterol"
                )
                gluc   = gr.Dropdown(
                    ["Normal", "Above normal", "Well above normal"],
                    value="Normal", label="Glucose"
                )
                gender = gr.Dropdown(["Female", "Male"], value="Female", label="Gender")
                smoke  = gr.Dropdown(["No", "Yes"], value="No", label="Smoker")
                active = gr.Dropdown(["Yes", "No"], value="Yes", label="Physically Active")
                btn    = gr.Button("Analyse Patient", variant="primary")

            # ── RIGHT: outputs ────────────────────────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### Results")
                risk_out   = gr.Textbox(label="Risk Assessment", lines=1)
                eng_out    = gr.Textbox(label="Engineered Features", lines=1)
                shap_out   = gr.Plot(label="SHAP Feature Importance")
                exp_out    = gr.Textbox(label="Clinical Explanation", lines=6)
                rec_out    = gr.Textbox(label="Recommendations", lines=6)

        btn.click(
            fn      = predict,
            inputs  = [age, ap_hi, ap_lo, height, weight, chol, gluc, gender, smoke, active],
            outputs = [risk_out, eng_out, shap_out, exp_out, rec_out],
        )

    return demo


if __name__ == "__main__":
    _load_resources()
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860, share=False)
