"""
llm_explainer_cleveland.py — LLM clinical explanations for Cleveland+Statlog data.

Reads shap_values.npz (written by explainer_cleveland.py) and generates
structured clinical narratives via Ollama/Llama3 for each patient.
Cleveland feature names differ from Kaggle — patient formatting updated accordingly.
"""

import json
import numpy as np
import requests
from pathlib import Path
from tqdm import tqdm

MODEL_NAME  = "llama3:latest"
OLLAMA_URL  = "http://localhost:11434/api/generate"
OLLAMA_ROOT = "http://localhost:11434"
TIMEOUT     = 180

BASE_DIR    = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CP_MAP   = {1: "Typical angina", 2: "Atypical angina",
            3: "Non-anginal pain", 4: "Asymptomatic"}
THAL_MAP = {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}
SLOPE_MAP= {1: "Upsloping", 2: "Flat", 3: "Downsloping"}


def check_ollama_running() -> bool:
    try:
        r = requests.get(OLLAMA_ROOT, timeout=5)
        if r.status_code < 500:
            print(f"Ollama running ({MODEL_NAME}).")
            return True
    except requests.exceptions.ConnectionError:
        pass
    print(f"Ollama not running. Start: ollama serve && ollama pull {MODEL_NAME}")
    return False


def _format_patient_cleveland(patient_data: dict) -> str:
    age     = patient_data.get("age", 55)
    sex     = "Male" if patient_data.get("sex", 1) >= 0.5 else "Female"
    cp_val  = int(round(patient_data.get("cp", 4)))
    cp_str  = CP_MAP.get(cp_val, "Asymptomatic")
    trestbps= patient_data.get("trestbps", 130)
    chol    = patient_data.get("chol", 250)
    fbs     = "Yes (>120 mg/dL)" if patient_data.get("fbs", 0) >= 0.5 else "No"
    thalach = patient_data.get("thalach", 150)
    exang   = "Yes" if patient_data.get("exang", 0) >= 0.5 else "No"
    oldpeak = patient_data.get("oldpeak", 1.0)
    slope_v = int(round(patient_data.get("slope", 2)))
    slope_s = SLOPE_MAP.get(slope_v, "Flat")
    ca      = int(round(patient_data.get("ca", 0)))
    thal_v  = int(round(patient_data.get("thal", 3)))
    thal_s  = THAL_MAP.get(thal_v, "Normal")

    return (
        f"- Sex: {sex}\n"
        f"- Age: {age:.0f} years\n"
        f"- Chest pain type: {cp_str}\n"
        f"- Resting blood pressure: {trestbps:.0f} mmHg\n"
        f"- Serum cholesterol: {chol:.0f} mg/dL\n"
        f"- Fasting blood sugar >120 mg/dL: {fbs}\n"
        f"- Max heart rate achieved: {thalach:.0f} bpm\n"
        f"- Exercise-induced angina: {exang}\n"
        f"- ST depression (oldpeak): {oldpeak:.1f}\n"
        f"- ST slope: {slope_s}\n"
        f"- Fluoroscopy vessels: {ca}\n"
        f"- Thalassemia: {thal_s}"
    )


def _build_prompt_cleveland(
    patient_data    : dict,
    shap_values     : np.ndarray,
    feature_names   : list,
    prediction_prob : float,
    uncertainty_ci  : dict = None,
) -> str:
    prob_pct   = prediction_prob * 100
    risk_level = (
        "HIGH"     if prediction_prob >= 0.65 else
        "MODERATE" if prediction_prob >= 0.40 else
        "LOW"
    )

    top3_idx   = np.argsort(np.abs(shap_values))[::-1][:3]
    top3_lines = "\n".join(
        f"  - {feature_names[i]}: SHAP = {shap_values[i]:+.4f}"
        for i in top3_idx
    )

    ci_section = ""
    if uncertainty_ci:
        lo   = uncertainty_ci.get("ci_lower", 0) * 100
        hi   = uncertainty_ci.get("ci_upper", 0) * 100
        conf = uncertainty_ci.get("confidence_label", "MODERATE")
        ci_section = f"\nModel confidence: {conf} (95% CI: {lo:.1f}%–{hi:.1f}%)"

    patient_str = _format_patient_cleveland(patient_data)

    return f"""You are a cardiologist AI assistant providing clinical risk assessment using the UCI Cleveland Heart Disease dataset features.

PATIENT PROFILE:
{patient_str}

PREDICTION: {prob_pct:.1f}% CVD risk — {risk_level} RISK{ci_section}

TOP RISK DRIVERS (SHAP analysis):
{top3_lines}

Your tasks:
Task 1 — Write a clinical explanation (3-4 sentences) covering the key risk factors and their clinical significance.
Task 2 — List exactly 4 specific, evidence-based recommendations tailored to this patient's profile.
Task 3 — Write a 30/60/90-day action plan with concrete milestones.

Format your response EXACTLY as:
EXPLANATION:
<paragraph>

RECOMMENDATIONS:
- <rec 1>
- <rec 2>
- <rec 3>
- <rec 4>

ACTION_PLAN:
30 days: <milestone>
60 days: <milestone>
90 days: <milestone>"""


def parse_response(raw_text: str) -> dict:
    explanation     = ""
    recommendations = []
    action_plan     = {"30_days": "", "60_days": "", "90_days": ""}

    text = raw_text.strip()

    if "EXPLANATION:" in text:
        after_exp = text.split("EXPLANATION:", 1)[1]
        if "RECOMMENDATIONS:" in after_exp:
            exp_block = after_exp.split("RECOMMENDATIONS:", 1)[0]
            after_rec = after_exp.split("RECOMMENDATIONS:", 1)[1]
            explanation = exp_block.strip()
        else:
            explanation = after_exp.strip()
            after_rec   = ""

        if "ACTION_PLAN:" in after_rec:
            rec_block  = after_rec.split("ACTION_PLAN:", 1)[0]
            plan_block = after_rec.split("ACTION_PLAN:", 1)[1]
        else:
            rec_block  = after_rec
            plan_block = ""

        for line in rec_block.splitlines():
            line = line.strip()
            if line.startswith("-"):
                recommendations.append(line.lstrip("-").strip())

        for line in plan_block.splitlines():
            line = line.strip()
            if line.startswith("30 days:"):
                action_plan["30_days"] = line.replace("30 days:", "").strip()
            elif line.startswith("60 days:"):
                action_plan["60_days"] = line.replace("60 days:", "").strip()
            elif line.startswith("90 days:"):
                action_plan["90_days"] = line.replace("90 days:", "").strip()
    else:
        explanation = text

    return {
        "explanation":     explanation,
        "recommendations": recommendations[:4],
        "action_plan":     action_plan,
    }


def generate_clinical_explanation(
    patient_data    : dict,
    shap_values     : np.ndarray,
    feature_names   : list,
    prediction_prob : float,
    uncertainty_ci  : dict = None,
) -> dict:
    prompt = _build_prompt_cleveland(
        patient_data, shap_values, feature_names, prediction_prob, uncertainty_ci
    )
    payload = {
        "model":   MODEL_NAME,
        "prompt":  prompt,
        "stream":  False,
        "options": {"temperature": 0.3, "top_p": 0.9, "num_predict": 700},
    }
    try:
        resp   = requests.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
        resp.raise_for_status()
        raw    = resp.json().get("response", "")
        result = parse_response(raw)
    except requests.exceptions.ConnectionError:
        result = {
            "explanation": f"Ollama not running. Start: ollama serve && ollama pull {MODEL_NAME}",
            "recommendations": ["Start Ollama", f"Pull model: {MODEL_NAME}",
                                 "Re-run explainer", "Check port 11434"],
            "action_plan": {"30_days": "", "60_days": "", "90_days": ""},
        }
    except Exception as e:
        result = {
            "explanation": f"LLM call failed: {e}",
            "recommendations": [],
            "action_plan": {},
        }

    risk_level = (
        "HIGH"     if prediction_prob >= 0.65 else
        "MODERATE" if prediction_prob >= 0.40 else
        "LOW"
    )
    result["risk_level"]       = risk_level
    result["risk_probability"] = round(float(prediction_prob), 4)
    if uncertainty_ci:
        result["confidence_interval"] = {
            "lower":      round(float(uncertainty_ci.get("ci_lower", 0)), 4),
            "upper":      round(float(uncertainty_ci.get("ci_upper", 0)), 4),
            "confidence": uncertainty_ci.get("confidence_label", "MODERATE"),
        }
    return result


def run_llm_explainer():
    shap_path = REPORTS_DIR / "shap_values.npz"
    if not shap_path.exists():
        raise FileNotFoundError(
            "Run explainer_cleveland.py first to generate shap_values.npz"
        )

    data          = np.load(shap_path, allow_pickle=True)
    shap_values   = data["shap_values"]
    X_explain     = data["X_explain"]
    p_explain     = data["p_explain"]
    feature_names = data["feature_names"].tolist()
    print(f"Loaded SHAP data: {len(X_explain)} patients, {len(feature_names)} features")

    # Load uncertainty results if available
    unc_path = REPORTS_DIR / "cleveland_uncertainty_results.json"
    unc_list = None
    if unc_path.exists():
        with open(unc_path) as f:
            unc_raw = json.load(f)
        unc_list = []
        for i in range(len(X_explain)):
            if i < len(unc_raw.get("mean", [])):
                unc_list.append({
                    "ci_lower":         unc_raw["ci_lower"][i],
                    "ci_upper":         unc_raw["ci_upper"][i],
                    "confidence_label": unc_raw["confidence"][i],
                })
            else:
                unc_list.append(None)

    results   = []
    n         = min(10, len(X_explain))
    ollama_ok = check_ollama_running()

    for i in tqdm(range(n), desc="Generating Cleveland explanations"):
        patient_data = dict(zip(feature_names, X_explain[i].tolist()))
        unc_data     = unc_list[i] if unc_list else None

        result = generate_clinical_explanation(
            patient_data    = patient_data,
            shap_values     = shap_values[i],
            feature_names   = feature_names,
            prediction_prob = float(p_explain[i]),
            uncertainty_ci  = unc_data,
        )
        result["patient_index"] = i
        results.append(result)

        if not ollama_ok:
            print("  Ollama unavailable — using placeholder.")
            break

    out_path = REPORTS_DIR / "llm_explanations.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} explanations → {out_path}")
    return results


if __name__ == "__main__":
    run_llm_explainer()
