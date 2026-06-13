"""
llm_explainer.py — Counterfactual-aware LLM clinical explanations via Ollama.

Upgrades vs v1:
  - Includes counterfactual "what-if" scenarios in the prompt
  - Includes MC Dropout confidence intervals in the prompt
  - Generates 30/60/90-day personalized action plan
  - Structured JSON output for UI display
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

CHOLESTEROL_MAP = {1: "Normal", 2: "Above normal", 3: "Well above normal"}
GLUCOSE_MAP     = {1: "Normal", 2: "Above normal", 3: "Well above normal"}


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


def _format_patient(patient_data: dict) -> str:
    chol   = CHOLESTEROL_MAP.get(int(round(patient_data.get("cholesterol", 1))), "Normal")
    gluc   = GLUCOSE_MAP.get(int(round(patient_data.get("gluc", 1))), "Normal")
    hyp    = "Yes" if patient_data.get("hypertense", 0) >= 0.5 else "No"
    smoke  = "Yes" if patient_data.get("smoke", 0) >= 0.5 else "No"
    active = "Yes" if patient_data.get("active", 1) >= 0.5 else "No"
    gender = "Male" if patient_data.get("gender", 1) >= 1.5 else "Female"

    age   = patient_data.get("age_years_raw", patient_data.get("age_years", 50))
    ap_hi = patient_data.get("ap_hi_raw", 140)
    ap_lo = patient_data.get("ap_lo_raw", 90)
    bmi   = patient_data.get("BMI_raw", 28)

    return (
        f"- Gender: {gender}\n"
        f"- Age: {age:.0f} years\n"
        f"- Systolic BP: {ap_hi:.0f} mmHg\n"
        f"- Diastolic BP: {ap_lo:.0f} mmHg\n"
        f"- BMI: {bmi:.1f}\n"
        f"- Hypertension: {hyp}\n"
        f"- Cholesterol: {chol}\n"
        f"- Glucose: {gluc}\n"
        f"- Smoker: {smoke}\n"
        f"- Physically active: {active}"
    )


def _build_prompt(
    patient_data     : dict,
    shap_values      : np.ndarray,
    feature_names    : list,
    prediction_prob  : float,
    counterfactuals  : list = None,
    uncertainty_ci   : dict = None,
) -> str:
    prob_pct   = prediction_prob * 100
    risk_level = (
        "HIGH"     if prediction_prob >= 0.65 else
        "MODERATE" if prediction_prob >= 0.40 else
        "LOW"
    )

    # Top-3 SHAP features
    top3_idx   = np.argsort(np.abs(shap_values))[::-1][:3]
    top3_lines = "\n".join(
        f"  - {feature_names[i]}: SHAP = {shap_values[i]:+.4f}"
        for i in top3_idx
    )

    # Uncertainty CI section
    ci_section = ""
    if uncertainty_ci:
        lo   = uncertainty_ci.get("ci_lower", 0) * 100
        hi   = uncertainty_ci.get("ci_upper", 0) * 100
        conf = uncertainty_ci.get("confidence_label", "MODERATE")
        ci_section = f"\nModel confidence: {conf} (95% CI: {lo:.1f}%–{hi:.1f}%)"

    # Counterfactual section
    cf_section = ""
    if counterfactuals:
        cf_lines = ["What-if scenarios (interventions that would reduce risk):"]
        for cf in counterfactuals[:3]:
            feat  = cf.get("changed_feature", "feature")
            new_r = cf.get("cf_risk", 0) * 100
            red   = cf.get("risk_reduction", 0) * 100
            cf_lines.append(f"  - Improve {feat}: risk drops to {new_r:.1f}% (−{red:.1f}%)")
        cf_section = "\n" + "\n".join(cf_lines)

    patient_str = _format_patient(patient_data)

    return f"""You are a cardiologist AI assistant providing clinical risk assessment.

PATIENT PROFILE:
{patient_str}

PREDICTION: {prob_pct:.1f}% CVD risk — {risk_level} RISK{ci_section}

TOP RISK DRIVERS (SHAP analysis):
{top3_lines}{cf_section}

Your tasks:
Task 1 — Write a clinical explanation (3-4 sentences) covering the key risk factors and their interactions.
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
            exp_block  = after_exp.split("RECOMMENDATIONS:", 1)[0]
            after_rec  = after_exp.split("RECOMMENDATIONS:", 1)[1]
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
    patient_data     : dict,
    shap_values      : np.ndarray,
    feature_names    : list,
    prediction_prob  : float,
    counterfactuals  : list = None,
    uncertainty_ci   : dict = None,
) -> dict:
    prompt = _build_prompt(
        patient_data, shap_values, feature_names,
        prediction_prob, counterfactuals, uncertainty_ci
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
            "lower": round(float(uncertainty_ci.get("ci_lower", 0)), 4),
            "upper": round(float(uncertainty_ci.get("ci_upper", 0)), 4),
            "confidence": uncertainty_ci.get("confidence_label", "MODERATE"),
        }
    return result


def batch_explain(
    test_samples       : np.ndarray,
    feature_names      : list,
    shap_values_list   : np.ndarray,
    predictions        : np.ndarray,
    counterfactuals_list: list = None,
    uncertainty_list   : list = None,
    n                  : int = 10,
) -> list:
    results   = []
    n         = min(n, len(test_samples))
    ollama_ok = check_ollama_running()

    for i in tqdm(range(n), desc="Generating explanations"):
        patient_data  = dict(zip(feature_names, test_samples[i].tolist()))
        cf_data       = counterfactuals_list[i] if counterfactuals_list else None
        unc_data      = uncertainty_list[i]     if uncertainty_list     else None

        result = generate_clinical_explanation(
            patient_data    = patient_data,
            shap_values     = shap_values_list[i],
            feature_names   = feature_names,
            prediction_prob = float(predictions[i]),
            counterfactuals = cf_data,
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


def run_llm_explainer():
    shap_path = REPORTS_DIR / "shap_values.npz"
    if not shap_path.exists():
        raise FileNotFoundError("Run explainer.py first to generate shap_values.npz")

    data          = np.load(shap_path, allow_pickle=True)
    shap_values   = data["shap_values"]
    X_explain     = data["X_explain"]
    p_explain     = data["p_explain"]
    feature_names = data["feature_names"].tolist()

    # Load counterfactuals if available
    cf_path = REPORTS_DIR / "counterfactuals.json"
    cfs     = None
    if cf_path.exists():
        with open(cf_path) as f:
            raw_cfs = json.load(f)
        # Build per-sample lookup by patient_index
        cf_lookup = {c["patient_index"]: c["counterfactuals"] for c in raw_cfs}
        cfs = [cf_lookup.get(i, []) for i in range(len(X_explain))]

    batch_explain(
        test_samples         = X_explain,
        feature_names        = feature_names,
        shap_values_list     = shap_values,
        predictions          = p_explain,
        counterfactuals_list = cfs,
        n                    = 10,
    )


if __name__ == "__main__":
    run_llm_explainer()
