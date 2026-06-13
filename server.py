"""
server.py — FastAPI backend for CardioSense AI website.
Run:  python server.py   then open http://localhost:8000
"""
import sys
import json
import numpy as np
import torch
import joblib
import shap
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from feature_engineering import FEATURE_COLS
from model import CVDModel
from llm_explainer import check_ollama_running, generate_clinical_explanation, MODEL_NAME

BASE_DIR    = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "outputs" / "model_weights"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
N_FOLDS     = 5

# ── device ────────────────────────────────────────────────────────────────────
def _get_device():
    if torch.cuda.is_available():              return torch.device("cuda")
    if torch.backends.mps.is_available():      return torch.device("mps")
    return torch.device("cpu")

DEVICE = _get_device()

# ── module-level state ─────────────────────────────────────────────────────────
_models      : list = []
_base_scaler        = None
_feat_scaler        = None
_bg_data            = None
_explainer          = None
_ollama_ok   : bool = False


def _load_resources():
    global _models, _base_scaler, _feat_scaler, _bg_data, _explainer, _ollama_ok

    print(f"Device: {DEVICE}")

    # Fold models
    for fold in range(1, N_FOLDS + 1):
        wp = WEIGHTS_DIR / f"model_fold{fold}.pt"
        if wp.exists():
            m = CVDModel(num_features=len(FEATURE_COLS), dropout=0.0).to(DEVICE)
            m.load_state_dict(torch.load(wp, map_location=DEVICE))
            m.eval()
            _models.append(m)
    print(f"Loaded {len(_models)} fold model(s).")

    bs = WEIGHTS_DIR / "base_scaler.pkl"
    fs = WEIGHTS_DIR / "feat_scaler.pkl"
    if bs.exists(): _base_scaler = joblib.load(bs)
    if fs.exists(): _feat_scaler = joblib.load(fs)

    shap_path = REPORTS_DIR / "shap_values.npz"
    if shap_path.exists():
        data    = np.load(shap_path, allow_pickle=True)
        _bg_data = data["X_explain"][:200].astype(np.float32)

        @torch.no_grad()
        def _predict_fn(X):
            Xt = torch.tensor(X.astype(np.float32)).unsqueeze(1).to(DEVICE)
            return np.mean([m(Xt).cpu().numpy() for m in _models], axis=0).flatten()

        _explainer = shap.KernelExplainer(_predict_fn, _bg_data)
        print("SHAP explainer ready.")

    _ollama_ok = check_ollama_running()


# ── FastAPI lifespan ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_resources()
    yield

app = FastAPI(title="CardioSense API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "web")), name="static")


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    age        : float = 52
    ap_hi      : float = 120
    ap_lo      : float = 80
    height     : float = 165
    weight     : float = 70
    cholesterol: str   = "Normal"
    glucose    : str   = "Normal"
    gender     : str   = "Female"
    smoker     : str   = "No"
    active     : str   = "Yes"


class PredictResponse(BaseModel):
    risk_label      : str
    risk_probability: float
    risk_percent    : float
    engineered      : dict
    shap            : dict
    explanation     : str
    recommendations : list
    ollama_available: bool


# ── helpers (mirror app.py) ───────────────────────────────────────────────────
def _scale_base(age_y, height, weight, ap_hi, ap_lo):
    if _base_scaler is None:
        return (age_y-20)/80, (height-100)/120, (weight-30)/170, (ap_hi-60)/190, (ap_lo-40)/160
    row = np.array([[age_y, height, weight, ap_hi, ap_lo]])
    s   = _base_scaler.transform(row)[0]
    return tuple(s)


def _scale_new(bmi, blood_diff, map_val, age_hyp):
    if _feat_scaler is None:
        return bmi/50.0, blood_diff/100.0, map_val/150.0, age_hyp
    row = np.array([[bmi, blood_diff, map_val, age_hyp]])
    s   = _feat_scaler.transform(row)[0]
    return tuple(s)


@torch.no_grad()
def _ensemble_prob(X: np.ndarray) -> float:
    if not _models:
        return 0.5
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return float(np.mean([m(Xt).item() for m in _models]))


def _build_feature_vector(req: PredictRequest):
    chol_val = {"Normal": 1, "Above normal": 2, "Well above normal": 3}.get(req.cholesterol, 1)
    gluc_val = {"Normal": 1, "Above normal": 2, "Well above normal": 3}.get(req.glucose, 1)
    gen_val  = {"Female": 1, "Male": 2}.get(req.gender, 1)
    smk_val  = {"No": 0, "Yes": 1}.get(req.smoker, 0)
    act_val  = {"No": 0, "Yes": 1}.get(req.active, 1)

    height_m       = req.height / 100.0
    bmi_raw        = req.weight / (height_m ** 2)
    blood_diff_raw = req.ap_hi - req.ap_lo
    map_raw        = (2 * req.ap_lo + req.ap_hi) / 3.0
    hypertense     = int(req.ap_hi >= 140 or req.ap_lo >= 90)
    obese          = int(bmi_raw >= 30)
    bmi_cat        = (0 if bmi_raw < 18.5 else 1 if bmi_raw < 25 else 2 if bmi_raw < 30 else 3) / 3.0
    bp_cat_raw     = (0 if req.ap_hi < 120 else 1 if req.ap_hi < 130 else 2 if req.ap_hi < 140 else 3) / 3.0
    risk_score     = (hypertense*3 + (chol_val-1) + (gluc_val-1) + smk_val + obese + (1-act_val)) / 10.0

    age_s, h_s, w_s, ap_hi_s, ap_lo_s = _scale_base(req.age, req.height, req.weight, req.ap_hi, req.ap_lo)
    age_hyp_raw = (req.age / 80.0) * hypertense
    bmi_s, bd_s, map_s, ah_s = _scale_new(bmi_raw, blood_diff_raw, map_raw, age_hyp_raw)

    feat_dict = {
        "age_years"     : age_s,
        "gender"        : gen_val,
        "height"        : h_s,
        "weight"        : w_s,
        "ap_hi"         : ap_hi_s,
        "ap_lo"         : ap_lo_s,
        "cholesterol"   : chol_val,
        "gluc"          : gluc_val,
        "smoke"         : smk_val,
        "alco"          : 0,
        "active"        : act_val,
        "BMI"           : bmi_s,
        "blood_diff"    : bd_s,
        "obese"         : obese,
        "hypertense"    : hypertense,
        "MAP"           : map_s,
        "bp_category"   : bp_cat_raw,
        "bmi_category"  : bmi_cat,
        "age_hypertense": ah_s,
        "risk_score"    : risk_score,
    }
    X_vec = np.array([feat_dict[c] for c in FEATURE_COLS], dtype=np.float32)
    eng   = {
        "bmi"       : round(bmi_raw, 1),
        "blood_diff": int(blood_diff_raw),
        "map"       : round(map_raw, 1),
        "hypertense": bool(hypertense),
        "obese"     : bool(obese),
    }
    return X_vec, feat_dict, eng


# ── routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_index():
    return FileResponse(str(BASE_DIR / "web" / "index.html"))


@app.get("/api/health")
async def health():
    return {
        "status"       : "ok",
        "models_loaded": len(_models),
        "ollama"       : _ollama_ok,
        "device"       : str(DEVICE),
    }


@app.post("/api/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if not _models:
        raise HTTPException(503, "Model weights not loaded. Run train.py first.")

    X_vec, feat_dict, eng = _build_feature_vector(req)

    # Inference
    prob  = _ensemble_prob(X_vec)
    label = "HIGH RISK" if prob >= 0.65 else "MODERATE RISK" if prob >= 0.40 else "LOW RISK"

    # SHAP
    shap_labels, shap_values_out = [], []
    if _explainer is not None:
        try:
            sv   = _explainer.shap_values(X_vec.reshape(1, -1), nsamples=50, silent=True)
            sv   = np.array(sv).flatten()
            top  = np.argsort(np.abs(sv))[::-1][:12]
            shap_labels      = [FEATURE_COLS[i] for i in top]
            shap_values_out  = [round(float(sv[i]), 5) for i in top]
        except Exception as e:
            print(f"SHAP error: {e}")

    # LLM
    explanation, recommendations = "", []
    if _ollama_ok:
        sv_arr = np.zeros(len(FEATURE_COLS))
        if shap_values_out:
            for lbl, val in zip(shap_labels, shap_values_out):
                idx = FEATURE_COLS.index(lbl)
                sv_arr[idx] = val
        res            = generate_clinical_explanation(feat_dict, sv_arr, FEATURE_COLS, prob)
        explanation    = res.get("explanation", "")
        recommendations = res.get("recommendations", [])
    else:
        explanation = f"Start Ollama to enable AI explanations: ollama serve && ollama pull {MODEL_NAME}"

    return PredictResponse(
        risk_label       = label,
        risk_probability = round(prob, 4),
        risk_percent     = round(prob * 100, 1),
        engineered       = eng,
        shap             = {"labels": shap_labels, "values": shap_values_out},
        explanation      = explanation,
        recommendations  = recommendations,
        ollama_available = _ollama_ok,
    )


if __name__ == "__main__":
    import uvicorn
    print("\n  ➜  CardioSense AI → http://localhost:8080\n")
    uvicorn.run("server:app", host="127.0.0.1", port=8080, reload=False)
