# personality_api.py
import os, math, json
import numpy as np
import joblib
from flask import Blueprint, render_template, request, jsonify, current_app

bp_personality = Blueprint("personality", __name__)

# ---- CONFIG ----
MODEL_PATH = os.getenv("BIGFIVE_MODEL_PATH", "xgb_bigfive.pkl")  # put file here or set env
REVERSE = set([
    # Extraversion
    "EXT2","EXT4","EXT6","EXT8","EXT10",
    # Neuroticism (EST) example reversals you used
    "EST2","EST4","EST8","EST10",
    # Agreeableness reversals you used
    "AGR1","AGR3","AGR5","AGR7","AGR9",
    # (If you reversed more items during training, add them here)
])
ITEMS = (
    [f"EXT{i}" for i in range(1,11)] +
    [f"EST{i}" for i in range(1,11)] +
    [f"AGR{i}" for i in range(1,11)] +
    [f"CSN{i}" for i in range(1,11)] +
    [f"OPN{i}" for i in range(1,11)]
)

# lazy singletons
_model = None
def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)  # MultiOutputRegressor(XGBRegressor)
    return _model

def reverse_code(name: str, val: float) -> float:
    # Likert 1..5  → reversed = 6 - x
    return 6 - val if name in REVERSE else val

def to_percentile(z: float) -> float:
    # standard normal CDF → percentile (0..100)
    # Φ(z) ≈ 0.5 * [1 + erf(z/√2)] ; use math.erf
    return round(100.0 * 0.5 * (1.0 + math.erf(z / math.sqrt(2))), 1)

def label_from_percentile(p: float) -> str:
    if p >= 84: return "Very High"
    if p >= 69: return "High"
    if p >= 31: return "Average"
    if p >= 16: return "Low"
    return "Very Low"

def mbti_from_bigfive(z_ext, z_opn, z_agr, z_csn):
    # Transparent heuristic mapping
    # E/I: Extraversion
    letter_ei = "E" if z_ext >= 0 else "I"
    # N/S: Openness
    letter_ns = "N" if z_opn >= 0 else "S"
    # T/F: Agreeableness proxy (lower A ~ T, higher A ~ F) — heuristic
    letter_tf = "F" if z_agr >= 0 else "T"
    # J/P: Conscientiousness
    letter_jp = "J" if z_csn >= 0 else "P"

    # crude confidence from |z|
    conf = {
        "E/I": round(min(abs(z_ext)/2.0, 1.0)*100),
        "N/S": round(min(abs(z_opn)/2.0, 1.0)*100),
        "T/F": round(min(abs(z_agr)/2.0, 1.0)*100),
        "J/P": round(min(abs(z_csn)/2.0, 1.0)*100),
    }
    return f"{letter_ei}{letter_ns}{letter_tf}{letter_jp}", conf

# ---------- ROUTES ----------
@bp_personality.route("/personality-test")
def personality_test():
    return render_template("personality_test.html")  # (see file below)

@bp_personality.route("/api/predict_bigfive", methods=["POST"])
def predict_bigfive():
    """
    Expects JSON: { "responses": { "EXT1":1..5, ..., "OPN10":1..5 } }
    Returns: z-scores, percentiles, MBTI heuristic
    """
    try:
        payload = request.get_json(force=True)
        resp = payload.get("responses", {})
        # validate 50 items
        missing = [k for k in ITEMS if k not in resp]
        if missing:
            return jsonify({"error": f"Missing items: {missing[:5]}{' ...' if len(missing)>5 else ''}"}), 400

        # build feature vector in exact training order with reverse-coding
        feats = []
        for name in ITEMS:
            v = float(resp[name])
            if not (1.0 <= v <= 5.0):
                return jsonify({"error": f"Invalid value for {name}: {v}"}), 400
            feats.append(reverse_code(name, v))
        X = np.array(feats, dtype=float).reshape(1, -1)

        # predict with pretrained model → z-scores for [EXT, EST, AGR, CSN, OPN]
        model = get_model()
        z = model.predict(X)[0]  # shape (5,)
        z_ext, z_est, z_agr, z_csn, z_opn = [float(x) for x in z]

        # convert to percentiles + labels
        traits_order = ["Extraversion", "Neuroticism", "Agreeableness", "Conscientiousness", "Openness"]
        z_map = dict(zip(traits_order, [z_ext, z_est, z_agr, z_csn, z_opn]))
        traits = {}
        for name, zval in z_map.items():
            p = to_percentile(zval)
            traits[name] = {
                "z": round(zval, 3),
                "percentile": p,
                "label": label_from_percentile(p)
            }

        mbti, conf = mbti_from_bigfive(z_ext, z_opn, z_agr, z_csn)

        return jsonify({
            "ok": True,
            "traits": traits,
            "mbti": mbti,
            "confidence": conf,
            "model_version": os.path.basename(MODEL_PATH),
        })
    except Exception as e:
        current_app.logger.exception("predict_bigfive failed")
        return jsonify({"error": str(e)}), 500
