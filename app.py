"""
Munchers — Mala Akbari AI Food Recommendation Backend
Run:  python app.py
Then open:  http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd, os

from model.predict import get_top3_recommendations, load_artifacts

app = Flask(__name__)
CORS(app)

print("Loading model...")
artifacts = load_artifacts()
print("Model ready")


@app.route("/")
def index():
    return render_template("Munchers.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json(force=True)

    mood = (data.get("mood") or "HAPPY").lower()

    hunger_map = {"Snack": "snack", "Light Meal": "light", "Full Meal": "full_meal"}
    hunger_level = hunger_map.get(data.get("hunger_level"), "snack")

    budget_raw = data.get("budget")
    if budget_raw and float(budget_raw) > 0:
        b = float(budget_raw)
        budget_tier       = "budget"   if b <= 120 else ("moderate" if b <= 180 else "premium")
        budget_preference = "very_low" if b <= 80  else ("low" if b <= 130 else ("medium" if b <= 180 else "high"))
    else:
        budget_tier, budget_preference = "moderate", "medium"

    category   = data.get("category") or "any"
    spice      = (data.get("spice") or "medium").lower()
    hurry      = bool(data.get("hurry", False))
    party_size = int(data.get("partySize", 1))

    comfort_map = {
        "sad": "sadness", "stressed": "stress", "bored": "boredom",
        "anxious": "anxiety", "tired": "boredom", "happy": "celebration",
        "excited": "celebration", "romantic": "occasion",
    }

    try:
        recs = get_top3_recommendations(
            mood=mood, hunger_level=hunger_level,
            budget_tier=budget_tier, budget_preference=budget_preference,
            session_type="occasional",
            comfort_trigger=comfort_map.get(mood, "boredom"),
            category_filter=category, spice_filter=spice,
            budget_raw=float(budget_raw) if budget_raw else None,
            hurry=hurry, party_size=party_size, artifacts=artifacts,
        )
        return jsonify({"recommendations": recs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/menu")
def full_menu():
    path = os.path.join(os.path.dirname(__file__), "model", "mala_menu.csv")
    return jsonify(pd.read_csv(path).to_dict(orient="records"))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": artifacts is not None})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
