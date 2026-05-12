"""
model/predict.py
Loads trained model artifacts and serves recommendations.

Place these 3 files from Kaggle output into this folder:
  - recommendation_model.pkl
  - encoder_classes.json
  - mala_menu.csv
"""

import os, pickle
import pandas as pd

MODEL_DIR  = os.path.dirname(__file__)
MODEL_PATH = os.path.join(MODEL_DIR, "recommendation_model.pkl")
MENU_PATH  = os.path.join(MODEL_DIR, "mala_menu.csv")

# Mood → CSV column map
MOOD_COL = {
    "happy": "mood_happy", "sad": "mood_sad", "stressed": "mood_stressed",
    "tired": "mood_tired", "excited": "mood_excited", "anxious": "mood_anxious",
    "romantic": "mood_romantic", "bored": "mood_bored",
}

# Spice level groups
SPICE_GROUP = {
    "mild":   ["None", "Low", "Mild"],
    "medium": ["Medium", "Medium-High"],
    "high":   ["High", "Medium-High"],
}

# Category aliases from HTML → CSV
CAT_MAP = {
    "North Indian": "North Indian", "Indo-Chinese": "Indo-Chinese",
    "Starters & snacks": "Starters", "Starters": "Starters",
    "Desserts": "Desserts", "Beverages": "Beverages", "Breads": "Breads",
    "any": None,
}

WHY_MAP = {
    "SAD": "Slow-cooked and comforting — exactly what the heart needs right now",
    "STRESSED": "Something familiar and rich to ease the tension",
    "HAPPY": "Bold, celebratory flavour that matches your energy",
    "TIRED": "Light and nourishing — easy on the system",
    "EXCITED": "Adventurous and bold to match your electric mood",
    "ANXIOUS": "Calming and gentle flavours to bring the noise down",
    "ROMANTIC": "Elegant and indulgent — worth savouring slowly",
    "BORED": "Something snackable and exciting to shake things up",
}


def load_artifacts():
    """Load model + encoders + scaler. Call once at startup."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}\n"
            "Download recommendation_model.pkl from Kaggle and place it in model/"
        )
    with open(MODEL_PATH, "rb") as f:
        arts = pickle.load(f)
    arts["menu"] = pd.read_csv(MENU_PATH)
    return arts


def _encode(encoders, col, val):
    """Safe label encoding — unknown values fall back to first class."""
    le = encoders[col]
    if val not in le.classes_:
        val = le.classes_[0]
    return int(le.transform([val])[0])


def _build_row(mood, hunger_level, budget_tier, budget_preference,
               session_type, comfort_trigger, item, arts):
    """Build one feature-row DataFrame for a single menu item."""
    enc    = arts["encoders"]
    scaler = arts["scaler"]
    feats  = arts["features"]

    cal_norm, price_norm = scaler.transform(
        [[item["calories"], item["price_inr"]]]
    )[0]

    mood_col   = MOOD_COL.get(mood, "mood_happy")
    mood_match = int(item.get(mood_col, 0))

    row = {
        "mood_enc":               _encode(enc, "mood",              mood),
        "hunger_level_enc":       _encode(enc, "hunger_level",      hunger_level),
        "budget_tier_enc":        _encode(enc, "budget_tier",       budget_tier),
        "budget_preference_enc":  _encode(enc, "budget_preference", budget_preference),
        "session_type_enc":       _encode(enc, "session_type",      session_type),
        "comfort_trigger_enc":    _encode(enc, "comfort_trigger",   comfort_trigger),
        "item_id":                int(item["item_id"]),
        "category_enc":           _encode(enc, "category",          item["category"]),
        "meal_type_enc":          _encode(enc, "meal_type",         item["meal_type"]),
        "spice_level_enc":        _encode(enc, "spice_level",       item["spice_level"]),
        "calories_norm":          cal_norm,
        "price_norm":             price_norm,
        "mood_match":             mood_match,
    }
    return pd.DataFrame([row])[feats]


def _score_item(item, mood, hunger_level, budget_tier, budget_preference,
                session_type, comfort_trigger, arts):
    X    = _build_row(mood, hunger_level, budget_tier, budget_preference,
                      session_type, comfort_trigger, item, arts)
    prob = float(arts["model"].predict_proba(X)[0][1])
    why  = WHY_MAP.get(mood.upper(), "A great pick for your current vibe")
    return {
        "id":          int(item["item_id"]),
        "name":        item["item_name"],
        "category":    item["category"],
        "sub_category":item["sub_category"],
        "meal_type":   item["meal_type"],
        "calories":    int(item["calories"]),
        "price_inr":   int(item["price_inr"]),
        "spice_level": item["spice_level"],
        "prep_min":    int(item["prep_min"]),
        "why":         why,
        "liked_prob":  round(prob, 4),
        "match_pct":   round(prob * 100),
    }


def get_top3_recommendations(mood, hunger_level, budget_tier, budget_preference,
                              session_type, comfort_trigger,
                              category_filter, spice_filter, budget_raw,
                              hurry, party_size, artifacts):
    """
    Score all 39 Mala menu items, apply hard UI filters, return top 3.
    Falls back to unfiltered scoring if filters leave fewer than 3 items.
    """
    menu    = artifacts["menu"]
    results = []

    for _, item in menu.iterrows():
        # Hard filter 1 — category
        mapped_cat = CAT_MAP.get(category_filter)
        if mapped_cat and item["category"] != mapped_cat:
            continue

        # Hard filter 2 — spice
        if spice_filter:
            allowed = SPICE_GROUP.get(spice_filter, [])
            if item["spice_level"] not in allowed:
                continue

        # Hard filter 3 — budget ceiling
        if budget_raw and float(budget_raw) > 0:
            if item["price_inr"] > float(budget_raw):
                continue

        # Hurry filter — skip slow-prep items (prep_min > 20) if user is in a rush
        if hurry and item["prep_min"] > 20:
            continue

        results.append(_score_item(
            item, mood, hunger_level, budget_tier, budget_preference,
            session_type, comfort_trigger, artifacts
        ))

    results.sort(key=lambda x: x["liked_prob"], reverse=True)

    # Relax filters progressively if not enough results
    if len(results) < 3:
        results = _fallback(mood, hunger_level, budget_tier, budget_preference,
                            session_type, comfort_trigger, budget_raw, artifacts)

    return results[:3]


def _fallback(mood, hunger_level, budget_tier, budget_preference,
              session_type, comfort_trigger, budget_raw, artifacts):
    """No category/spice/hurry filter — only budget ceiling."""
    results = []
    for _, item in artifacts["menu"].iterrows():
        if budget_raw and float(budget_raw) > 0 and item["price_inr"] > float(budget_raw):
            continue
        results.append(_score_item(
            item, mood, hunger_level, budget_tier, budget_preference,
            session_type, comfort_trigger, artifacts
        ))
    results.sort(key=lambda x: x["liked_prob"], reverse=True)
    return results
