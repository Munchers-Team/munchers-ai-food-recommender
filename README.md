# Munchers — Mala Akbari AI Food Recommendation System

## Project Structure

```
munchers/
├── app.py                         ← Flask backend (run this)
├── requirements.txt               ← Python dependencies
├── README.md                      ← This file
│
├── templates/
│   └── Munchers.html              ← Frontend (patched to call /recommend)
│
├── model/
│   ├── predict.py                 ← Model loading + inference logic
│   ├── __init__.py
│   ├── README_model_files.txt     ← Instructions for Kaggle files
│   │
│   ├── recommendation_model.pkl   ← [FROM KAGGLE] trained model
│   ├── encoder_classes.json       ← [FROM KAGGLE] encoder mappings
│   └── mala_menu.csv              ← [FROM KAGGLE] 39-item menu
│
└── static/                        ← CSS/JS assets (if any future additions)
```

## Setup (Step-by-Step)

### 1. Download Kaggle Output Files
After running the Kaggle notebook, download from the **Output** panel:
- `recommendation_model.pkl`
- `encoder_classes.json`

Also download `mala_menu.csv` from your Kaggle dataset.

Place all 3 files inside the `model/` folder.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
python app.py
```
Open browser at: **http://localhost:5000**

---

## How It Works

```
User fills mood wheel + 4 quiz questions
        ↓
HTML sends POST /recommend with:
  { mood, hunger_level, budget, category, spice, hurry, partySize }
        ↓
Flask app.py maps HTML values → model input format
        ↓
model/predict.py applies hard filters (category, spice, budget, hurry)
then scores all remaining items with the trained ML model
        ↓
Top 3 items returned as JSON
        ↓
HTML renders recommendation cards with real AI match % scores
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the Munchers frontend |
| `/recommend` | POST | Returns AI-powered top 3 recommendations |
| `/menu` | GET | Returns full 39-item menu as JSON |
| `/health` | GET | Health check |

## Fallback Behaviour
If the Flask server is unreachable (e.g. network error), the frontend
automatically falls back to the built-in 12-factor local scoring engine.
The user sees recommendations either way — they just won't know the difference.
