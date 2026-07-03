"""
app.py
Enkel web-app for fotball-prediksjons-AI-en.

Kjør:
  python3 app.py

Åpne deretter http://127.0.0.1:5000 i nettleseren.

Modellen og all kamphistorikk lastes inn ÉN gang ved oppstart (tar ca 10
sekunder), og holdes i minnet slik at hver prediksjon i nettleseren skjer
nesten øyeblikkelig.
"""

from flask import Flask, render_template, request, jsonify

from features import load_raw_data, COMPETITIONS
from predict import build_current_state, build_fixture_features
import joblib
import numpy as np
from pathlib import Path
from scipy.stats import poisson

BASE_DIR = Path(__file__).parent

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

print("Laster modell og bygger lagstatistikk (tar ca 10 sekunder)...")
_bundle = joblib.load(BASE_DIR / "model.joblib")
_raw = load_raw_data()
_state = build_current_state(_raw)
_teams = sorted(set(_raw["HomeTeam"]) | set(_raw["AwayTeam"]))
print(f"Klar! {len(_teams)} lag/landslag lastet inn.")


def run_prediction(home_team, away_team, competition, neutral, odds_home=None, odds_draw=None, odds_away=None, max_goals=6):
    outcome_model = _bundle["outcome_model"]
    home_goal_model = _bundle["home_goal_model"]
    away_goal_model = _bundle["away_goal_model"]
    scaler = _bundle["scaler"]
    imputer = _bundle["imputer"]
    feature_cols = _bundle["feature_cols"]

    X = build_fixture_features(_state, home_team, away_team, competition, neutral, feature_cols,
                                odds_home=odds_home, odds_draw=odds_draw, odds_away=odds_away)

    probs = outcome_model.predict_proba(X)[0]
    p_home, p_draw, p_away = probs[0], probs[1], probs[2]

    X_scaled = scaler.transform(imputer.transform(X))
    lam_home = home_goal_model.predict(X_scaled)[0]
    lam_away = away_goal_model.predict(X_scaled)[0]

    score_probs = {}
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            score_probs[(i, j)] = poisson.pmf(i, lam_home) * poisson.pmf(j, lam_away)
    top_scores = sorted(score_probs.items(), key=lambda x: -x[1])[:5]

    return {
        "home_team": home_team, "away_team": away_team, "competition": competition,
        "p_home_win": round(float(p_home) * 100, 1),
        "p_draw": round(float(p_draw) * 100, 1),
        "p_away_win": round(float(p_away) * 100, 1),
        "expected_home_goals": round(float(lam_home), 2),
        "expected_away_goals": round(float(lam_away), 2),
        "top_scores": [{"score": f"{h}-{a}", "pct": round(float(pct) * 100, 1)} for (h, a), pct in top_scores],
        "elo_home": round(float(_state["elo"].ratings[home_team])),
        "elo_away": round(float(_state["elo"].ratings[away_team])),
        "used_real_odds": bool(odds_home and odds_draw and odds_away),
    }


@app.route("/")
def index():
    return render_template("index.html", teams=_teams, competitions=COMPETITIONS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    home_team = data.get("home_team", "").strip()
    away_team = data.get("away_team", "").strip()
    competition = data.get("competition", "Premier League")
    neutral = bool(data.get("neutral", False))

    def parse_odds(key):
        val = data.get(key)
        try:
            return float(val) if val not in (None, "") else None
        except (TypeError, ValueError):
            return None

    odds_home = parse_odds("odds_home")
    odds_draw = parse_odds("odds_draw")
    odds_away = parse_odds("odds_away")

    if not home_team or not away_team:
        return jsonify({"error": "Velg både hjemmelag og bortelag."}), 400
    if home_team not in _teams:
        return jsonify({"error": f"Fant ikke laget '{home_team}' i datasettet."}), 400
    if away_team not in _teams:
        return jsonify({"error": f"Fant ikke laget '{away_team}' i datasettet."}), 400
    if home_team == away_team:
        return jsonify({"error": "Hjemmelag og bortelag må være forskjellige."}), 400

    try:
        result = run_prediction(home_team, away_team, competition, neutral,
                                 odds_home=odds_home, odds_draw=odds_draw, odds_away=odds_away)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, port=port, host="0.0.0.0")
