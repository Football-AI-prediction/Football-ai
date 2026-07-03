"""
predict.py
Bruk de trente modellene til å predikere en konkret kommende kamp.

Kjør:
  python3 predict.py "Arsenal" "Chelsea"
  python3 predict.py "Brazil" "Argentina" --competition "VM (FIFA World Cup)" --neutral

Skriptet bygger opp Elo-ratings og form-historikk fra ALL tilgjengelig
historikk (på tvers av alle ligaer og VM), og predikerer så den oppgitte
kampen i konteksten av den angitte konkurransen.
"""

import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from scipy.stats import poisson
from collections import defaultdict

from features import load_raw_data, EloTracker, COMPETITIONS, odds_to_market_probs
from train import COMPETITION_COLS

BASE_DIR = Path(__file__).parent


def build_current_state(data: pd.DataFrame):
    """Kjører gjennom all historikk og returnerer lagenes NÅVÆRENDE tilstand
    (Elo, form, hjemme/borte-snitt, hviledager, sesongpoeng), klar til å brukes
    for å predikere neste kamp."""
    elo = EloTracker()
    last_matches = defaultdict(list)
    home_matches = defaultdict(list)
    away_matches = defaultdict(list)
    shots_history = defaultdict(list)
    last_match_date = {}
    h2h = defaultdict(list)
    season_points = defaultdict(float)
    season_played = defaultdict(float)

    latest_season_per_comp = {}

    for _, row in data.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        fthg, ftag, ftr = row["FTHG"], row["FTAG"], row["FTR"]
        date = row["Date"]
        competition = row["competition"]
        neutral = bool(row.get("neutral_venue", False))

        home_pts = 3 if ftr == "H" else (1 if ftr == "D" else 0)
        away_pts = 3 if ftr == "A" else (1 if ftr == "D" else 0)

        last_matches[home].append({"points": home_pts, "gf": fthg, "ga": ftag})
        last_matches[away].append({"points": away_pts, "gf": ftag, "ga": fthg})
        home_matches[home].append({"gf": fthg, "ga": ftag})
        away_matches[away].append({"gf": ftag, "ga": fthg})
        last_match_date[home] = date
        last_match_date[away] = date

        hs, aws = row.get("HS"), row.get("AS")
        hst, ast = row.get("HST"), row.get("AST")
        hc, ac = row.get("HC"), row.get("AC")
        if pd.notna(hs) and pd.notna(aws):
            shots_history[home].append({
                "shots_for": hs, "shots_against": aws,
                "shots_target_for": hst, "shots_target_against": ast,
                "corners_for": hc, "corners_against": ac,
            })
            shots_history[away].append({
                "shots_for": aws, "shots_against": hs,
                "shots_target_for": ast, "shots_target_against": hst,
                "corners_for": ac, "corners_against": hc,
            })

        winner = home if ftr == "H" else (away if ftr == "A" else "D")
        h2h_key = tuple(sorted([home, away]))
        h2h[h2h_key].append({"winner": winner})

        latest_season_per_comp[competition] = row["season"]

        elo.update(home, away, fthg, ftag, neutral=neutral)

    # Bygg sesongpoeng for HVER konkurranses siste sesong separat
    for comp, latest_season in latest_season_per_comp.items():
        subset = data[(data["competition"] == comp) & (data["season"] == latest_season)]
        for _, row in subset.iterrows():
            home, away = row["HomeTeam"], row["AwayTeam"]
            ftr = row["FTR"]
            home_pts = 3 if ftr == "H" else (1 if ftr == "D" else 0)
            away_pts = 3 if ftr == "A" else (1 if ftr == "D" else 0)
            season_points[(comp, home)] = season_points.get((comp, home), 0) + home_pts
            season_points[(comp, away)] = season_points.get((comp, away), 0) + away_pts
            season_played[(comp, home)] = season_played.get((comp, home), 0) + 1
            season_played[(comp, away)] = season_played.get((comp, away), 0) + 1

    return {
        "elo": elo, "last_matches": last_matches,
        "home_matches": home_matches, "away_matches": away_matches,
        "shots_history": shots_history,
        "last_match_date": last_match_date, "h2h": h2h,
        "season_points": season_points, "season_played": season_played,
        "latest_date": data["Date"].max(),
    }


def build_fixture_features(state, home, away, competition, neutral, feature_cols, match_date=None,
                            odds_home=None, odds_draw=None, odds_away=None):
    if match_date is None:
        match_date = state["latest_date"] + pd.Timedelta(days=7)

    elo_home, elo_away = state["elo"].get_pre_match_ratings(home, away)

    def form_stats(hist, n=5):
        recent = hist[-n:]
        if not recent:
            return 0.0, 0.0, 0.0
        return (np.mean([m["points"] for m in recent]),
                np.mean([m["gf"] for m in recent]),
                np.mean([m["ga"] for m in recent]))

    home_form_pts, home_form_gf, home_form_ga = form_stats(state["last_matches"][home])
    away_form_pts, away_form_gf, away_form_ga = form_stats(state["last_matches"][away])

    def venue_stats(hist):
        if not hist:
            return 0.0, 0.0
        return np.mean([m["gf"] for m in hist]), np.mean([m["ga"] for m in hist])

    if neutral:
        home_venue_gf, home_venue_ga = venue_stats(state["last_matches"][home])
        away_venue_gf, away_venue_ga = venue_stats(state["last_matches"][away])
    else:
        home_venue_gf, home_venue_ga = venue_stats(state["home_matches"][home])
        away_venue_gf, away_venue_ga = venue_stats(state["away_matches"][away])

    def shots_stats(hist, n=5):
        recent = hist[-n:]
        if not recent:
            return (np.nan,) * 6
        return (
            np.mean([m["shots_for"] for m in recent]),
            np.mean([m["shots_against"] for m in recent]),
            np.mean([m["shots_target_for"] for m in recent]),
            np.mean([m["shots_target_against"] for m in recent]),
            np.mean([m["corners_for"] for m in recent]),
            np.mean([m["corners_against"] for m in recent]),
        )

    (home_shots_for, home_shots_against, home_shots_target_for,
     home_shots_target_against, home_corners_for, home_corners_against) = shots_stats(state["shots_history"][home])
    (away_shots_for, away_shots_against, away_shots_target_for,
     away_shots_target_against, away_corners_for, away_corners_against) = shots_stats(state["shots_history"][away])
    has_shot_data = int(not np.isnan(home_shots_for) and not np.isnan(away_shots_for))

    # --- Markedsodds (kun hvis brukeren faktisk har oppgitt ekte odds for
    # en reell, kommende kamp - ellers er dette ukjent for en hypotetisk kamp) ---
    if odds_home and odds_draw and odds_away:
        market_prob_home, market_prob_draw, market_prob_away = odds_to_market_probs(
            odds_home, odds_draw, odds_away
        )
        has_odds_data = 1
    else:
        market_prob_home = market_prob_draw = market_prob_away = np.nan
        has_odds_data = 0

    h2h_key = tuple(sorted([home, away]))
    h2h_recent = state["h2h"][h2h_key][-5:]
    if h2h_recent:
        home_h2h_winrate = np.mean([
            1.0 if m["winner"] == home else (0.5 if m["winner"] == "D" else 0.0)
            for m in h2h_recent
        ])
    else:
        home_h2h_winrate = 0.5

    home_rest = (match_date - state["last_match_date"][home]).days if home in state["last_match_date"] else 7
    away_rest = (match_date - state["last_match_date"][away]).days if away in state["last_match_date"] else 7

    h_played = state["season_played"].get((competition, home), 0)
    a_played = state["season_played"].get((competition, away), 0)
    home_ppg = state["season_points"].get((competition, home), 0) / h_played if h_played > 0 else 1.0
    away_ppg = state["season_points"].get((competition, away), 0) / a_played if a_played > 0 else 1.0

    row = {
        "elo_home": elo_home, "elo_away": elo_away, "elo_diff": elo_home - elo_away,
        "home_form_pts": home_form_pts, "away_form_pts": away_form_pts,
        "home_form_gf": home_form_gf, "home_form_ga": home_form_ga,
        "away_form_gf": away_form_gf, "away_form_ga": away_form_ga,
        "home_venue_gf": home_venue_gf, "home_venue_ga": home_venue_ga,
        "away_venue_gf": away_venue_gf, "away_venue_ga": away_venue_ga,
        "home_h2h_winrate": home_h2h_winrate,
        "home_rest_days": min(home_rest, 30), "away_rest_days": min(away_rest, 30),
        "home_ppg_season": home_ppg, "away_ppg_season": away_ppg,
        "neutral_venue": int(neutral),
        "home_shots_for": home_shots_for, "home_shots_against": home_shots_against,
        "away_shots_for": away_shots_for, "away_shots_against": away_shots_against,
        "home_shots_target_for": home_shots_target_for, "home_shots_target_against": home_shots_target_against,
        "away_shots_target_for": away_shots_target_for, "away_shots_target_against": away_shots_target_against,
        "home_corners_for": home_corners_for, "home_corners_against": home_corners_against,
        "away_corners_for": away_corners_for, "away_corners_against": away_corners_against,
        "has_shot_data": has_shot_data,
        "market_prob_home": market_prob_home, "market_prob_draw": market_prob_draw,
        "market_prob_away": market_prob_away, "has_odds_data": has_odds_data,
    }
    for c in COMPETITIONS:
        row[f"comp_{c}"] = 1 if c == competition else 0

    return pd.DataFrame([row])[feature_cols]


def predict_match(home_team, away_team, competition="Premier League", neutral=False, max_goals=6,
                   odds_home=None, odds_draw=None, odds_away=None):
    bundle = joblib.load(BASE_DIR / "model.joblib")
    outcome_model = bundle["outcome_model"]
    home_goal_model = bundle["home_goal_model"]
    away_goal_model = bundle["away_goal_model"]
    scaler = bundle["scaler"]
    imputer = bundle["imputer"]
    feature_cols = bundle["feature_cols"]

    if competition not in COMPETITIONS:
        raise ValueError(f"Ukjent konkurranse '{competition}'. Gyldige valg: {COMPETITIONS}")

    raw = load_raw_data()
    teams = set(raw["HomeTeam"]) | set(raw["AwayTeam"])
    for t in (home_team, away_team):
        if t not in teams:
            close = [x for x in teams if t.lower() in x.lower() or x.lower() in t.lower()]
            raise ValueError(f"Fant ikke laget '{t}' i datasettet. Mente du: {close[:5]}?")

    state = build_current_state(raw)
    X = build_fixture_features(state, home_team, away_team, competition, neutral, feature_cols,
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
        "p_home_win": p_home, "p_draw": p_draw, "p_away_win": p_away,
        "expected_home_goals": lam_home, "expected_away_goals": lam_away,
        "top_scores": [(score, round(p * 100, 1)) for score, p in top_scores],
        "elo_home": state["elo"].ratings[home_team],
        "elo_away": state["elo"].ratings[away_team],
        "used_real_odds": bool(odds_home and odds_draw and odds_away),
    }


def print_prediction(result):
    print(f"\n{result['home_team']} vs {result['away_team']}  [{result['competition']}]")
    print(f"Elo: {result['elo_home']:.0f}  vs  {result['elo_away']:.0f}")
    if result.get("used_real_odds"):
        print("(Bruker ekte bookmaker-odds oppgitt av deg)")
    print("-" * 45)
    print(f"Hjemmeseier: {result['p_home_win']*100:5.1f}%")
    print(f"Uavgjort:    {result['p_draw']*100:5.1f}%")
    print(f"Borteseier:  {result['p_away_win']*100:5.1f}%")
    print("-" * 45)
    print(f"Forventet resultat: {result['expected_home_goals']:.2f} - {result['expected_away_goals']:.2f}")
    print("\nMest sannsynlige eksakte resultater:")
    for (h, a), pct in result["top_scores"]:
        print(f"  {h}-{a}: {pct}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predikér en fotballkamp")
    parser.add_argument("home_team")
    parser.add_argument("away_team")
    parser.add_argument("--competition", default="Premier League",
                         help=f"En av: {COMPETITIONS}")
    parser.add_argument("--neutral", action="store_true",
                         help="Bruk hvis kampen spilles på nøytral bane (typisk VM)")
    parser.add_argument("--odds-home", type=float, default=None,
                         help="Ekte bookmaker-odds på hjemmeseier (valgfritt, f.eks. 2.10)")
    parser.add_argument("--odds-draw", type=float, default=None,
                         help="Ekte bookmaker-odds på uavgjort (valgfritt)")
    parser.add_argument("--odds-away", type=float, default=None,
                         help="Ekte bookmaker-odds på borteseier (valgfritt)")
    args = parser.parse_args()

    res = predict_match(args.home_team, args.away_team,
                         competition=args.competition, neutral=args.neutral,
                         odds_home=args.odds_home, odds_draw=args.odds_draw, odds_away=args.odds_away)
    print_prediction(res)
