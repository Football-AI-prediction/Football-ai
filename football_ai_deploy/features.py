"""
features.py
Bygger prediktive faktorer (features) for fotballkamper fra rå kampdata.
Dekker Premier League, La Liga, Serie A, Bundesliga, Ligue 1 og VM.

Faktorene som beregnes per kamp (kun basert på informasjon tilgjengelig FØR kampen,
for å unngå data leakage):

  1. Elo-rating for hjemme- og bortelag (styrkeforhold), justert for nøytral bane
  2. Form siste 5 kamper (poeng, mål for/mot) - separat for hjemme/borte
  3. Hjemme- vs bortestatistikk (snitt mål scoret/sluppet inn hjemme vs borte over sesongen)
  4. Head-to-head historikk (siste 5 innbyrdes oppgjør)
  5. Hviledager siden forrige kamp
  6. Sesongens løpende poengsnitt/tabellplassering-proxy
  7. Hvilken konkurranse kampen tilhører (liga/VM har ulik målscoring og hjemmefordel)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path(__file__).parent / "data"

COMPETITIONS = [
    "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1",
    "Landskamp - VM sluttspill", "Landskamp - kontinentalmesterskap",
    "Landskamp - kvalifisering", "Landskamp - vennskapskamp", "Landskamp - annet",
]

# ---------------------------------------------------------------------------
# 1. Last inn og rens rådata (bygget av build_dataset.py)
# ---------------------------------------------------------------------------

def load_raw_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / "all_matches.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} finnes ikke. Kjør 'python3 build_dataset.py' først."
        )
    data = pd.read_csv(path, parse_dates=["date"])
    data = data.dropna(subset=["home_goals", "away_goals", "result"]).reset_index(drop=True)
    data = data.sort_values("date").reset_index(drop=True)
    data = data.rename(columns={
        "home_team": "HomeTeam", "away_team": "AwayTeam",
        "home_goals": "FTHG", "away_goals": "FTAG", "result": "FTR",
        "date": "Date",
        "home_shots": "HS", "away_shots": "AS",
        "home_shots_target": "HST", "away_shots_target": "AST",
        "home_corners": "HC", "away_corners": "AC",
    })
    return data


def odds_to_market_probs(odd_home, odd_draw, odd_away):
    """Konverterer bookmaker-odds (desimalodds) til normaliserte, implisitte
    sannsynligheter - dvs. fjerner bookmakerens margin ('overround'), slik at
    de tre sannsynlighetene faktisk summerer til 1.0."""
    if pd.isna(odd_home) or pd.isna(odd_draw) or pd.isna(odd_away):
        return np.nan, np.nan, np.nan
    raw_home, raw_draw, raw_away = 1 / odd_home, 1 / odd_draw, 1 / odd_away
    overround = raw_home + raw_draw + raw_away
    return raw_home / overround, raw_draw / overround, raw_away / overround


# ---------------------------------------------------------------------------
# 2. Elo-rating system
# ---------------------------------------------------------------------------

class EloTracker:
    """Enkel Elo-implementasjon tilpasset fotball (med hjemmebanefordel og
    justering for målforskjell)."""

    def __init__(self, k=20, home_advantage=60, start_rating=1500):
        self.k = k
        self.home_advantage = home_advantage
        self.ratings = defaultdict(lambda: start_rating)

    def expected_score(self, rating_a, rating_b):
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def get_pre_match_ratings(self, home, away):
        return self.ratings[home], self.ratings[away]

    def update(self, home, away, home_goals, away_goals, neutral=False):
        r_home, r_away = self.ratings[home], self.ratings[away]
        adv = 0 if neutral else self.home_advantage
        exp_home = self.expected_score(r_home + adv, r_away)

        if home_goals > away_goals:
            score_home = 1.0
        elif home_goals == away_goals:
            score_home = 0.5
        else:
            score_home = 0.0

        # Vekt K etter målforskjell (større seier -> større rating-endring)
        goal_diff = abs(home_goals - away_goals)
        mult = np.log(goal_diff + 1) + 1

        delta = self.k * mult * (score_home - exp_home)
        self.ratings[home] = r_home + delta
        self.ratings[away] = r_away - delta


# ---------------------------------------------------------------------------
# 3. Hovedfunksjon: bygg feature-tabell
# ---------------------------------------------------------------------------

def build_features(data: pd.DataFrame) -> pd.DataFrame:
    elo = EloTracker()

    # Rullerende historikk per lag
    last_matches = defaultdict(list)       # generell form (siste N kamper, uansett hjemme/borte)
    home_matches = defaultdict(list)       # kun hjemmekamper
    away_matches = defaultdict(list)       # kun bortekamper
    shots_history = defaultdict(list)      # skudd/skudd på mål/hjørner - kun der data finnes (klubblag)
    last_match_date = {}
    h2h = defaultdict(list)                # head-to-head historikk (home, away) -> liste av resultater
    season_points = defaultdict(lambda: defaultdict(float))   # season -> team -> poeng
    season_gf = defaultdict(lambda: defaultdict(int))
    season_ga = defaultdict(lambda: defaultdict(int))
    season_played = defaultdict(lambda: defaultdict(int))

    rows = []

    for _, row in data.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        competition = row["competition"]
        # Sesong-nøkkel må inkludere konkurransen, ellers kolliderer f.eks.
        # Premier League-sesongen "1011" med La Liga-sesongen "1011"
        season = f"{competition}_{row['season']}"
        neutral = bool(row.get("neutral_venue", False))
        date = row["Date"]
        fthg, ftag = row["FTHG"], row["FTAG"]
        ftr = row["FTR"]

        # --- Elo før kampen ---
        elo_home, elo_away = elo.get_pre_match_ratings(home, away)

        # --- Form siste 5 kamper (poeng, mål for/mot), uavhengig av hjemme/borte ---
        def form_stats(team_history, n=5):
            recent = team_history[-n:]
            if not recent:
                return 0.0, 0.0, 0.0, 0
            pts = np.mean([m["points"] for m in recent])
            gf = np.mean([m["gf"] for m in recent])
            ga = np.mean([m["ga"] for m in recent])
            return pts, gf, ga, len(recent)

        home_form_pts, home_form_gf, home_form_ga, home_n = form_stats(last_matches[home])
        away_form_pts, away_form_gf, away_form_ga, away_n = form_stats(last_matches[away])

        # --- Hjemme/borte-spesifikk snittscoring ---
        # Ved nøytral bane (typisk VM) gir det ikke mening å bruke lagets
        # hjemme- vs borte-spesifikke snitt, siden ingen av lagene faktisk
        # spiller på "sin" bane. Da faller vi tilbake på lagets generelle
        # scoringssnitt (all historikk, uansett hjemme/borte) for begge lag.
        def venue_stats(venue_history):
            if not venue_history:
                return 0.0, 0.0
            gf = np.mean([m["gf"] for m in venue_history])
            ga = np.mean([m["ga"] for m in venue_history])
            return gf, ga

        if neutral:
            home_venue_gf, home_venue_ga = venue_stats(last_matches[home])
            away_venue_gf, away_venue_ga = venue_stats(last_matches[away])
        else:
            home_venue_gf, home_venue_ga = venue_stats(home_matches[home])
            away_venue_gf, away_venue_ga = venue_stats(away_matches[away])

        # --- Head-to-head (siste 5 møter, uansett hvem som var hjemme) ---
        h2h_key = tuple(sorted([home, away]))
        h2h_recent = h2h[h2h_key][-5:]
        if h2h_recent:
            home_h2h_winrate = np.mean([
                1.0 if (m["winner"] == home) else (0.5 if m["winner"] == "D" else 0.0)
                for m in h2h_recent
            ])
        else:
            home_h2h_winrate = 0.5  # nøytral prior uten historikk

        # --- Hviledager ---
        home_rest = (date - last_match_date[home]).days if home in last_match_date else 14
        away_rest = (date - last_match_date[away]).days if away in last_match_date else 14

        # --- Sesongens løpende poengsnitt (proxy for tabellplassering) ---
        h_played = season_played[season][home]
        a_played = season_played[season][away]
        home_ppg = season_points[season][home] / h_played if h_played > 0 else 1.0
        away_ppg = season_points[season][away] / a_played if a_played > 0 else 1.0

        # --- Skudd-form siste 5 kamper (kun der skuddstatistikk finnes - hovedsakelig klubblag) ---
        def shots_stats(team_history, n=5):
            recent = team_history[-n:]
            if not recent:
                return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
            return (
                np.mean([m["shots_for"] for m in recent]),
                np.mean([m["shots_against"] for m in recent]),
                np.mean([m["shots_target_for"] for m in recent]),
                np.mean([m["shots_target_against"] for m in recent]),
                np.mean([m["corners_for"] for m in recent]),
                np.mean([m["corners_against"] for m in recent]),
            )

        (home_shots_for, home_shots_against, home_shots_target_for,
         home_shots_target_against, home_corners_for, home_corners_against) = shots_stats(shots_history[home])
        (away_shots_for, away_shots_against, away_shots_target_for,
         away_shots_target_against, away_corners_for, away_corners_against) = shots_stats(shots_history[away])
        has_shot_data = int(not np.isnan(home_shots_for) and not np.isnan(away_shots_for))

        # --- Markedsodds (kun for historiske klubbkamper der odds finnes) ---
        market_prob_home, market_prob_draw, market_prob_away = odds_to_market_probs(
            row.get("OddHome"), row.get("OddDraw"), row.get("OddAway")
        )
        has_odds_data = int(not pd.isna(market_prob_home))

        rows.append({
            "date": date, "season": season, "home_team": home, "away_team": away,
            "competition": competition, "neutral_venue": neutral,
            "elo_home": elo_home, "elo_away": elo_away, "elo_diff": elo_home - elo_away,
            "home_form_pts": home_form_pts, "away_form_pts": away_form_pts,
            "home_form_gf": home_form_gf, "home_form_ga": home_form_ga,
            "away_form_gf": away_form_gf, "away_form_ga": away_form_ga,
            "home_venue_gf": home_venue_gf, "home_venue_ga": home_venue_ga,
            "away_venue_gf": away_venue_gf, "away_venue_ga": away_venue_ga,
            "home_h2h_winrate": home_h2h_winrate,
            "home_rest_days": min(home_rest, 30), "away_rest_days": min(away_rest, 30),
            "home_ppg_season": home_ppg, "away_ppg_season": away_ppg,
            "home_matches_played": home_n, "away_matches_played": away_n,
            "home_shots_for": home_shots_for, "home_shots_against": home_shots_against,
            "away_shots_for": away_shots_for, "away_shots_against": away_shots_against,
            "home_shots_target_for": home_shots_target_for, "home_shots_target_against": home_shots_target_against,
            "away_shots_target_for": away_shots_target_for, "away_shots_target_against": away_shots_target_against,
            "home_corners_for": home_corners_for, "home_corners_against": home_corners_against,
            "away_corners_for": away_corners_for, "away_corners_against": away_corners_against,
            "has_shot_data": has_shot_data,
            "market_prob_home": market_prob_home, "market_prob_draw": market_prob_draw,
            "market_prob_away": market_prob_away, "has_odds_data": has_odds_data,
            # target-variabler (kun for trening/evaluering)
            "target_result": ftr,          # H / D / A
            "target_home_goals": fthg,
            "target_away_goals": ftag,
        })

        # --- Oppdater historikk MED denne kampen (etter at features er hentet ut) ---
        home_pts = 3 if ftr == "H" else (1 if ftr == "D" else 0)
        away_pts = 3 if ftr == "A" else (1 if ftr == "D" else 0)

        last_matches[home].append({"points": home_pts, "gf": fthg, "ga": ftag})
        last_matches[away].append({"points": away_pts, "gf": ftag, "ga": fthg})
        home_matches[home].append({"gf": fthg, "ga": ftag})
        away_matches[away].append({"gf": ftag, "ga": fthg})
        last_match_date[home] = date
        last_match_date[away] = date

        # Skudd-historikk oppdateres kun når vi faktisk har skuddstatistikk for kampen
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
        h2h[h2h_key].append({"winner": winner})

        season_points[season][home] += home_pts
        season_points[season][away] += away_pts
        season_gf[season][home] += fthg
        season_ga[season][home] += ftag
        season_gf[season][away] += ftag
        season_ga[season][away] += fthg
        season_played[season][home] += 1
        season_played[season][away] += 1

        elo.update(home, away, fthg, ftag, neutral=neutral)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = load_raw_data()
    print(f"Lastet {len(raw)} kamper fra {raw['season'].nunique()} sesonger")
    feats = build_features(raw)
    feats.to_csv(Path(__file__).parent / "features.csv", index=False)
    print(f"Bygget {len(feats)} rader med features -> features.csv")
    print(feats.tail(3).T)
