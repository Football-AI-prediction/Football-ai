"""
train.py
Trener to modeller på feature-tabellen fra features.py:

  1. En klassifiseringsmodell (XGBoost) som predikerer H/D/A (utfall)
  2. To Poisson-regresjonsmodeller (statsmodels-lignende via sklearn PoissonRegressor)
     som predikerer forventet antall mål for hjemme- og bortelag hver for seg.
     Disse kan kombineres til sannsynligheter for eksakte resultater (0-0, 1-0, 2-1, osv.)

Evaluering skjer med et tidsbasert train/test-split (de siste ~20% av kampene
brukes som testsett), siden man i praksis alltid predikerer FREMTIDIGE kamper.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error
import xgboost as xgb

BASE_DIR = Path(__file__).parent

COMPETITIONS = [
    "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1",
    "Landskamp - VM sluttspill", "Landskamp - kontinentalmesterskap",
    "Landskamp - kvalifisering", "Landskamp - vennskapskamp", "Landskamp - annet",
]

BASE_FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "home_form_pts", "away_form_pts",
    "home_form_gf", "home_form_ga", "away_form_gf", "away_form_ga",
    "home_venue_gf", "home_venue_ga", "away_venue_gf", "away_venue_ga",
    "home_h2h_winrate",
    "home_rest_days", "away_rest_days",
    "home_ppg_season", "away_ppg_season",
    "neutral_venue",
]

# Skudd-baserte faktorer (proxy for xG) - kun tilgjengelig for klubblag.
# has_shot_data forteller modellen om disse tallene faktisk finnes for kampen,
# slik at den ikke overtolker NaN/0 for landskamper.
SHOT_FEATURE_COLS = [
    "home_shots_for", "home_shots_against", "away_shots_for", "away_shots_against",
    "home_shots_target_for", "home_shots_target_against",
    "away_shots_target_for", "away_shots_target_against",
    "home_corners_for", "home_corners_against", "away_corners_for", "away_corners_against",
    "has_shot_data",
]

# Markedets implisitte sannsynligheter (fra bookmaker-odds, normalisert).
# NB: kun tilgjengelig for HISTORISKE klubbkamper - ved prediksjon av en
# hypotetisk/fremtidig kamp har vi ikke ekte odds, så disse blir da NaN
# (imputert) og har_odds_data=0, med mindre brukeren oppgir odds manuelt.
ODDS_FEATURE_COLS = ["market_prob_home", "market_prob_draw", "market_prob_away", "has_odds_data"]

# One-hot-kolonner for hvilken konkurranse kampen tilhører (ulike ligaer/
# landskamp-typer scorer og fordeler seg ulikt, så modellen bør vite konteksten)
COMPETITION_COLS = [f"comp_{c}" for c in COMPETITIONS]
FEATURE_COLS = BASE_FEATURE_COLS + SHOT_FEATURE_COLS + ODDS_FEATURE_COLS + COMPETITION_COLS


def add_competition_dummies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in COMPETITIONS:
        df[f"comp_{c}"] = (df["competition"] == c).astype(int)
    df["neutral_venue"] = df["neutral_venue"].astype(int)
    return df


# Par av kolonner som skal byttes om når vi speilvender en kamp
_MIRROR_PAIRS = [
    ("elo_home", "elo_away"),
    ("home_form_pts", "away_form_pts"),
    ("home_form_gf", "away_form_gf"), ("home_form_ga", "away_form_ga"),
    ("home_venue_gf", "away_venue_gf"), ("home_venue_ga", "away_venue_ga"),
    ("home_rest_days", "away_rest_days"),
    ("home_ppg_season", "away_ppg_season"),
    ("home_shots_for", "away_shots_for"), ("home_shots_against", "away_shots_against"),
    ("home_shots_target_for", "away_shots_target_for"),
    ("home_shots_target_against", "away_shots_target_against"),
    ("home_corners_for", "away_corners_for"), ("home_corners_against", "away_corners_against"),
    ("market_prob_home", "market_prob_away"),
    ("target_home_goals", "target_away_goals"),
]


def mirror_neutral_matches(df: pd.DataFrame) -> pd.DataFrame:
    """For nøytrale kamper (typisk VM/mesterskap) er det vilkårlig hvilket lag
    som er oppført som 'hjemme' i kildedataene. Uten korrigering kan modellen
    plukke opp et falskt mønster knyttet til denne oppføringsrekkefølgen (f.eks.
    at 'hjemme'-laget litt oftere spiller uavgjort), selv om det ikke gjenspeiler
    noen reell fordel. Vi legger derfor til en speilvendt kopi av hver nøytral
    kamp (hjemme/borte byttet om), slik at modellen ser begge varianter like
    ofte og ikke kan stole på rekkefølgen som et signal."""
    neutral = df[df["neutral_venue"] == 1].copy()
    if neutral.empty:
        return df

    mirrored = neutral.copy()
    for col_a, col_b in _MIRROR_PAIRS:
        mirrored[col_a], mirrored[col_b] = neutral[col_b].values, neutral[col_a].values
    mirrored["elo_diff"] = mirrored["elo_home"] - mirrored["elo_away"]
    mirrored["home_h2h_winrate"] = 1 - neutral["home_h2h_winrate"]
    mirrored["target_result"] = neutral["target_result"].map({"H": "A", "A": "H", "D": "D"})

    return pd.concat([df, mirrored], ignore_index=True)

RESULT_MAP = {"H": 0, "D": 1, "A": 2}
RESULT_MAP_INV = {v: k for k, v in RESULT_MAP.items()}


def time_based_split(df: pd.DataFrame, test_frac=0.2):
    df = df.sort_values("date").reset_index(drop=True)
    # Dropp de aller første kampene i datasettet der form/h2h-features er tomme (kald start)
    df = df[df["home_matches_played"] >= 3].reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train_outcome_classifier(train_df, test_df):
    X_train, y_train = train_df[FEATURE_COLS], train_df["target_result"].map(RESULT_MAP)
    X_test, y_test = test_df[FEATURE_COLS], test_df["target_result"].map(RESULT_MAP)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)
    preds = probs.argmax(axis=1)

    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, probs, labels=[0, 1, 2])

    # Baseline: alltid predikere hjemmeseier (vanligste utfall)
    baseline_acc = (y_test == 0).mean()

    print("=== Utfallsmodell (H/D/A) ===")
    print(f"Accuracy:            {acc:.3f}")
    print(f"Log loss:            {ll:.3f}")
    print(f"Baseline (alltid H): {baseline_acc:.3f}")

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\nViktigste faktorer (feature importance):")
    print(importances.head(10).to_string())

    return model, {"accuracy": acc, "log_loss": ll, "baseline_accuracy": baseline_acc}


def train_goal_models(train_df, test_df):
    # Landskamper mangler skuddstatistikk (NaN) - Poisson-modellen tåler ikke
    # NaN slik XGBoost gjør, så vi imputerer med medianen fra treningssettet
    # før skalering.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = scaler.fit_transform(imputer.fit_transform(train_df[FEATURE_COLS]))
    X_test = scaler.transform(imputer.transform(test_df[FEATURE_COLS]))

    home_model = PoissonRegressor(alpha=1.0, max_iter=1000)
    away_model = PoissonRegressor(alpha=1.0, max_iter=1000)

    home_model.fit(X_train, train_df["target_home_goals"])
    away_model.fit(X_train, train_df["target_away_goals"])

    pred_home = home_model.predict(X_test)
    pred_away = away_model.predict(X_test)

    mae_home = mean_absolute_error(test_df["target_home_goals"], pred_home)
    mae_away = mean_absolute_error(test_df["target_away_goals"], pred_away)

    print("\n=== Målmodeller (Poisson) ===")
    print(f"MAE hjemmemål: {mae_home:.3f}")
    print(f"MAE bortemål:  {mae_away:.3f}")

    return home_model, away_model, scaler, imputer, {"mae_home": mae_home, "mae_away": mae_away}


def main():
    df = pd.read_csv(BASE_DIR / "features.csv", parse_dates=["date"])
    df = add_competition_dummies(df)
    train_df, test_df = time_based_split(df)

    n_before = len(train_df)
    train_df = mirror_neutral_matches(train_df)
    print(f"Speilvendte {len(train_df) - n_before} nøytrale kamper og la dem til i treningssettet "
          f"(for å hindre at modellen lærer seg en falsk hjemme/borte-fordel på nøytral bane)\n")

    print("Kamper per konkurranse i datasettet:")
    print(df["competition"].value_counts().to_string())
    print()
    print(f"Treningssett: {len(train_df)} kamper | Testsett: {len(test_df)} kamper\n")

    outcome_model, outcome_metrics = train_outcome_classifier(train_df, test_df)
    home_goal_model, away_goal_model, scaler, imputer, goal_metrics = train_goal_models(train_df, test_df)

    joblib.dump({
        "outcome_model": outcome_model,
        "home_goal_model": home_goal_model,
        "away_goal_model": away_goal_model,
        "scaler": scaler,
        "imputer": imputer,
        "feature_cols": FEATURE_COLS,
        "metrics": {**outcome_metrics, **goal_metrics},
    }, BASE_DIR / "model.joblib")

    print("\nModeller lagret -> model.joblib")


if __name__ == "__main__":
    main()
