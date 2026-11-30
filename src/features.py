from collections import defaultdict, deque
import numpy as np
import pandas as pd

# we will use a Elo system which is way better than the Rank 1 because this way we weight the opponent quality
def expected_elo_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))

# player state dictionaries
def build_historical_features(df: pd.DataFrame, base_elo: float = 1500.0, k_factor: float = 32.0, surface_k_factor: float = 28.0) -> pd.DataFrame:
    df = df.copy().reset_index(drop = True) # copy to avoid mutating the caller's DataFrame
    elo = defaultdict(lambda: base_elo) # defaultdict automatically initializes unseen players without KeyError checks
    surf_elo = defaultdict(lambda: defaultdict(lambda: base_elo))
    match_history = defaultdict(lambda: deque(maxlen=50)) # deque(maxlen=50) keeps only the last 50 outcomes (1=win, 0=loss)
    surf_history = defaultdict(lambda: defaultdict(lambda: deque(maxlen = 50)))
    match_dates = defaultdict(list)
    h2h_wins = defaultdict(int)
    # pre-allocate numpy arrays for fast 0(1)
    n = len(df)
    feats = {
        "W_Elo": np.zeros(n),           "L_Elo": np.zeros(n),
        "W_SurfElo": np.zeros(n),       "L_SurfElo": np.zeros(n),
        "W_WinRate_10": np.zeros(n),    "L_WinRate_10": np.zeros(n),
        "W_WinRate_25": np.zeros(n),    "L_WinRate_25": np.zeros(n),
        "W_SurfWinRate": np.zeros(n),   "L_SurfWinRate": np.zeros(n),
        "W_MatchesPlayed": np.zeros(n), "L_MatchesPlayed": np.zeros(n),
        "W_DaysRest": np.zeros(n),      "L_DaysRest": np.zeros(n),
        "W_MatchesLast7d": np.zeros(n), "L_MatchesLast7d": np.zeros(n),
        "W_H2H": np.zeros(n),           "L_H2H": np.zeros(n),
    }

    for i, row in df.iterrows():
        w = row["Winner"]
        l = row["Loser"]
        surf = str(row.get("Surface", "Hard")).strip()
        date = row["Date"]
        # READ PRE-MATCH STATE
        w_elo_pre, l_elo_pre = elo[w], elo[l]
        w_selo_pre, l_selo_pre = surf_elo[surf][w], surf_elo[surf][l]

        feats["W_Elo"][i] = w_elo_pre
        feats["L_Elo"][i] = l_elo_pre
        feats["W_SurfElo"][i] = w_selo_pre
        feats["L_SurfElo"][i] = l_selo_pre

        w_hist, l_hist = list(match_history[w]), list(match_history[l])
        feats["W_WinRate_10"][i] = np.mean(w_hist[-10:]) if w_hist else 0.5
        feats["L_WinRate_10"][i] = np.mean(l_hist[-10:]) if l_hist else 0.5
        feats["W_WinRate_25"][i] = np.mean(w_hist[-25:]) if w_hist else 0.5
        feats["L_WinRate_25"][i] = np.mean(l_hist[-25:]) if l_hist else 0.5

        w_shist = list(surf_history[surf][w])
        l_shist = list(surf_history[surf][l])
        feats["W_SurfWinRate"][i] = np.mean(w_shist[-20:]) if w_shist else 0.5
        feats["L_SurfWinRate"][i] = np.mean(l_shist[-20:]) if l_shist else 0.5

        feats["W_MatchesPlayed"][i] = len(match_dates[w])
        feats["L_MatchesPlayed"][i] = len(match_dates[l])

        if match_dates[w]:
            feats["W_DaysRest"][i] = min((date - match_dates[w][-1]).days, 60)
            feats["W_MatchesLast7d"][i] = sum(1 for d in match_dates[w][-10:] if 0 <= (date - d).days <= 7)
        else:
            feats["W_DaysRest"][i] = 30.0
            feats["W_MatchesLast7d"][i] = 0

        if match_dates[l]:
            feats["L_DaysRest"][i] = min((date - match_dates[l][-1]).days, 60)
            feats["L_MatchesLast7d"][i] = sum(1 for d in match_dates[l][-10:] if 0 <= (date - d).days <= 7)
        else:
            feats["L_DaysRest"][i] = 30.0
            feats["L_MatchesLast7d"][i] = 0

        feats["W_H2H"][i] = h2h_wins[(w, l)]
        feats["L_H2H"][i] = h2h_wins[(l, w)]
        # WRITE POST-MATCH UPDATES
        series = str(row.get("Series", ""))
        k_mult = 1.2 if "Grand Slam" in series else 1.0

        exp_w = expected_elo_score(w_elo_pre, l_elo_pre)
        elo[w] = w_elo_pre + (k_factor * k_mult) * (1.0 - exp_w)
        elo[l] = l_elo_pre + (k_factor * k_mult) * (0.0 - (1.0 - exp_w))

        exp_sw = expected_elo_score(w_selo_pre, l_selo_pre)
        surf_elo[surf][w] = w_selo_pre + (surface_k_factor * k_mult) * (1.0 - exp_sw)
        surf_elo[surf][l] = l_selo_pre + (surface_k_factor * k_mult) * (0.0 - (1.0 - exp_sw))

        match_history[w].append(1)
        match_history[l].append(0)
        surf_history[surf][w].append(1)
        surf_history[surf][l].append(0)

        match_dates[w].append(date)
        match_dates[l].append(date)
        h2h_wins[(w, l)] += 1

    for col_name, values in feats.items():
        df[col_name] = values

    return df