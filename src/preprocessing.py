import glob
import os
import numpy as np
import pandas as pd

def load_raw_data(raw: str) -> pd.DataFrame:
    # ooking over all excel files
    files = sorted(glob.glob(os.path.join(raw, "*.xlsx"))) # we load the files in order
    if not files:
        raise FileNotFoundError(f"No .xlsx files have been found!")
    # reading all the  data and order them
    dfs = []
    for f in files:
        df_year = pd.read_excel(f)
        df_year["Source File"] = os.path.basename(f)
        dfs.append(df_year)
    df = pd.concat(dfs, ignore_index = True) # we avoid for the row to start from 0 so it won't create duplicates
    # parsing data and removing bad rows
    df["Date"] = pd.to_datetime(df["Date"], errors = "coerce") # this prevents the malformed date string turning them into "Not a Time(NaT)"
    df = df.dropna(subset = ["Date", "Winner", "Loser"]).copy()
    # sorting the rows chronologically
    df["OrigRow"] = np.arange(len(df)) # this helps us when there are matches in the same day so we can keep the original row-index
    df = df.sort_values(["Date", "OrigRow"]).reset_index(drop = True)
    return df

def clean_matches(df: pd.DataFrame, keep_completed_only: bool = True) -> pd.DataFrame:
    df.copy() # we prevent for the DataFrame's caller to be moved
    # using this to filter the walkovers and retirements
    if keep_completed_only and "Comment" in df.columns: # this way we teach the ML to learn from completed matches, not from sudden match injury or other things
        df = df[df["Comment"].astype(str).str.strip() == "Completed"].copy() 

    # cleaning the names of accidental spaces
    df["Winner"] = df["Winner"].astype(str).str.strip() # used as a safety because "Alcaraz C. " and "Alcaraz C." will be treated as different players 
    df["Loser"] = df["Loser"].astype(str).str.strip()

    # forcing numeric types
    numeric_cols = ["WRank", "LRank", "WPts", "LPts", "Best of", "B365W", "B365L"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors = "coerce")

    # inputing missing rankings (ex: unranked qualifiers...)
    df["WRank"] = df["WRank"].fillna(1500.0)
    df["LRank"] = df["LRank"].fillna(1500.0)
    df["WPts"] = df["WPts"].fillna(0.0)
    df["LPts"] = df["LPts"].fillna(0.0)
    return df.reset_index(drop = True)


# Every row always puts the actual winner in the Winner column and the loser in the Loser column.
# If you feed the ranks (WRank and LRank) straight into a model like Random Forest, it 
# quickly learns the cheat: “whatever is in the first column always wins.” You get perfect training accuracy, but the model is useless in the real world.
# The fix is called symmetrization so basically we flip a coin for every match 
# Heads -> Player A = Winner, Player B = Loser, Target = 1
# Tails -> Player A = Loser, Player B = Winner, Target = 0
# This randomly swaps who is listed first, so the model can no longer rely on column position. 
# It also makes the majority-class baseline exactly 50%, which means any accuracy above 50% is real predictive signal.
def symmetrize_matches(df_features: pd.DataFrame, seed: int = 42) ->pd.DataFrame:
    # doing 50/50 coin flip per match 
    rng =np.random.default_rng(seed)
    swap_mask = rng.random(len(df_features)) < 0.5

    # copying match-level context
    out = pd.DataFrame(index = df_features.index)
    out["Date"] = df_features["Date"]
    out["Tournament"] = df_features.get("Tournament", "Unknown")
    out["Series"] = df_features.get("Series", "Unknown")
    out["Court"] = df_features.get("Court", "Outdoor")
    out["Surface"] = df_features.get("Surface", "Hard")
    out["Round"] = df_features.get("Round", "Unknown")
    out["Best_of"] = df_features["Best of"].fillna(3) if "Best of" in df_features.columns else 3

    # assigning Player_A and PLayer_B
    out["Player_A"] = np.where(swap_mask, df_features["Winner"], df_features["Loser"])
    out["Player_B"] = np.where(swap_mask, df_features["Loser"], df_features["Winner"])
    out["Target"] = swap_mask.astype(int)

    # remaping winner and loser into player_a and player_b
    paired_cols = [
        ("WRank", "LRank", "Rank"),
        ("WPts", "LPts", "Pts"),
        ("W_Elo", "L_Elo", "Elo"),
        ("W_SurfElo", "L_SurfElo", "SurfElo"),
        ("W_WinRate_10", "L_WinRate_10", "WinRate_10"),
        ("W_WinRate_25", "L_WinRate_25", "WinRate_25"),
        ("W_SurfWinRate", "L_SurfWinRate", "SurfWinRate"),
        ("W_MatchesPlayed", "L_MatchesPlayed", "MatchesPlayed"),
        ("W_DaysRest", "L_DaysRest", "DaysRest"),
        ("W_MatchesLast7d", "L_MatchesLast7d", "MatchesLast7d"),
        ("W_H2H", "L_H2H", "H2H"),
        ("B365W", "B365L", "B365"),
    ]

    for w_col, l_col, base_name in paired_cols:
        if w_col in df_features.columns and l_col in df_features.columns:
            out[f"{base_name}_A"] = np.where(swap_mask, df_features[w_col], df_features[l_col])
            out[f"{base_name}_B"] = np.where(swap_mask, df_features[l_col], df_features[w_col])

    # compute differential features
    diff_features = [
        "Rank", "Pts", "Elo", "SurfElo",
        "WinRate_10", "WinRate_25", "SurfWinRate",
        "MatchesPlayed", "DaysRest", "MatchesLast7d", "H2H",
    ]
    for feat in diff_features:
        if f"{feat}_A" in out.columns and f"{feat}_B" in out.columns:
            out[f"Diff_{feat}"] = out[f"{feat}_A"] - out[f"{feat}_B"]

    # non-linear rank compression
    out["LogRankRatio"] = np.log1p(out["Rank_B"]) - np.log1p(out["Rank_A"])

    if "B365_A" in out.columns and "B365_B" in out.columns:
        raw_p_a = 1.0 / out["B365_A"]
        raw_p_b = 1.0 / out["B365_B"]
        out["B365_ImpliedProb_A"] = raw_p_a / (raw_p_a + raw_p_b)

    return out