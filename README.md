# Tennis Match Prediction: Leak-Free Dynamic Elo & Ensemble Modeling

> **University Project** — Bachelor's Degree in Data Science, *Artificial Intelligence*  
> Università Ca' Foscari Venezia

An end-to-end, strictly leak-free machine learning pipeline for predicting professional men's tennis (ATP Tour) match outcomes and estimating calibrated win probabilities across the **2022–2026** seasons.

---

## Project Overview

Predicting professional tennis outcomes is a high-variance, non-stationary classification problem where player form evolves continuously, surface specialization matters heavily, and naive preprocessing or random cross-validation easily introduces severe temporal data leakage.

This project designs a modular Python pipeline and evaluates two tree-based ensemble paradigms—**Bagging** (`RandomForestClassifier`) and **Gradient Boosting** (`LGBMClassifier`)—against static ATP rankings and a vig-free **Bet365** market benchmark, without ever feeding betting odds into the models.

Full methodology, mathematical formulations, and empirical results are documented in the accompanying 5-page technical report: [`report/report.pdf`](report/report.pdf).

---

## How It Works

### 1. Data Ingestion & Sanitization (`src/preprocessing.py`)
* **Dataset:** `13,283` raw ATP matches from [tennis-data.co.uk](http://www.tennis-data.co.uk/) spanning January 3, 2022 to November 22, 2026.
* **Strict Chronological Ordering:** Matches are sorted by `(Date, OrigRow)` to preserve intra-day tournament round sequencing.
* **Filtering:** Removes `481` incomplete matches (`385` retirements, `92` walkovers, `4` awarded), leaving `12,802` completed matches. Unranked players (`"NR"`) are imputed conservatively (`Rank = 1500`, `Pts = 0`).
* **Target Symmetrization:** Because raw spreadsheets always list the match winner first, each match is randomly mapped to `(Player_A, Player_B)` with probability `0.5` (`seed=42`), producing a balanced target (`50.06%` class `0`, `49.94%` class `1`).

### 2. Leak-Free Feature Engineering (`src/features.py`)
All 18 historical features (9 per player) are computed in a single $O(N)$ chronological pass enforcing a strict **Read-Before-Write** invariant—each athlete's state is recorded *before* applying the current match outcome:
* **Dynamic Global & Surface-Specific Elo:** Initialized at `1500`, updated with $K=32$ (global), $K_{\text{surf}}=28$ (Hard/Clay/Grass), and a Grand Slam multiplier $m=1.2$.
* **Multi-Horizon Form:** Rolling win rates over the last `10` and `25` overall matches and last `20` surface matches (neutral `0.5` cold-start prior).
* **Fatigue, Experience & Matchups:** Cumulative matches played, days since last match (capped at `60` days), trailing 7-day match load, and head-to-head history.
* **Pairwise Differentials & Nonlinear Rank Compression:** Computes $\Delta X = X_A - X_B$ alongside $\text{LogRankRatio} = \ln(1 + \text{Rank}_B) - \ln(1 + \text{Rank}_A)$ to compress lower-tier ranking gaps relative to top-10 matchups.
* **Warm-Up Burn-In:** The entire `2022` season (`2,547` matches) is discarded after feature computation so Elo ratings converge before training, yielding `10,255` modeling matches (`2023–2026`).

### 3. Temporal Validation & Model Tuning (`notebooks/02_modeling_and_tuning.ipynb`)
* **Chronological Split:** `2023–2025` (`7,740` matches, `75.5%`) for training/CV; the entire `2026` season (`2,515` matches, `24.5%`) locked as an untouched hold-out test set.
* **Leak-Free Pipelines:** `StandardScaler` and `OneHotEncoder` are wrapped inside `scikit-learn` `Pipeline` objects fitted strictly within each fold of 5-fold expanding-window `TimeSeriesSplit`.
* **Optimization Objective:** `RandomizedSearchCV` optimizes **Binary Log-Loss** (`neg_log_loss`) to favor calibrated probabilities over noisy hard decisions.

---

## Results on the Locked 2026 Test Set ($N = 2{,}515$)

| Model / Benchmark | Accuracy | Binary Log-Loss | ROC-AUC |
| :--- | :---: | :---: | :---: |
| Baseline 1: Majority Class | 49.50% | 0.6932 | 0.5000 |
| Baseline 2: Better ATP Rank | 64.37% | — | — |
| **Scikit-Learn: Tuned Random Forest** | 65.53% | **0.6176** | **0.7142** |
| **External: Tuned LightGBM** | **65.92%** | 0.6191 | **0.7142** |
| Market Benchmark: Bet365 Implied Odds | 68.37% | 0.5938 | 0.7451 |

### Key Analytical Takeaways (`notebooks/03_evaluation_and_errors.ipynb`)
* **Zero Overfitting:** Both tuned models achieve slightly lower Log-Loss on the held-out `2026` test set than during `2023–2025` cross-validation (`0.6224` RF, `0.6239` LightGBM).
* **Feature Importance:** Out-of-sample permutation importance (`15` repeats) ranks our custom **`Diff_Elo` #1** across both models. `LogRankRatio` delivers `5–6x` higher Log-Loss impact than raw `Diff_Rank`, and `Diff_DaysRest` contributes independent non-skill signal.
* **Error Analysis:** Cross-referencing the Bottom-5% worst LightGBM misses (`126` matches) with Bet365 odds shows that **`85.7%` (`108` matches)** were genuine tour upsets that bookmakers also priced below `35%`. Only **`4.0%` (`5` matches)** were true model blind spots, tracing to three concrete limits of historical ATP spreadsheets:
  1. **Player inactivity / layoff rust** (static Elo does not decay during extended breaks).
  2. **Challenger-to-ATP cold-start lag** (rising players with few tracked ATP matches).
  3. **Upstream data quality** (one anomalous odds entry in the raw 2026 file).

---

## Repository Structure

```text
Tennis_Prediction_Model/
├── data/
│   ├── raw/                             # Yearly ATP Excel files (2022–2026) from tennis-data.co.uk
│   └── processed/                       # Generated parquet datasets & serialized .joblib models
├── src/
│   ├── preprocessing.py                 # Chronological loading, cleaning, and 50/50 symmetrization
│   └── features.py                      # O(N) Read-Before-Write Elo, form, fatigue, and H2H tracker
├── notebooks/
│   ├── data_and_features.ipynb        # Data cleaning, feature generation, and EDA plots
│   ├── modeling_and_tuning.ipynb     # TimeSeriesSplit CV, RF & LightGBM tuning, 2026 evaluation
│   └── eval_and_errors.ipynb   # Permutation importance & Most Correct vs. Most Wrong analysis
├── report/
│   ├── figures/                         # High-res plots exported by notebooks
│   ├── main.tex                         # LaTeX source for the 5-page technical report
│   └── main.pdf                         # Compiled final report
└── README.md
```

---

## Setup & Reproduction

### 1. Install Python Dependencies
```bash
pip install numpy pandas scikit-learn lightgbm matplotlib seaborn joblib pyarrow openpyxl jupyter
```

### 2. Run the Pipeline
Execute the notebooks in sequential order from the `notebooks/` directory:
1. `data_and_features.ipynb` — cleans raw spreadsheets, builds leak-free features, and saves `data/processed/tennis_features.parquet`.
2. `modeling_and_tuning.ipynb` — tunes Random Forest and LightGBM via `TimeSeriesSplit`, evaluates on `2026`, and exports tuned pipelines and predictions.
3. `eval_and_errors.ipynb` — computes out-of-sample permutation importance, conducts error analysis, and exports report figures.

### 3. Compile the LaTeX Report (Optional, Ubuntu/Linux)
```bash
cd report
latexmk -pdf main.tex && latexmk -c
```

---

## Future Work
* Implement a time-decay uncertainty rating system (**Glicko-2**) to model rust after extended player layoffs.
* Integrate **ATP Challenger Tour** match histories to eliminate cold-start rating lag for rising players.
* Combine or calibrate Random Forest and LightGBM probabilities (e.g., soft voting or isotonic calibration) to merge LightGBM's accuracy with Random Forest's sharper probability calibration.

---

## Data Source
Match records and historical odds are sourced from [tennis-data.co.uk](http://www.tennis-data.co.uk/). This project was developed strictly for academic research and educational purposes.