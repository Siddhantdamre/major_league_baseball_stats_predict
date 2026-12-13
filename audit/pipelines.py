"""main.py's pipeline, made runnable, with each leak behind a switch.

`run(df, leaks=ALL_LEAKS)` reproduces main.py's feature engineering and the two
numbers it prints (hold-out R^2 from the last TimeSeriesSplit fold, and the
"cross-validated" R^2 from evaluate_model_cv). `run(df, leaks=())` is the same
model and the same features, computed only from information available before
each ball, with selection and encoding fit on training rows only.

Changes needed just to make main.py run (they do not change what it computes):
  * one-hot encoding of striker/bowler/... moved after the steps that group by
    those columns (main.py one-hot encodes first, then groupby('striker') fails)
  * the hyper-parameter grid search is replaced by main.py's own second model
    (`model_2` params) so the audit runs in seconds; `--grid` restores it
  * calibration_curve is not called: it raises on a continuous target
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit

LEAKS = (
    "recent_form_includes_current_ball",  # striker_recent_avg_runs_3 rolls over the target itself
    "rolling_includes_current_ball",      # *_rolling_avg_5 include this ball (player_out!)
    "target_encoding_sees_own_runs",      # encoder averages over all rows, incl. this ball and future/test balls
    "feature_selection_on_all_rows",      # RFE fit on train + test
    "cv_scores_training_rows",            # evaluate_model_cv scores a model already trained on most "test" folds
)
ALL_LEAKS = LEAKS
CATEGORICAL = ["striker", "non_striker", "bowler", "batting_team", "bowling_team"]
MODEL_2 = dict(objective="regression", n_estimators=500, learning_rate=0.03,
               num_leaves=40, max_depth=-1, seed=100, verbose=-1, n_jobs=4)
NEVER_FEATURES = {"runs", "match_id", "player_out", "expected_runs", "innings"}


def _rolling(series: pd.Series, window: int, include_current: bool) -> pd.Series:
    s = series if include_current else series.shift(1)
    return s.rolling(window=window, min_periods=1).mean()


def build_features(df: pd.DataFrame, leaks=ALL_LEAKS, window: int = 5) -> pd.DataFrame:
    """Feature engineering from main.py. Rows must be in time order."""
    leaks = set(leaks)
    df = df.copy()

    # load_data
    df = pd.get_dummies(df, columns=["shot_type", "line_length", "pitch_condition", "weather_condition"])
    df[["pace", "spin", "movement"]] = df[["pace", "spin", "movement"]].fillna(0)

    # create_rolling_features (numeric columns except runs/ball_number, over the whole frame)
    num = [c for c in df.columns if df[c].dtype in ("int64", "float64")
           and c not in ("runs", "ball_number", "expected_runs", "innings")]
    inc = "rolling_includes_current_ball" in leaks
    for c in num:
        df[f"{c}_rolling_avg_{window}"] = _rolling(df[c], window, inc).fillna(0.0)

    # create_advanced_features
    df["striker_bowler_interaction"] = df["striker_avg_runs"] * df["bowler_avg_wickets"]
    df["striker_bowler_sr_interaction"] = df["striker_avg_sr"] * df["bowler_avg_economy"]
    inc = "recent_form_includes_current_ball" in leaks
    g = df.groupby("striker", sort=False)
    df["striker_recent_avg_runs_3"] = g["runs"].transform(lambda s: _rolling(s, 3, inc))
    if not inc:  # first ball of a batter has no history: fall back to the career average
        df["striker_recent_avg_runs_3"] = df["striker_recent_avg_runs_3"].fillna(df["striker_avg_runs"])
    for c in ["striker_avg_sr", "striker_avg_boundary_percent",
              "striker_avg_middled_percent", "striker_avg_edged_percent"]:
        short = c.replace("striker_avg_", "")
        df[f"striker_recent_{short}_3"] = g[c].transform(lambda s: s.rolling(3, min_periods=1).mean())

    # apply_target_encode (reg_strength=300, prior=0, exactly as main.py)
    for c in CATEGORICAL:
        if "target_encoding_sees_own_runs" in leaks:
            stats = df.groupby(c)["runs"].agg(["mean", "count"])
            smooth = (stats["count"] * stats["mean"]) / (stats["count"] + 300)
            df[f"{c}_encoded"] = df[c].map(smooth)
        else:
            # same smoothing, but each ball only sees the runs of EARLIER balls.
            # (Fitting on the training rows alone is not enough: a training row's
            # encoding would still contain its own runs; probe.py flags that.)
            g = df.groupby(c, sort=False)["runs"]
            past_sum = g.cumsum() - df["runs"]
            past_n = g.cumcount()
            df[f"{c}_encoded"] = past_sum / (past_n + 300)

    df = pd.get_dummies(df, columns=CATEGORICAL)
    bools = [c for c in df.columns if df[c].dtype == bool]
    df[bools] = df[bools].astype("int64")
    return df


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return [c for c in feat.columns if c not in NEVER_FEATURES]


def select_features(feat, cols, rows, n_features=30, exact_sklearn=False):
    """main.py's RFE(LinearRegression(), 30), step=1.

    The default path computes the same thing from one precomputed Gram matrix
    (minimum-norm least squares, like LinearRegression on rank-deficient
    one-hot columns), about 10x faster here. tests/test_audit.py checks it selects
    exactly the same columns as sklearn's RFE.
    """
    X = feat.loc[rows, cols].to_numpy(float)
    y = feat.loc[rows, "runs"].to_numpy(float)
    if exact_sklearn:
        rfe = RFE(LinearRegression(), n_features_to_select=n_features).fit(X, y)
        return [c for c, keep in zip(cols, rfe.support_) if keep]
    Xc = X - X.mean(0)
    G, b = Xc.T @ Xc, Xc.T @ (y - y.mean())
    alive = np.arange(len(cols))
    while len(alive) > n_features:
        coef = np.linalg.pinv(G[np.ix_(alive, alive)]) @ b[alive]
        alive = np.delete(alive, np.argsort(np.abs(coef))[0])
    return [cols[i] for i in sorted(alive)]


def _model(grid: bool):
    if not grid:
        return lgb.LGBMRegressor(**MODEL_2)
    from sklearn.model_selection import GridSearchCV
    return GridSearchCV(lgb.LGBMRegressor(objective="regression", seed=42, verbose=-1),
                        {"n_estimators": [100, 500, 1000], "learning_rate": [0.01, 0.05, 0.1],
                         "num_leaves": [31, 63, 127], "max_depth": [-1, 5, 10]},
                        cv=3, scoring="neg_mean_squared_error", n_jobs=-1)


def run(df: pd.DataFrame, leaks=ALL_LEAKS, grid: bool = False) -> dict:
    """Return main.py's two reported R^2 values plus the oracle ceiling on the same rows."""
    leaks = set(leaks)
    n = len(df)
    # main.py: loop over TimeSeriesSplit(5) on rows, keep the LAST fold
    *_, (tr, te) = TimeSeriesSplit(n_splits=5).split(np.arange(n))
    train_mask = np.zeros(n, dtype=bool)
    train_mask[tr] = True

    feat = build_features(df, leaks)
    cols = feature_columns(feat)
    sel_rows = np.ones(n, dtype=bool) if "feature_selection_on_all_rows" in leaks else train_mask
    selected = select_features(feat, cols, sel_rows)

    X, y = feat[selected], feat["runs"]
    model = _model(grid).fit(X.iloc[tr], y.iloc[tr])
    holdout = r2_score(y.iloc[te], model.predict(X.iloc[te]))
    oracle = r2_score(y.iloc[te], df["expected_runs"].iloc[te])

    # evaluate_model_cv: TimeSeriesSplit(5) over match ids
    matches = df["match_id"].unique()
    cv = []
    for ftr, fte in TimeSeriesSplit(n_splits=5).split(matches):
        test_rows = df["match_id"].isin(matches[fte]).to_numpy()
        if "cv_scores_training_rows" in leaks:
            # main.py reuses the already-trained model on folds it was trained on
            cv.append(r2_score(y[test_rows], model.predict(X[test_rows])))
            continue
        # honest: re-select and refit on this fold's earlier matches only
        fit_rows = df["match_id"].isin(matches[ftr]).to_numpy()
        s_rows = np.ones(n, dtype=bool) if "feature_selection_on_all_rows" in leaks else fit_rows
        s2 = select_features(feat, cols, s_rows)
        m = _model(grid).fit(feat.loc[fit_rows, s2], y[fit_rows])
        cv.append(r2_score(y[test_rows], m.predict(feat.loc[test_rows, s2])))
    return dict(holdout_r2=float(holdout), cv_r2=float(np.mean(cv)),
                oracle_r2=float(oracle), n_features=len(selected), features=selected)
