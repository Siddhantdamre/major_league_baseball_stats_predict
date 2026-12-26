"""Two feature builders for Cricsheet ball-by-ball CSVs (cricsheet.org, "CSV2" format), to try leakcheck.py on.

`leaky` makes the same mistakes as main.py: the batter's recent form and the rolling averages include the
current ball, and the batter/bowler/venue encodings average over every row. `honest` computes each feature
only from balls bowled before this one.

    python leakcheck.py all_matches.csv --target "runs_off_bat + extras" --order match_id,innings,ball \\
        --features examples.cricsheet_features:leaky --group match_id --rows 40000
"""
from __future__ import annotations

import pandas as pd

KEYS = ["striker", "bowler", "venue"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    over = df["ball"].astype(float)
    out["over"] = over.astype(int)
    out["ball_in_over"] = ((over - out["over"]) * 10).round().astype(int)
    out["innings"] = df["innings"].astype(int)
    out["is_death"] = (out["over"] >= 15).astype(int)
    out["is_powerplay"] = (out["over"] < 6).astype(int)
    return out


def _features(df: pd.DataFrame, include_current: bool) -> pd.DataFrame:
    if "runs" not in df.columns:
        df = df.assign(runs=df["target"] if "target" in df else df["runs_off_bat"] + df["extras"])
    out = _prep(df)
    y = (df["target"] if "target" in df else df["runs"]).astype(float)
    wicket = df["player_dismissed"].notna().astype(float) if "player_dismissed" in df else pd.Series(0.0, index=df.index)
    match = df["match_id"]
    inn = [match, df["innings"]]
    shift = (lambda s: s) if include_current else (lambda s: s.shift(1))

    # score so far in the innings, and wickets down
    out["runs_so_far"] = y.groupby(inn).cumsum() - (0 if include_current else y)
    out["wickets_down"] = wicket.groupby(inn).cumsum() - (0 if include_current else wicket)
    # batter's recent form: last 6 balls faced
    g = y.groupby(df["striker"], sort=False)
    out["striker_last6"] = g.transform(lambda s: shift(s).rolling(6, min_periods=1).mean()).fillna(y.mean() if include_current else 1.2)
    # momentum: last 12 balls of the innings
    out["innings_last12"] = y.groupby(inn).transform(lambda s: shift(s).rolling(12, min_periods=1).mean()).fillna(1.2)
    # player and venue encodings, smoothed toward the overall mean
    prior, k = 1.3, 50
    for c in KEYS:
        if include_current:
            st = y.groupby(df[c]).agg(["sum", "count"])
            out[f"{c}_enc"] = df[c].map((st["sum"] + k * prior) / (st["count"] + k)).astype(float)
        else:
            gg = y.groupby(df[c], sort=False)
            out[f"{c}_enc"] = ((gg.cumsum() - y) + k * prior) / (gg.cumcount() + k)
    return out


def leaky(df: pd.DataFrame) -> pd.DataFrame:
    return _features(df, include_current=True)


def honest(df: pd.DataFrame) -> pd.DataFrame:
    return _features(df, include_current=False)
