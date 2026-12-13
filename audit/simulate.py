"""Synthetic T20 ball-by-ball data with a KNOWN data-generating process.

The columns match what main.py expects from `cricket_data.csv` (that file was
never committed). Because we generate the data, we know E[runs | pre-ball
information] exactly, so we can compute the best R^2 any honest model could
reach (the "oracle ceiling"). A pipeline that reports more than the ceiling is
reading the answer, not predicting it.

signal = 0.0  -> runs are independent of every column (honest R^2 ~ 0)
signal = 1.0  -> runs depend on batter skill, bowler skill, line/length,
                 pitch and pace through a known softmax model
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOMES = np.array([0, 1, 2, 3, 4, 6, -1])  # -1 = wicket (0 runs)
RUNS = np.where(OUTCOMES < 0, 0, OUTCOMES)
BASE_LOGITS = np.array([1.10, 1.00, -0.40, -2.60, -0.10, -0.90, -1.00])
# How each latent push moves the outcome distribution (towards boundaries vs dots/wickets)
ATTACK = np.array([-0.6, 0.0, 0.2, 0.3, 0.8, 1.0, -0.4])
DANGER = np.array([0.3, -0.1, -0.2, 0.0, -0.3, -0.2, 0.9])

LINE_LENGTHS = ["full", "good", "short", "yorker", "wide"]
LINE_ATTACK = {"full": 0.5, "good": -0.4, "short": 0.3, "yorker": -0.7, "wide": 0.4}
LINE_DANGER = {"full": 0.0, "good": 0.4, "short": 0.1, "yorker": 0.5, "wide": -0.5}
PITCHES = ["flat", "green", "dusty"]
PITCH_ATTACK = {"flat": 0.35, "green": -0.25, "dusty": -0.1}
WEATHER = ["clear", "overcast", "humid"]
SHOTS = ["defend", "drive", "pull", "cut", "leave", "sweep"]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def simulate(n_matches: int = 60, signal: float = 1.0, seed: int = 0,
             n_teams: int = 8) -> pd.DataFrame:
    """Return a ball-by-ball frame, ordered by match, innings, ball.

    Includes `expected_runs`: the true E[runs | everything known before the
    ball]. It is for scoring only and must never be used as a feature.
    """
    rng = np.random.default_rng(seed)
    teams = [f"T{t}" for t in range(n_teams)]
    batters = {t: [f"{t}_bat{i}" for i in range(7)] for t in teams}
    bowlers = {t: [f"{t}_bowl{i}" for i in range(5)] for t in teams}
    bat_skill = {p: rng.normal(0, 0.6) for t in teams for p in batters[t]}
    bowl_skill = {p: rng.normal(0, 0.5) for t in teams for p in bowlers[t]}

    # Pre-match career stats: noisy readouts of skill (legitimate features)
    def career(p: str, kind: str) -> dict:
        if kind == "bat":
            s = bat_skill[p]
            return dict(striker_avg_runs=1.2 + 0.25 * s + rng.normal(0, 0.05),
                        striker_avg_sr=120 + 25 * s + rng.normal(0, 5),
                        striker_avg_boundary_percent=12 + 4 * s + rng.normal(0, 1),
                        striker_avg_middled_percent=60 + 6 * s + rng.normal(0, 2),
                        striker_avg_edged_percent=10 - 2 * s + rng.normal(0, 1))
        s = bowl_skill[p]
        return dict(bowler_avg_wickets=1.0 + 0.4 * s + rng.normal(0, 0.1),
                    bowler_avg_economy=8.0 - 0.8 * s + rng.normal(0, 0.3))

    bat_stats = {p: career(p, "bat") for t in teams for p in batters[t]}
    bowl_stats = {p: career(p, "bowl") for t in teams for p in bowlers[t]}

    rows = []
    for m in range(n_matches):
        a, b = rng.choice(teams, size=2, replace=False)
        pitch = rng.choice(PITCHES)
        weather = rng.choice(WEATHER)
        for inn, (bat, bowl) in enumerate([(a, b), (b, a)]):
            order = list(batters[bat])
            striker, non_striker, nxt = order[0], order[1], 2
            for ball in range(120):
                over = ball // 6
                bowler = bowlers[bowl][over % 5]
                line = rng.choice(LINE_LENGTHS, p=[0.25, 0.35, 0.2, 0.1, 0.1])
                pace = float(rng.normal(135, 8)) if over % 5 < 3 else np.nan
                spin = float(rng.normal(80, 6)) if over % 5 >= 3 else np.nan
                movement = float(abs(rng.normal(1.0, 0.6)))
                attack = (bat_skill[striker] + LINE_ATTACK[line] + PITCH_ATTACK[pitch]
                          - 0.5 * bowl_skill[bowler]
                          - (0.0 if np.isnan(pace) else 0.02 * (pace - 135)))
                danger = (LINE_DANGER[line] + 0.6 * bowl_skill[bowler]
                          - 0.4 * bat_skill[striker] + 0.3 * (movement - 1.0))
                p = _softmax(BASE_LOGITS + signal * (attack * ATTACK + danger * DANGER))
                k = rng.choice(len(OUTCOMES), p=p)
                runs = int(RUNS[k])
                out = int(OUTCOMES[k] < 0)
                rows.append(dict(
                    match_id=m, innings=inn, ball_number=ball,
                    batting_team=bat, bowling_team=bowl,
                    striker=striker, non_striker=non_striker, bowler=bowler,
                    line_length=line, pitch_condition=pitch, weather_condition=weather,
                    shot_type=rng.choice(SHOTS),  # independent of runs by construction
                    pace=pace, spin=spin, movement=movement,
                    **bat_stats[striker], **bowl_stats[bowler],
                    runs=runs, player_out=out,
                    expected_runs=float(p @ RUNS),
                ))
                if out:
                    striker = order[nxt % 7]
                    nxt += 1
                elif runs % 2 == 1:
                    striker, non_striker = non_striker, striker
                if ball % 6 == 5:
                    striker, non_striker = non_striker, striker
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = simulate()
    print(df.head())
    print(df.runs.value_counts().sort_index())
