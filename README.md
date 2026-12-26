# Leakage audit of a ball-by-ball cricket runs model

> The repository name says baseball. `gumbo_fetcher.py` does fetch one MLB game feed, but the model
> code (`main.py`, `data_handler.py`) predicts **runs per ball in cricket**. This README covers that model.

**Headline.** On data where **no** feature carries information (the best possible R² is 0),
`main.py`'s pipeline reports **hold-out R² 0.30 and cross-validated R² 0.48**. On data with a real,
known signal it reports **0.43 / 0.59**, while the best any honest model can reach is **0.18**.
With its leaks removed, the same LightGBM model scores 0.12: about two thirds of the ceiling.
Mean over 5 seeds; ranges are in `audit/results.md`.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -q tests                     # 10 tests (~3 min)
python audit/audit.py --seeds 1 --workers 4   # one-seed audit table (~5 min)
python audit/audit.py                         # the full table below (~40 min on 7 workers)
```

`main.py` itself still needs a `cricket_data.csv` that was never committed. `audit/simulate.py`
generates the same columns from a known model, which is what makes the "best possible R²" computable.

## Check your own model for leakage

`leakcheck.py` runs the two tests that found these leaks on **your** data and **your** feature code.
No model of yours is needed; a hold-out score is not used, because it cannot see leakage.

```bash
python leakcheck.py balls.csv --target "runs_off_bat + extras" --order match_id,innings,ball \
    --features my_features:build --group match_id
```

`my_features:build` is your function: raw rows in time order in, one feature row per input row out.

1. **Change one answer, see what moves.** One row's outcome is changed and your features are rebuilt.
   A feature of that row, or of any earlier row, that moves is reading the answer or the future.
2. **Shuffle the answers.** Outcomes are shuffled within each match and a quick model is trained on the
   first 80% of rows and scored on the rest. With no information left, the honest score is about 0.

Exit code 1 on a leak, so it can gate CI. Without `--features` it checks a finished feature table for
columns that give the answer away, names that suggest after-the-event data, and duplicate rows.

**On real data.** Cricsheet's IPL ball-by-ball file (cricsheet.org, ODC-By; not stored here), first
40,000 balls, with the two feature sets in [`examples/cricsheet_features.py`](examples/cricsheet_features.py):

| Feature code | Columns that moved | R² with real runs | R² with shuffled runs | Verdict |
|---|---|---|---|---|
| `leaky` (main.py's mistakes: windows and encodings include the current ball) | 6 of 11 | **0.219** | **0.19** | leak |
| `honest` (only earlier balls) | none | 0.017 | -0.001 to -0.004 | no leak found |

Almost all of the leaky pipeline's 0.22 survives shuffling the answers: it is the answer leaking back in.
Predicting the runs of the next ball in real T20 cricket is hard, and an honest R² near 0.02 says so.

## Why a known-answer simulator

A hold-out score cannot catch leakage, because the hold-out rows carry the same leaky features.
Simulated data where we know `E[runs | everything known before the ball]` gives two checks that can:

1. **Noise world**: runs independent of every column. Any R² above about 0 is leakage.
2. **Signal world**: runs follow a known softmax model of batter, bowler, line/length, pitch and pace.
   The R² of the true conditional mean is a hard ceiling. Beating it is impossible without reading the answer.

## The five leaks, and what each one is worth

Each row adds one leak to the honest pipeline (signal world, 5 seeds):

| Configuration | hold-out R² | "CV" R² |
|---|---|---|
| oracle ceiling (true expected runs) | 0.178 | (same rows) |
| `main.py` as written | **0.431** | **0.589** |
| honest: no leaks | 0.124 | 0.077 |
| + `striker_recent_avg_runs_3` includes the current ball's runs | 0.423 | 0.384 |
| + `evaluate_model_cv` scores a model already trained on most "test" folds | 0.124 | 0.251 |
| + target encoding computed over all rows, including the ball's own runs | 0.127 | 0.091 |
| + `*_rolling_avg_5` include the current ball (incl. `player_out`) | 0.133 | 0.072 |
| + RFE feature selection fitted on train + test | 0.123 | 0.097 |

One line does almost all the damage: a "recent form" rolling mean whose window includes the ball being predicted.
The noise-world table (same structure) is in `audit/results.md`.

## The idea worth stealing: a model-free leak probe

`audit/probe.py` changes one ball's outcome (a dot becomes a four, a wicket becomes not-out),
rebuilds the features, and lists every feature of **that ball or any earlier ball** that moved.
No model, split or metric is needed, so it works on any feature pipeline in seconds. On `main.py`
it flags `striker_recent_avg_runs_3`, all five target-encoded columns and `player_out_rolling_avg_5`;
on the honest pipeline it flags nothing. The tests enforce both.

It also caught a mistake of mine: fitting the target encoder on training rows only is *not* enough,
because each training row's encoding still contains its own runs. The honest pipeline now uses a
past-only (expanding) encoder with main.py's smoothing.

## What had to change just to run main.py

- It one-hot encodes `striker`/`bowler`/... and then calls `groupby('striker')`: crash. One-hot moved later.
- `calibration_curve` on a continuous target raises; not called.
- The 81-combination grid search is replaced by main.py's own `model_2` parameters (`--grid` in
  `pipelines.run` restores it). RFE uses an exact Gram-matrix equivalent of
  `RFE(LinearRegression(), 30)`, about 10x faster; a test checks it picks the same columns as sklearn.

## Limitations

- **The audit table uses simulated data.** The simulator is my construction (T20 format, 8 teams, a softmax
  outcome model); it is what makes a "best possible R²" computable. The real-data check above uses
  Cricsheet IPL data with my own feature sets, not main.py's (its columns, such as shot type, are not in Cricsheet).
- `shot_type` is drawn independently of runs. On real data it is recorded *during* the ball, so whether
  it may be a feature depends on when the prediction is made.
- The honest model scores below 0 on pure noise (-0.07): 500 trees overfit noise. That is a property
  of main.py's model settings, reported as is.
- `gumbo_fetcher.py` (MLB) is untouched and untested; it needs network access.
