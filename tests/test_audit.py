import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "audit"))
from pipelines import LEAKS, build_features, feature_columns, run, select_features  # noqa: E402
from probe import probe  # noqa: E402
from simulate import simulate  # noqa: E402


@pytest.fixture(scope="module")
def small():
    return simulate(n_matches=8, seed=3)


def test_simulator_expected_runs_is_the_true_mean():
    df = simulate(n_matches=20, seed=1)
    # E[runs - expected_runs] = 0 if expected_runs is the conditional mean
    resid = df.runs - df.expected_runs
    assert abs(resid.mean()) < 3 * resid.std() / np.sqrt(len(df))


def test_noise_world_has_no_signal():
    df = simulate(n_matches=20, signal=0.0, seed=1)
    assert df.expected_runs.std() < 1e-12


def test_probe_flags_every_leaky_feature_in_main_py(small):
    hits = probe(lambda d: build_features(d, LEAKS), small, target="runs", n_probes=6)
    assert "striker_recent_avg_runs_3" in hits
    assert {"striker_encoded", "bowler_encoded"} <= set(hits)
    hits = probe(lambda d: build_features(d, LEAKS), small, target="player_out", n_probes=6)
    assert "player_out_rolling_avg_5" in hits


@pytest.mark.parametrize("target", ["runs", "player_out"])
def test_honest_features_pass_the_probe(small, target):
    assert probe(lambda d: build_features(d, ()), small, target=target, n_probes=6) == {}


def test_fast_rfe_selects_the_same_columns_as_sklearn(small):
    feat = build_features(small, LEAKS)
    cols = feature_columns(feat)[:60]  # keep sklearn's slow path quick
    rows = np.ones(len(feat), dtype=bool)
    assert select_features(feat, cols, rows) == select_features(feat, cols, rows, exact_sklearn=True)


def test_main_py_beats_the_impossible_ceiling_and_honest_does_not():
    df = simulate(n_matches=20, signal=1.0, seed=7)
    leaky, honest = run(df, LEAKS), run(df, ())
    assert leaky["holdout_r2"] > leaky["oracle_r2"] + 0.05     # reads the answer
    assert honest["holdout_r2"] < honest["oracle_r2"] + 0.02   # cannot beat E[runs | x]
