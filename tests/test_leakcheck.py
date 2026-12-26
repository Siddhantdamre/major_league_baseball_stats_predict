"""leakcheck.py finds leaks in feature code and in finished tables, and passes honest code."""
import numpy as np
import pandas as pd

import leakcheck
from examples import cricsheet_features as cf


def balls(n_matches=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for inn in (1, 2):
            for b in range(120):
                rows.append(dict(match_id=m, innings=inn, ball=b // 6 + (b % 6 + 1) / 10,
                                 striker=f"p{rng.integers(12)}", bowler=f"b{rng.integers(8)}", venue=f"v{m % 4}",
                                 runs_off_bat=int(rng.choice([0, 1, 2, 4, 6], p=[.4, .35, .1, .1, .05])),
                                 extras=int(rng.random() < .05), player_dismissed=None))
    d = pd.DataFrame(rows)
    d["target"] = d.runs_off_bat + d.extras
    return d


def test_probe_flags_every_leaky_column_and_none_of_the_honest_ones():
    d = balls()
    assert set(leakcheck.probe(cf.leaky, d, "target", n_probes=5)) >= {"striker_last6", "striker_enc", "runs_so_far"}
    assert leakcheck.probe(cf.honest, d, "target", n_probes=5) == {}


def test_shuffled_answers_score_well_only_with_leaky_features():
    d = balls()
    leaky = max(leakcheck.null_test(cf.leaky, d, "target", "match_id", reps=1)["scores_with_shuffled_answers"])
    honest = max(leakcheck.null_test(cf.honest, d, "target", "match_id", reps=1)["scores_with_shuffled_answers"])
    assert leaky > 0.05 and honest < 0.02


def test_finished_table_giveaways_and_cli(tmp_path):
    d = balls(8)
    d["final_runs"] = d.target * 2           # a copy of the answer under another name
    p = tmp_path / "t.csv"
    d.drop(columns=["player_dismissed"]).to_csv(p, index=False)
    found = leakcheck.table_checks(pd.read_csv(p), "target")
    assert any(f["column"] == "final_runs" and f["level"] == "leak" for f in found)
    # formula target, feature code from a module, exit code 1 on a leak and 0 on honest code
    args = [str(p), "--target", "runs_off_bat + extras", "--order", "match_id,innings,ball", "--group", "match_id", "--probes", "4"]
    assert leakcheck.main(args + ["--features", "examples.cricsheet_features:leaky"]) == 1
    assert leakcheck.main(args + ["--features", "examples.cricsheet_features:honest"]) == 0
    assert leakcheck.main([str(p), "--target", "no_such_column"]) == 2
