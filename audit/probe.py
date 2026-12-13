"""Model-free leakage probe: change one ball's outcome, see which features move.

A feature for ball i may only depend on balls before i. So if we change
`runs` on ball i (and only that), every feature of ball i must stay the same,
and so must every feature of every earlier ball. Any column that moves is
reading the future or the answer. No model, no metric, no data split needed,
which is why it catches leaks a held-out score cannot (the score is computed
on the same leaky features).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def probe(build, df: pd.DataFrame, target: str = "runs", n_probes: int = 20,
          seed: int = 0, ignore=("runs", "player_out", "expected_runs")) -> dict:
    """`build(df) -> feature frame` (same row order). Returns {column: hits} for leaking columns."""
    rng = np.random.default_rng(seed)
    base = build(df)
    cols = [c for c in base.columns if c not in ignore]
    hits: dict[str, int] = {}
    # probe rows from the middle of the frame so there are earlier rows to check
    for i in rng.choice(np.arange(len(df) // 4, len(df)), size=n_probes, replace=False):
        d2 = df.copy()
        v = d2[target].iloc[i]
        # binary outcome (wicket): flip it; runs: e.g. a dot ball becomes a four
        d2.loc[d2.index[i], target] = (1 - v) if set(df[target].unique()) <= {0, 1} else v + 4
        f2 = build(d2)
        past_and_now = slice(0, i + 1)
        a = base[cols].iloc[past_and_now].to_numpy(float)
        b = f2[cols].iloc[past_and_now].to_numpy(float)
        moved = ~np.isclose(a, b, equal_nan=True).all(axis=0)
        for c in np.asarray(cols)[moved]:
            hits[str(c)] = hits.get(str(c), 0) + 1
    return dict(sorted(hits.items(), key=lambda kv: -kv[1]))
