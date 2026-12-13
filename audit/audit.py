"""Run main.py's pipeline and the honest one on data with a known answer.

    python audit/audit.py            # 5 seeds x 2 worlds x 7 configurations, writes audit/results.json
    python audit/audit.py --seeds 1  # quick check

World "noise": runs are independent of every feature, so any R^2 above ~0 is leakage.
World "signal": runs follow a known model; oracle_r2 is the best any honest model can do.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from pipelines import LEAKS, run  # noqa: E402
from probe import probe  # noqa: E402
from simulate import simulate  # noqa: E402

CONFIGS = {"main.py as written": LEAKS, "honest (no leaks)": ()}
CONFIGS.update({f"honest + {leak}": (leak,) for leak in LEAKS})
WORLDS = {"noise": 0.0, "signal": 1.0}


def job(args):
    world, seed, name = args
    df = simulate(n_matches=60, signal=WORLDS[world], seed=seed)
    r = run(df, CONFIGS[name])
    r.pop("features")
    return dict(world=world, seed=seed, config=name, **r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results.json"))
    a = ap.parse_args()

    jobs = [(w, s, c) for w in WORLDS for s in range(a.seeds) for c in CONFIGS]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = sorted(ex.map(job, jobs), key=lambda r: (r["world"], r["config"], r["seed"]))

    small = simulate(n_matches=8, seed=3)
    from pipelines import build_features
    probes = {name: {t: probe(lambda d: build_features(d, CONFIGS[name] if name != "honest (no leaks)" else ()), small, target=t, n_probes=10)
                     for t in ("runs", "player_out")}
              for name in ("main.py as written", "honest (no leaks)")}

    out = dict(seeds=a.seeds, n_matches=60, rows_per_dataset=60 * 240,
               model="LightGBM, main.py model_2 params", python=platform.python_version(),
               runs=rows, probe=probes)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)

    print(f"| config | world | hold-out R^2 | 'CV' R^2 | oracle R^2 |\n|---|---|---|---|---|")
    for w in WORLDS:
        for c in CONFIGS:
            rs = [r for r in rows if r["world"] == w and r["config"] == c]
            f = lambda k: f"{sum(r[k] for r in rs)/len(rs):.3f} ({min(r[k] for r in rs):.3f} to {max(r[k] for r in rs):.3f})"
            print(f"| {c} | {w} | {f('holdout_r2')} | {f('cv_r2')} | {f('oracle_r2')} |")
    print("probe:", json.dumps(probes))


if __name__ == "__main__":
    main()
