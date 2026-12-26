"""Does my model's score come from leakage? Point this at your data and your feature code.

    python leakcheck.py balls.csv --target "runs_off_bat + extras" --order match_id,innings,ball \\
        --features my_features:build --group match_id

`--features module:function` names your own feature code: a function that takes the raw frame (rows in
time order) and returns a feature frame with the same rows. Two tests then run on it:

  1. Change one answer, see what moves. The outcome of one row is changed and the features are rebuilt.
     A feature of that row, or of any earlier row, may not change: if it does, it is reading the answer
     or the future. No model, split or metric is involved, so it catches leaks a held-out score cannot.
  2. Shuffle the answers. The target is shuffled (within --group, so group-level structure stays), the
     features are rebuilt, and a quick model is trained on the earlier rows and scored on the later ones.
     With shuffled answers the honest score is about 0; anything clearly above means the pipeline leaks.

Without --features, the file is taken to be a finished feature table, and it is checked for columns that
give away the answer, names that suggest information from after the event, and duplicate rows.

Exit code 0: nothing found. 1: a leak was found. 2: the input could not be read.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AFTER_WORDS = re.compile(r"(^|_)(result|outcome|final|total|after|post|winner|won|lost|dismiss|wicket_type|"
                         r"player_out|out_|status|settled|closing|fulltime|ft_|label|target)($|_)", re.I)


# ---------- test 1: perturb one answer ----------
def probe(build, df: pd.DataFrame, target: str, n_probes: int = 12, seed: int = 0) -> dict:
    """{column: number of probes in which it moved at or before the changed row}."""
    rng = np.random.default_rng(seed)
    base = build(df).reset_index(drop=True)
    if len(base) != len(df):
        raise ValueError(f"The feature function returned {len(base)} rows for {len(df)}; it must keep one row per input row.")
    cols = [c for c in base.columns if c != target and pd.api.types.is_numeric_dtype(base[c])]
    values = np.sort(df[target].dropna().unique())
    hits: dict[str, int] = {}
    for i in rng.choice(np.arange(len(df) // 4, len(df)), size=min(n_probes, len(df) // 2), replace=False):
        d2 = df.copy()
        v = d2[target].iloc[i]
        # move the answer to a clearly different value that occurs in the data
        d2.iloc[i, d2.columns.get_loc(target)] = values[-1] if v != values[-1] else values[0]
        f2 = build(d2).reset_index(drop=True)
        a = base[cols].iloc[: i + 1].to_numpy(float)
        b = f2[cols].iloc[: i + 1].to_numpy(float)
        moved = ~np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12).all(axis=0)
        for c in np.asarray(cols)[moved]:
            hits[str(c)] = hits.get(str(c), 0) + 1
    return dict(sorted(hits.items(), key=lambda kv: -kv[1]))


# ---------- test 2: shuffled answers ----------
def _score(feat: pd.DataFrame, y: np.ndarray, split: float = 0.8) -> float:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    X = feat.select_dtypes("number").to_numpy(float)
    cut = int(len(y) * split)
    m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, random_state=0).fit(X[:cut], y[:cut])
    return float(r2_score(y[cut:], m.predict(X[cut:])))


def null_test(build, df: pd.DataFrame, target: str, group: str | None = None, reps: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    real = build(df).reset_index(drop=True)
    real_score = _score(real.drop(columns=[target], errors="ignore"), df[target].to_numpy(float))
    nulls = []
    for _ in range(reps):
        d2 = df.copy()
        if group:
            d2[target] = d2.groupby(group, sort=False)[target].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).to_numpy())
        else:
            d2[target] = rng.permutation(d2[target].to_numpy())
        f2 = build(d2).reset_index(drop=True)
        nulls.append(_score(f2.drop(columns=[target], errors="ignore"), d2[target].to_numpy(float)))
    return {"score_with_real_answers": real_score, "scores_with_shuffled_answers": nulls}


# ---------- a finished feature table ----------
def table_checks(df: pd.DataFrame, target: str) -> list[dict]:
    out, y = [], df[target]
    for c in df.columns:
        if c == target:
            continue
        x = df[c]
        if AFTER_WORDS.search(str(c)):
            out.append({"level": "warn", "column": c, "text": "the name suggests something known only after the event; check when it is recorded"})
        if x.nunique(dropna=True) <= 1:
            continue
        # does this column alone fix the answer?
        pure = df.groupby(c, dropna=True)[target].nunique()
        if len(pure) > 10 and (pure <= 1).mean() > 0.99 and x.nunique() < len(df) * 0.9:
            out.append({"level": "leak", "column": c, "text": "each value of this column goes with exactly one answer"})
        elif pd.api.types.is_numeric_dtype(x):
            r = np.corrcoef(x.fillna(x.median()).to_numpy(float), y.to_numpy(float))[0, 1]
            if abs(r) > 0.95:
                out.append({"level": "leak", "column": c, "text": f"correlation with the answer is {r:+.3f}"})
    dup = df.duplicated().mean()
    if dup > 0.01:
        out.append({"level": "warn", "column": None, "text": f"{dup:.1%} of rows are exact copies; in a random split they land on both sides"})
    return out


def _load_features(spec: str):
    mod, _, fn = spec.partition(":")
    if not fn:
        raise ValueError("--features must look like module:function")
    sys.path.insert(0, str(Path.cwd()))
    return getattr(importlib.import_module(mod), fn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--target", required=True, help="column name, or a formula such as \"runs_off_bat + extras\"")
    ap.add_argument("--order", help="comma-separated columns giving time order (rows are sorted by them)")
    ap.add_argument("--features", help="module:function that builds features from the raw frame")
    ap.add_argument("--group", help="column to shuffle within, e.g. match_id")
    ap.add_argument("--probes", type=int, default=12)
    ap.add_argument("--rows", type=int, default=0, help="use only the first N rows (after sorting), for speed")
    ap.add_argument("--json", help="also write the report here")
    a = ap.parse_args(argv)
    try:
        df = pd.read_csv(a.csv, low_memory=False)
        if a.target not in df.columns:
            try:  # a formula over columns, e.g. "runs_off_bat + extras"
                df["target"] = pd.to_numeric(df.eval(a.target), errors="coerce")
                print(f"Target is the formula {a.target!r}, stored as column 'target'. The probe changes 'target' only:\n"
                      f"if your feature code reads the columns it is made from, those reads are not tested.", file=sys.stderr)
                a.target = "target"
            except Exception:
                raise ValueError(f"No column named {a.target!r}, and it is not a formula over the columns. "
                                 f"Columns: {', '.join(map(str, df.columns[:20]))}") from None
        if not pd.api.types.is_numeric_dtype(df[a.target]):
            mapped = pd.to_numeric(df[a.target], errors="coerce")
            if mapped.notna().mean() < 0.9:
                raise ValueError(f"{a.target!r} is not numeric (e.g. {df[a.target].dropna().iloc[0]!r}). Encode it as numbers first.")
            df[a.target] = mapped
        if a.order:
            missing = [c for c in a.order.split(",") if c not in df.columns]
            if missing:
                raise ValueError(f"--order names unknown columns: {missing}")
            df = df.sort_values(a.order.split(","), kind="stable")
        df = df.dropna(subset=[a.target]).reset_index(drop=True)
        if a.rows:
            df = df.iloc[: a.rows].reset_index(drop=True)
        build = _load_features(a.features) if a.features else None
    except Exception as e:  # readable message, not a traceback
        print(f"leakcheck: {e}", file=sys.stderr)
        return 2

    report: dict = {"rows": len(df), "target": a.target}
    leak = False
    if build:
        moved = probe(build, df, a.target, n_probes=a.probes)
        report["columns_that_read_the_answer"] = moved
        nt = null_test(build, df, a.target, a.group)
        report.update(nt)
        null_max = max(nt["scores_with_shuffled_answers"])
        leak = bool(moved) or null_max > 0.02
        print(f"\n{len(df):,} rows, target {a.target!r}, features from {a.features}\n")
        print("1. Change one answer, see what moves")
        if moved:
            print(f"   LEAK: {len(moved)} column(s) changed at or before the changed row:")
            for c, k in list(moved.items())[:25]:
                print(f"     {c}  (in {k} of {a.probes} probes)")
        else:
            print(f"   ok: no feature of the changed row or earlier rows moved ({a.probes} probes)")
        print("\n2. Shuffle the answers and retrain (first 80% of rows train, last 20% test)")
        print(f"   R2 with the real answers:     {nt['score_with_real_answers']:+.3f}")
        print(f"   R2 with shuffled answers:     {', '.join(f'{s:+.3f}' for s in nt['scores_with_shuffled_answers'])}")
        print("   " + ("LEAK: the pipeline scores well on answers that carry no information" if null_max > 0.02
                      else "ok: with no information to find, the pipeline finds none"))
    else:
        found = table_checks(df, a.target)
        report["table_checks"] = found
        leak = any(f["level"] == "leak" for f in found)
        print(f"\n{len(df):,} rows, target {a.target!r}, finished feature table\n")
        for f in found:
            print(f"   {f['level'].upper():5} {f['column'] or '':30} {f['text']}")
        if not found:
            print("   nothing found")
        print("\n   A finished table can only be checked for obvious giveaways. Pass --features to test the code that"
              "\n   builds it: most real leaks (rolling windows, target encoding) only show up that way.")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=float))
    print("\nVerdict:", "LEAK FOUND" if leak else "no leak found by these tests (they cannot prove there is none)")
    return 1 if leak else 0


if __name__ == "__main__":
    sys.exit(main())
