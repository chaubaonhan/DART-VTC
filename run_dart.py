"""Experiment of the paper: DART-VTC and its ablations on future years.

    python run_dart.py --data news.parquet --years 2023 2024 2025

--as-released uses the parts of the first public code instead of those described in the paper: cosine distance for lexical
drift, random replay, and the year normalized over the whole dataset and multiplied by 5.
"""
import argparse
import os

import pandas as pd

from dart_vtc import DART, benchmark

RELEASED = dict(signals={"label_shift": 0.3, "lexical_cosine": 0.4, "confusion": 0.3}, replay="random")


def variants(**parts):
    return {"static": "static", "w/o year-aware": DART(**{**parts, "year_aware": False}),
            "w/o replay": DART(**{**parts, "replay": False}), "w/o weighting": DART(**{**parts, "weighting": False}),
            "DART-VTC": DART(**parts)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="news.parquet")
    p.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    p.add_argument("--random-split", action="store_true", help="also compute drop and recovery (one more training run)")
    p.add_argument("--as-released", action="store_true")
    p.add_argument("--out", default="outputs/dart.csv")
    a = p.parse_args()
    df = pd.read_parquet(a.data)
    old = dict(year_scale=5.0, year_range=(df.year.min(), df.year.max())) if a.as_released else {}
    r = benchmark(df, variants(**(RELEASED if a.as_released else {})), "svm", a.years, random_split=a.random_split, **old)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    r.scores.to_csv(a.out, index=False)
    print("\n" + r.table().round(2).to_string())
    print("\n95% interval of the difference to the static classifier\n" + r.compare("all").round(2).to_string(index=False))
