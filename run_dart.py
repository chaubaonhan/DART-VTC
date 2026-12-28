"""DART-VTC and its ablations on future years.

    python run_dart.py --data news.parquet --years 2023 2024 2025
"""
import argparse
import os

import pandas as pd

from dart_vtc import run_year

VARIANTS = {"w/o year-aware": dict(year_aware=False), "w/o replay": dict(replay=False),
            "w/o weighting": dict(weighting=False), "DART-VTC": {}}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="news.parquet")
    p.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    p.add_argument("--out", default="outputs/dart.csv")
    a = p.parse_args()
    df, rows = pd.read_parquet(a.data), []
    for name, kw in VARIANTS.items():
        for y in a.years:
            rows.append(dict(model=name, year=y, **run_year(df, y, **kw)))
            print(rows[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(a.out, index=False)
    t = r.pivot(index="model", columns="year", values="macro_f1").loc[list(VARIANTS)]
    print(t.assign(mean=t.mean(axis=1)).round(2).to_string())
