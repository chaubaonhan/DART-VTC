"""Compare temporal methods and models on future periods.

    python run_benchmark.py --data news.parquet --methods static recency twf cts dart --models svm logreg
    python run_benchmark.py --list
"""
import argparse
import os

import pandas as pd

from dart_vtc import available, benchmark

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", help="parquet file with the columns content, label and year")
    p.add_argument("--methods", nargs="+", default=["static", "window", "recency", "twf", "cts", "dart"])
    p.add_argument("--models", nargs="+", default=["svm"])
    p.add_argument("--targets", type=int, nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--random-split", action="store_true", help="also compute drop and recovery")
    p.add_argument("--out", default="outputs/benchmark.csv")
    p.add_argument("--list", action="store_true", help="show the available parts")
    a = p.parse_args()
    if a.list:
        for kind, names in available().items():
            print(f"{kind}: {', '.join(names)}")
        raise SystemExit
    if a.data is None:
        p.error("give --data")
    df = pd.read_parquet(a.data)
    r = benchmark(df, a.methods, a.models, a.targets, seeds=a.seeds, random_split=a.random_split)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    r.scores.to_csv(a.out, index=False)
    print("\n" + r.table().round(2).to_string())
    print("\n95% interval of the difference to the static classifier\n" + r.compare("all").round(2).to_string(index=False))
