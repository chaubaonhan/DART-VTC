"""Clean and segment the articles.

    python prepare_data.py --input articles.parquet --stopwords vietnamese-stopwords.txt --output news.parquet

Input columns: text, label, date (any format that contains the four-digit year).
Output columns: content, label, year.
"""
import argparse
import re
from multiprocessing import Pool, cpu_count

import pandas as pd


def clean(text, stop):
    text = re.sub(r"[^\w\s]", " ", str(text).lower())
    text = re.sub(r"\d+", " ", text)
    return " ".join(w for w in text.split() if w not in stop)


def segment(text):
    from underthesea import word_tokenize
    return word_tokenize(text, format="text") if text else ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--stopwords", required=True, help="one stop word per line")
    p.add_argument("--output", default="news.parquet")
    p.add_argument("--years", type=int, nargs=2, default=[2019, 2025])
    a = p.parse_args()
    stop = set(open(a.stopwords, encoding="utf-8").read().splitlines())
    df = pd.read_parquet(a.input)
    df["year"] = df["date"].astype(str).str.extract(r"(\d{4})", expand=False).astype(int)
    df = df[df.year.between(*a.years)].reset_index(drop=True)
    text = [clean(t, stop) for t in df["text"]]
    with Pool(max(1, cpu_count() - 1)) as pool:
        df["content"] = pool.map(segment, text, chunksize=200)
    df = df[df.content.str.count(r"\s+") + 1 >= 50]
    df[["content", "label", "year"]].reset_index(drop=True).to_parquet(a.output, index=False)
    print(df.year.value_counts().sort_index().to_string())
