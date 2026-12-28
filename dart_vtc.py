"""DART-VTC with a TF-IDF + linear SVM classifier.

Input: a DataFrame with the columns `content` (word-segmented text), `label` and `year`.
For a target year, the model is trained on all earlier years and tested on the target year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

SEED = 42
MAX_FEATURES, MIN_DF, NGRAMS, SVM_C = 200_000, 2, (1, 2), 1.0
YEAR_SCALE = 5.0                          # scale of the normalized year feature
ALPHA, BETA, GAMMA = 0.3, 0.4, 0.3        # label shift, lexical drift, confusion
W_MIN, W_MAX = 0.7, 2.0                   # range of the sample weights
REPLAY_FRAC, REPLAY_WEIGHT = 0.10, 1.0    # replay size relative to the training set


def scores(y, pred):
    return dict(accuracy=100 * accuracy_score(y, pred), macro_f1=100 * f1_score(y, pred, average="macro"),
                weighted_f1=100 * f1_score(y, pred, average="weighted"))


def minmax(d):
    v = np.array(list(d.values()), float)
    if len(v) == 0 or v.max() - v.min() < 1e-12:
        return {k: 0.0 for k in d}
    return {k: float((x - v.min()) / (v.max() - v.min())) for k, x in d.items()}


# ------------------------------------------------------------------ drift scores (training years only)
def label_shift(df):
    """Change in the share of each label from one year to the next."""
    p = pd.crosstab(df.year, df.label, normalize="index")
    d = p.diff().abs().fillna(0.0)
    return minmax({(y, l): d.at[y, l] for y in d.index for l in d.columns})


def lexical_drift(df, x):
    """Cosine distance between the TF-IDF centroids of a label in consecutive years."""
    years, labels = sorted(df.year.unique()), sorted(df.label.unique())
    c = {}
    for y in years:
        for l in labels:
            i = np.where((df.year.values == y) & (df.label.values == l))[0]
            if len(i):
                c[y, l] = np.asarray(x[i].mean(axis=0)).reshape(1, -1)
    d = {}
    for k, y in enumerate(years):
        for l in labels:
            now, before = c.get((y, l)), c.get((years[k - 1], l)) if k else None
            d[y, l] = 0.0 if now is None or before is None else float(1 - cosine_similarity(now, before)[0, 0])
    return minmax(d)


def confusion(df, x):
    """1 - recall of each label when the last training year is predicted from the years before it."""
    years, labels = sorted(df.year.unique()), sorted(df.label.unique())
    if len(years) < 2:
        return {l: 0.0 for l in labels}
    old, new = (df.year < years[-1]).values, (df.year == years[-1]).values
    y = df.label.values
    pred = LinearSVC(C=SVM_C, max_iter=5000, random_state=SEED).fit(x[old], y[old]).predict(x[new])
    gold = y[new]
    return minmax({l: 1 - np.mean(pred[gold == l] == l) if (gold == l).any() else 0.0 for l in labels})


def drift_weights(df, x):
    """Function that maps (year, label) pairs to sample weights."""
    a, b, c = label_shift(df), lexical_drift(df, x), confusion(df, x)

    def weights(part):
        s = [ALPHA * a.get((y, l), 0.0) + BETA * b.get((y, l), 0.0) + GAMMA * c.get(l, 0.0)
             for y, l in zip(part.year, part.label)]
        return np.clip(1.0 + np.array(s, float), W_MIN, W_MAX)
    return weights


# ------------------------------------------------------------------ replay
def replay_buffer(df):
    """Random sample of the years before the last training year, balanced by year and label."""
    old = df[df.year < df.year.max()]
    n = min(int(len(df) * REPLAY_FRAC), len(old))
    if n == 0:
        return df.iloc[:0]
    groups = [g for _, g in old.groupby(["year", "label"])]
    quota = max(1, n // len(groups))
    r = pd.concat([g.sample(min(len(g), quota), random_state=SEED) for g in groups], ignore_index=True)
    return r.sample(n, random_state=SEED).reset_index(drop=True) if len(r) > n else r


# ------------------------------------------------------------------ training and evaluation
def run_year(df, target, year_aware=True, replay=True, weighting=True, max_features=MAX_FEATURES, min_df=MIN_DF):
    lo, hi = df.year.min(), df.year.max()
    train, test = df[df.year < target].reset_index(drop=True), df[df.year == target].reset_index(drop=True)
    vec = TfidfVectorizer(max_features=max_features, ngram_range=NGRAMS, min_df=min_df, sublinear_tf=True)
    x = vec.fit_transform(train.content)
    weights = drift_weights(train, x) if weighting else lambda part: np.ones(len(part))

    def features(part, z):
        if not year_aware:
            return z
        year = (part.year.values.astype(float) - lo) / max(1, hi - lo) * YEAR_SCALE
        return hstack([z, csr_matrix(year.reshape(-1, 1))], format="csr")

    full, w, z = train, weights(train), x
    if replay:
        r = replay_buffer(train)
        if len(r):
            full = pd.concat([train, r], ignore_index=True)
            w = np.concatenate([w, weights(r) * REPLAY_WEIGHT])
            z = vec.transform(full.content)
    clf = LinearSVC(C=SVM_C, max_iter=5000, random_state=SEED).fit(features(full, z), full.label, sample_weight=w)
    return scores(test.label, clf.predict(features(test, vec.transform(test.content))))
