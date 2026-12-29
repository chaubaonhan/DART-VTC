"""The core of DART: drift signals -> drift score of each (period, label) -> sample weights, and the replay buffer.

This file follows Sections 3.2 to 3.5 of the paper. It never sees the test period.

A drift signal is a function     signal(data) -> {(period, label): score}      any scale; min-max is applied later
A replay strategy is a function  replay(data, size, seed) -> row numbers       rows of the training data to show again
A time feature is a function     feature(time, periods) -> numbers             one row per text; periods: the training ones
`data` is the TrainingData below.
"""
from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from .registry import get, register

SEED = 42
MAX_FEATURES, MIN_DF, NGRAMS, SVM_C = 200_000, 2, (1, 2), 1.0
# The paper names these settings but does not give their values; these are the values of the released code.
SIGNALS = {"label_shift": 0.3, "lexical_jsd": 0.4, "confusion": 0.3}     # alpha, beta, gamma
W_MIN, W_MAX, REPLAY_FRAC = 0.7, 2.0, 0.10


class TrainingData:
    """What a signal, a replay strategy or a method may use.

    x        feature matrix of the training texts, one row per text (TF-IDF, or your own features)
    y, time  label and numeric period of each row
    target   first period after the training data, the one the model is trained for
    """

    def __init__(self, x, y, time, target=None, seed=SEED):
        self.x = x.tocsr() if issparse(x) else np.asarray(x)
        self.y, self.time, self.seed = np.asarray(y), np.asarray(time), seed
        self.periods, self.labels = np.unique(self.time), np.unique(self.y)
        self.target = self.periods[-1] + 1 if target is None else target

    def __len__(self):
        return len(self.y)

    @cached_property
    def groups(self):
        """{(period, label): rows}, only the pairs that occur."""
        d = pd.DataFrame(dict(t=self.time, l=self.y))
        return {k: np.sort(v) for k, v in d.groupby(["t", "l"]).indices.items()}

    @cached_property
    def preliminary(self):
        """Preliminary classifier, trained without the last period: (recall of each label in it, margin of each row).

        margin = score of the true label minus the best other score.
        """
        last = self.time == self.periods[-1]
        old, gold = ~last, self.y[last]
        seen = np.unique(self.y[old])
        if len(seen) == 0:
            return {l: 1.0 for l in self.labels}, np.zeros(len(self))
        if len(seen) == 1:                                   # an SVM needs two labels
            s = np.zeros((len(self), 1))
        else:
            clf = LinearSVC(C=SVM_C, max_iter=5000, random_state=SEED).fit(self.x[old], self.y[old])
            s = clf.decision_function(self.x)
            s = np.column_stack([-s, s]) if s.ndim == 1 else s
        pred = seen[s.argmax(axis=1)][last]
        recall = {l: float(np.mean(pred[gold == l] == l)) if (gold == l).any() else 1.0 for l in self.labels}
        col, known = np.searchsorted(seen, self.y).clip(max=len(seen) - 1), np.isin(self.y, seen)
        rows = np.arange(len(self))
        true = np.where(known, s[rows, col], s.min(axis=1))
        others = s.copy()
        others[rows[known], col[known]] = -np.inf
        best = others.max(axis=1)
        return recall, np.where(np.isfinite(best), true - best, 0.0)


# ------------------------------------------------------------------ drift signals (Section 3.2)
def _between_periods(data, profile, distance):
    """distance(profile of a label now, profile in the previous period); 0 where there is nothing to compare."""
    p = {k: profile(data.x[rows]) for k, rows in data.groups.items()}
    before = dict(zip(data.periods[1:], data.periods[:-1]))
    return {(t, l): distance(p[t, l], p[before[t], l]) if t in before and (t, l) in p and (before[t], l) in p else 0.0
            for t in data.periods for l in data.labels}


@register("signal", "label_shift")
def label_shift(data):
    """|p_t(y) - p_{t-1}(y)|: change in the share of a label."""
    d = pd.crosstab(data.time, data.y, normalize="index").diff().abs().fillna(0.0)
    return {(t, l): d.at[t, l] for t in d.index for l in d.columns}


@register("signal", "lexical_jsd")
def lexical_jsd(data):
    """Jensen-Shannon divergence between the TF-IDF term distributions of a label in consecutive periods."""
    if (data.x.data if issparse(data.x) else data.x).min(initial=0) < 0:
        raise ValueError('lexical_jsd needs non-negative features such as TF-IDF; for embeddings use "lexical_cosine"')

    def distribution(rows):
        v = np.asarray(rows.sum(axis=0), float).ravel()
        return v / max(v.sum(), 1e-12)

    def jsd(p, q):
        m = (p + q) / 2
        kl = lambda a: float(np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0])))
        return max(0.0, (kl(p) + kl(q)) / 2)
    return _between_periods(data, distribution, jsd)


@register("signal", "lexical_cosine")
def lexical_cosine(data):
    """Cosine distance between the centroids of a label in consecutive periods; also for embeddings (first public code)."""
    unit = lambda rows: normalize(np.asarray(rows.mean(axis=0)).reshape(1, -1)).ravel()
    return _between_periods(data, unit, lambda a, b: float(1 - a @ b))


@register("signal", "confusion")
def confusion(data):
    """1 - recall of a label in the most recent training period, predicted from the periods before it."""
    recall, _ = data.preliminary
    return {(t, l): 1 - recall[l] for t in data.periods for l in data.labels}


def _minmax(d):
    v = np.array(list(d.values()), float)
    span = v.max() - v.min()
    return {k: float((x - v.min()) / span) if span > 1e-12 else 0.0 for k, x in d.items()}


def drift_table(data, signals=None, w_min=W_MIN, w_max=W_MAX):
    """One row per (period, label): samples, each normalized signal, drift score, and weight = clip(1 + score).

    signals: {name: coefficient}, or {name: (function, coefficient)} for a function that is not registered.
    """
    t = pd.DataFrame({"samples": {k: len(v) for k, v in data.groups.items()}})
    t.index = pd.MultiIndex.from_tuples(t.index, names=["period", "label"])
    score = 0.0
    for name, how in (SIGNALS if signals is None else signals).items():
        function, coefficient = how if isinstance(how, tuple) else (get("signal", name), how)
        s = _minmax({**{k: 0.0 for k in data.groups}, **function(data)})
        t[name] = [s[k] for k in t.index]
        score = score + coefficient * t[name]
    t["score"] = score
    t["weight"] = np.clip(1.0 + t["score"], w_min, w_max)
    return t


# ------------------------------------------------------------------ time feature (Section 3.3)
@register("time", "linear")
def linear(time, periods):
    """r = (t - first) / (last - first), as in the paper; a future period gives r > 1."""
    return (np.asarray(time, float) - periods[0]) / max(1, periods[-1] - periods[0])


@register("time", "clip")
def clip(time, periods):
    """The same, but a future period counts as the last training period: nothing is extrapolated."""
    return np.minimum(linear(time, periods), 1.0)


@register("time", "onehot")
def onehot(time, periods):
    """One column per training period; a future period counts as the last one."""
    nearest = np.searchsorted(periods, np.clip(time, periods[0], periods[-1]), side="right") - 1
    return np.eye(len(periods))[nearest]


# ------------------------------------------------------------------ replay (Section 3.4)
def _balanced(data, groups, size):
    """The same number of rows from each (period, label)."""
    return max(1, size // max(1, len(groups)))


@register("replay", "prototype_boundary")
def prototype_boundary(data, size, seed):
    """For each (period, label): half prototypes (closest to the centroid), half boundary examples (smallest |margin|)."""
    quota, rows = _balanced(data, data.groups, size), []
    x, margin = normalize(data.x), np.abs(data.preliminary[1])
    for g in data.groups.values():
        centroid = np.asarray(x[g].mean(axis=0)).ravel()
        near = g[np.argsort(-np.asarray(x[g] @ centroid).ravel(), kind="stable")][:quota - quota // 2]
        rest = g[~np.isin(g, near)]
        rows += [near, rest[np.argsort(margin[rest], kind="stable")][:quota // 2]]
    return np.concatenate(rows)[:size]


@register("replay", "random")
def random_balanced(data, size, seed):
    """Random rows of the periods before the last one, balanced by period and label (first public code)."""
    d = pd.DataFrame(dict(year=data.time, label=data.y))
    old = d[d.year < d.year.max()]
    size = min(size, len(old))
    if size == 0:
        return np.array([], int)
    groups = [g for _, g in old.groupby(["year", "label"])]
    r = pd.concat([g.sample(min(len(g), _balanced(data, groups, size)), random_state=seed) for g in groups])
    return (r.sample(size, random_state=seed) if len(r) > size else r).index.to_numpy()
