"""Temporal methods: which training rows a model sees, and with what weight. They work with every model.

A method is a class with
    select(data) -> rows, weights     `data` is core.TrainingData; a row may appear more than once
    year_feature                      False, True ("linear"), or the name or function of a time feature (core.py)

`dart` is the method of the paper. The others are for comparison. `twf` and `cts` are our own implementations of
published ideas, adapted to training on the past and testing on the next period: they are not the authors' code.
A system that does not fit this form (its own network or training loop) can go into benchmark(systems={...}).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator

from .core import REPLAY_FRAC, W_MAX, W_MIN, drift_table
from .registry import get, register


class Method(BaseEstimator):
    year_feature = False

    def select(self, data):
        raise NotImplementedError


@register("method", "dart")
class DART(Method):
    """Drift-aware weights + replay buffer + year feature.

    signals      {name: coefficient}; None: the three signals of the paper
    weighting    True, False, or a function(drift table) -> one weight per row of the table
    replay       name or function(data, size, seed) -> rows; False: no replay
    year_aware   True (the feature of the paper), False, "clip", "onehot", or a function(time, periods)
    replay_frac  size of the replay buffer, relative to the training data
    replay_lambda  weight of the replay loss, L = L_cls + lambda * L_replay (each a mean over its own rows);
                 None: |replay| / |training data|, so that a replayed text counts as much as a training text
    """

    def __init__(self, signals=None, weighting=True, replay="prototype_boundary", year_aware=True, w_min=W_MIN,
                 w_max=W_MAX, replay_frac=REPLAY_FRAC, replay_lambda=None):
        self.signals = signals
        self.weighting = weighting
        self.replay = replay
        self.year_aware = year_aware
        self.w_min = w_min
        self.w_max = w_max
        self.replay_frac = replay_frac
        self.replay_lambda = replay_lambda

    @property
    def year_feature(self):
        return self.year_aware

    def check(self):
        if not 0 < self.w_min <= self.w_max:
            raise ValueError(f"expected 0 < w_min <= w_max, got w_min={self.w_min}, w_max={self.w_max}")
        if not 0 <= self.replay_frac <= 1:
            raise ValueError(f"replay_frac is a share of the training data, between 0 and 1, got {self.replay_frac}")

    def select(self, data):
        self.check()
        n, w = len(data), np.ones(len(data))
        if len(data.periods) < 2:
            warnings.warn("only one time period in the training data: no drift weights and no replay")
            return np.arange(n), w
        if self.weighting:
            t = drift_table(data, self.signals, self.w_min, self.w_max)
            weight = np.asarray(self.weighting(t), float) if callable(self.weighting) else t["weight"].to_numpy()
            for key, v in zip(t.index, weight):
                w[data.groups[key]] = v
        size = int(n * self.replay_frac)
        if not self.replay or size == 0:
            return np.arange(n), w
        replay = self.replay if callable(self.replay) else get("replay", self.replay)
        r = np.asarray(replay(data, size, data.seed), int)
        scale = 1.0 if self.replay_lambda is None or len(r) == 0 else self.replay_lambda * n / len(r)
        return np.concatenate([np.arange(n), r]), np.concatenate([w, w[r] * scale])


@register("method", "static")
class Static(Method):
    """No adaptation: all training rows, equal weights."""

    def select(self, data):
        return np.arange(len(data)), np.ones(len(data))


@register("method", "year")
class YearFeature(Static):
    """No adaptation except that the model receives the period of each text."""

    def __init__(self, year_feature=True):
        self.year_feature = year_feature


@register("method", "window")
class Window(Method):
    """Only the most recent periods."""

    def __init__(self, size=2):
        self.size = size

    def select(self, data):
        rows = np.flatnonzero(np.isin(data.time, data.periods[-self.size:]))
        return rows, np.ones(len(rows))


@register("method", "recency")
class Recency(Method):
    """All rows; the weight halves every `half_life` periods into the past."""

    def __init__(self, half_life=2.0):
        self.half_life = half_life

    def select(self, data):
        w = 0.5 ** ((data.periods[-1] - data.time) / self.half_life)
        return np.arange(len(data)), w / w.mean()


@register("method", "replay")
class ReplayOnly(DART):
    """Replay alone: a random buffer, balanced by period and label, without drift weights and year feature."""

    def __init__(self, replay="random", replay_frac=REPLAY_FRAC):
        super().__init__(weighting=False, replay=replay, year_aware=False, replay_frac=replay_frac)


@register("method", "twf")
class TemporalWeighting(Method):
    """Weight by distance in time to the target, after the temporal weighting function of Salles et al. (2010).

    The weight for distance d is the share of terms whose dominant label (more than `dominance` of the texts with the
    term) is still the same d periods earlier, averaged over the training periods.
    """

    def __init__(self, dominance=0.5, min_count=10):
        self.dominance = dominance
        self.min_count = min_count

    def curve(self, data):
        if not issparse(data.x):
            raise ValueError("twf counts terms, so it needs TF-IDF features, not embeddings")
        used, stable = (data.x > 0).tocsr(), {}
        for t in data.periods:
            df = np.array([np.asarray(used[data.groups[t, l]].sum(axis=0)).ravel() if (t, l) in data.groups
                           else np.zeros(data.x.shape[1]) for l in data.labels])
            total = df.sum(axis=0)
            stable[t] = (df > self.dominance * np.maximum(total, 1)) & (total >= self.min_count)
        kept = {0: [1.0]}
        for i, t in enumerate(data.periods):
            alive = stable[t]
            start = alive.sum()
            for before in data.periods[:i][::-1]:
                alive = alive & stable[before]
                if start:
                    kept.setdefault(t - before, []).append(alive.sum() / start)
        d = np.array(sorted(kept), float)
        return d, np.array([np.mean(kept[k]) for k in sorted(kept)])

    def select(self, data):
        d, w = self.curve(data)
        w = np.interp(data.target - data.time, d, w)           # beyond the longest known distance: the last value
        return np.arange(len(data)), w / max(w.mean(), 1e-12)


@register("method", "cts")
class CascadedOversampling(Method):
    """Fill (period, label) pairs that have few texts with copies from the neighboring periods.

    After the cascaded temporal smoothing of Salles et al.: copies move step by step from the nearest earlier and later
    periods. `threshold`: texts that each pair should have; None: the median over the pairs (the authors tune it).
    """

    def __init__(self, threshold=None):
        self.threshold = threshold

    def select(self, data):
        rng = np.random.default_rng(data.seed)
        m = self.threshold or int(np.median([len(g) for g in data.groups.values()]))
        added = []
        for l in data.labels:
            own = [data.groups.get((t, l), np.array([], int)) for t in data.periods]
            new = []
            for order in (range(len(own)), reversed(range(len(own)))):      # forward, then backward
                copies, source = {}, np.array([], int)
                for i in order:
                    need = max(0, m - len(own[i]))
                    copies[i] = rng.choice(source, need) if need and len(source) else np.array([], int)
                    source = np.concatenate([own[i], copies[i]])
                new.append(copies)
            for i in range(len(own)):
                need, (f, b) = max(0, m - len(own[i])), (new[0][i], new[1][i])
                take = need if not len(b) else 0 if not len(f) else need // 2
                added += [f[:take], b[:need - take]]
        rows = np.concatenate([np.arange(len(data)), *added]).astype(int)
        return rows, np.ones(len(rows))
