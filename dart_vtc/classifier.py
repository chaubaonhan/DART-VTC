"""TemporalClassifier: any temporal method with any model, as fit(X, y, time) and predict(X, time)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.utils.validation import check_is_fitted

from .core import MAX_FEATURES, MIN_DF, NGRAMS, REPLAY_FRAC, SEED, W_MAX, W_MIN, TrainingData
from .methods import DART
from .models import build_model
from .registry import get


def to_period(dates, freq="Y"):
    """Integer period of each date: freq "Y" (calendar year), "Q" (quarter) or "M" (month)."""
    p = pd.PeriodIndex(pd.to_datetime(np.asarray(dates)), freq=freq)
    return np.asarray(p.year if freq == "Y" else p.astype("int64"))


# ------------------------------------------------------------------ input checks (every message says what to fix)
def _no_missing(values, name):
    bad = np.flatnonzero(pd.isna(pd.Series(list(values), dtype=object)))
    if len(bad):
        raise ValueError(f"{name} has {len(bad)} missing value(s), first at position {bad[0]}: remove or fill them")


def check_texts(X):
    if isinstance(X, str):
        raise ValueError("X must be a list of texts, not one text: use [text]")
    _no_missing(X, "X")
    return list(X)


def check_time(time, n):
    t = np.asarray(time)
    if t.shape != (n,):
        raise ValueError(f"time must have one value per sample: expected {n}, got shape {t.shape}")
    if t.dtype.kind not in "iuf":
        raise ValueError("time must be numeric (e.g. the year); use to_period(dates, 'Y' | 'Q' | 'M') for dates")
    _no_missing(t, "time")
    return t


def check_labels(y, n):
    if len(y) != n:
        raise ValueError(f"X has {n} samples but y has {len(y)}")
    if n == 0:
        raise ValueError("the training data is empty")
    _no_missing(y, "y")
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError(f"y needs at least two classes, got only {y[0]!r}")
    return y


def make_vectorizer(features):
    if isinstance(features, str) and features == "tfidf":
        return TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAMS, min_df=MIN_DF, sublinear_tf=True)
    if isinstance(features, str):
        raise ValueError(f'features must be "tfidf", "passthrough" or a scikit-learn vectorizer, got {features!r}')
    return clone(features)


def build_method(method):
    method = get("method", method)() if isinstance(method, str) else method
    if not hasattr(method, "select"):
        raise ValueError(f"method must be a name or an object with select(data), got {method!r}")
    return method


class Fitted:
    """One method and one model, trained on `data`. Used by TemporalClassifier and by the benchmark."""

    def __init__(self, method, model, data, texts, year_range=None, year_scale=1.0, seed=SEED):
        self.method, self.model = build_method(method), build_model(model, seed)
        self.periods = data.periods if year_range is None else np.asarray(year_range)
        self.scale = year_scale
        if self.model.input == "text" and texts is None:
            raise ValueError("this model reads texts, so features cannot be \"passthrough\"")
        rows, weight = self.method.select(data)
        x = [texts[i] for i in rows] if self.model.input == "text" else data.x[rows]
        self.classes, y = np.unique(data.y[rows], return_inverse=True)
        self.model.fit(x, y, weight, self._year(data.time[rows]))

    def _year(self, time):
        if not self.method.year_feature:
            return None
        if time is None:
            raise ValueError("time is required: this method uses the period of each text")
        how = "linear" if self.method.year_feature is True else self.method.year_feature
        feature = how if callable(how) else get("time", how)
        return np.asarray(feature(np.asarray(time), self.periods), float).reshape(len(time), -1) * self.scale

    def predict(self, x, texts, time):
        return self.classes[self.model.predict(texts if self.model.input == "text" else x, self._year(time))]


class TemporalClassifier(ClassifierMixin, BaseEstimator):
    """Any method ("static", "recency", "dart", ...) with any model ("svm", "phobert", a scikit-learn classifier, ...).

    features    "tfidf"; a scikit-learn vectorizer; or "passthrough" if X is already a feature matrix
    year_range  (first, last) period for r = (t - first) / (last - first); None: the training periods, as in the paper
    year_scale  factor on the time feature (1 in the paper)
    """

    def __init__(self, method="dart", model="svm", features="tfidf", year_range=None, year_scale=1.0,
                 random_state=SEED):
        self.method = method
        self.model = model
        self.features = features
        self.year_range = year_range
        self.year_scale = year_scale
        self.random_state = random_state

    def _method(self):
        return self.method

    def _inputs(self, X):
        if self.vectorizer_ is None:
            return (X.tocsr() if issparse(X) else np.asarray(X)), None
        texts = check_texts(X)
        return self.vectorizer_.transform(texts).tocsr(), texts

    def fit(self, X, y, time):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        y, time, method = check_labels(y, n), check_time(time, n), build_method(self._method())
        if hasattr(method, "check"):
            method.check()
        build_model(self.model, self.random_state)                     # reports a wrong model before anything slow
        passthrough = isinstance(self.features, str) and self.features == "passthrough"
        self.vectorizer_ = None if passthrough else make_vectorizer(self.features).fit(check_texts(X))
        x, texts = self._inputs(X)
        self.data_ = TrainingData(x, y, time, seed=self.random_state)
        self.fitted_ = Fitted(method, self.model, self.data_, texts, self.year_range, self.year_scale,
                              self.random_state)
        self.classes_ = self.fitted_.classes
        return self

    def predict(self, X, time=None):
        check_is_fitted(self, "fitted_")
        x, texts = self._inputs(X)
        return self.fitted_.predict(x, texts, None if time is None else check_time(time, x.shape[0]))

    def score(self, X, y, time=None):
        """Accuracy; see scores() for macro-F1."""
        return accuracy_score(y, self.predict(X, time))


class DARTVTC(TemporalClassifier):
    """DART-VTC. DARTVTC() is the setting of the paper: TF-IDF + linear SVM + drift weights + replay + year feature.

    model        what DART trains, see models.py
    signals, weighting, replay, year_aware, w_min, w_max, replay_frac, replay_lambda   the parts, see methods.DART
    features, year_range, year_scale, random_state                                     see TemporalClassifier
    """

    def __init__(self, model="svm", signals=None, weighting=True, replay="prototype_boundary", year_aware=True,
                 w_min=W_MIN, w_max=W_MAX, replay_frac=REPLAY_FRAC, replay_lambda=None, features="tfidf",
                 year_range=None, year_scale=1.0, random_state=SEED):
        super().__init__("dart", model, features, year_range, year_scale, random_state)
        del self.method                                                 # always DART
        self.signals = signals
        self.weighting = weighting
        self.replay = replay
        self.year_aware = year_aware
        self.w_min = w_min
        self.w_max = w_max
        self.replay_frac = replay_frac
        self.replay_lambda = replay_lambda

    def _method(self):
        return DART(self.signals, self.weighting, self.replay, self.year_aware, self.w_min, self.w_max,
                    self.replay_frac, self.replay_lambda)

    def drift_table(self):
        """Drift signals, score and weight of each (period, label) of the training data."""
        from .core import drift_table
        check_is_fitted(self, "fitted_")
        return drift_table(self.data_, self.signals, self.w_min, self.w_max)


def dart_samples(X, y, time, random_state=SEED, **settings):
    """For your own training loop: rows to train on (replay included) and the weight of each.

    X: feature matrix used to measure drift. settings: arguments of methods.DART.
    """
    X = X.tocsr() if issparse(X) else np.asarray(X)
    n = X.shape[0]
    return DART(**settings).select(TrainingData(X, check_labels(y, n), check_time(time, n), seed=random_state))
