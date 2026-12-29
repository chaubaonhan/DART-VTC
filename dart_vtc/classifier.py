"""The classifiers to use: `DARTVTC`, and `TemporalClassifier` for any other temporal method.

    texts, labels, periods
        -> check the input                                       check_texts, check_labels, check_time
        -> features (TF-IDF)                                     make_vectorizer
        -> rows and weights from the temporal method             methods.py
        -> train the model                                       models.py
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.utils.validation import check_is_fitted

from .core import MAX_FEATURES, MIN_DF, NGRAMS, REPLAY_FRAC, SEED, W_MAX, W_MIN, TrainingData, drift_table
from .methods import DART
from .models import build_model
from .registry import get


def to_period(dates, freq: str = "Y") -> np.ndarray:
    """Turn dates into whole numbers that can be used as `time`.

    Parameters
    ----------
    dates : sequence of dates or strings
        Anything that pandas can read as a date.
    freq : str
        "Y": the calendar year. "Q": quarters. "M": months. Quarters and months are counted from 1970.

    Returns
    -------
    array of int
        One period per date; consecutive periods differ by 1.

    Examples
    --------
    >>> from dart_vtc import to_period
    >>> to_period(["2024-01-05", "2025-03-01"]).tolist()
    [2024, 2025]
    >>> to_period(["2024-01-05", "2024-03-01"], "M").tolist()
    [648, 650]
    """
    periods = pd.PeriodIndex(pd.to_datetime(np.asarray(dates)), freq=freq)
    return np.asarray(periods.year if freq == "Y" else periods.astype("int64"))


# ------------------------------------------------------------------ input checks: every message says what to fix
def _no_missing(values, name: str) -> None:
    """Stop if a value is missing.

    Parameters
    ----------
    values : sequence
        Any values.
    name : str
        What to call them in the message.

    Raises
    ------
    ValueError
        With the number of missing values and the position of the first.
    """
    missing = np.flatnonzero(pd.isna(pd.Series(list(values), dtype=object)))
    if len(missing):
        raise ValueError(f"{name} has {len(missing)} missing value(s), first at position {missing[0]}: remove or fill them")


def check_texts(X) -> list:
    """Check the texts.

    Parameters
    ----------
    X : sequence of str
        List, array or pandas column.

    Returns
    -------
    list of str
        The same texts.

    Raises
    ------
    ValueError
        If X is a single text or has missing values.
    """
    if isinstance(X, str):
        raise ValueError("X must be a list of texts, not one text: use [text]")
    _no_missing(X, "X")
    return list(X)


def check_time(time, n: int) -> np.ndarray:
    """Check the periods.

    Parameters
    ----------
    time : sequence of numbers
        One period per text.
    n : int
        Number of texts.

    Returns
    -------
    array (n,)
        The same periods.

    Raises
    ------
    ValueError
        If the length is wrong, a value is missing, or the values are not numbers.
    """
    periods = np.asarray(time)
    if periods.shape != (n,):
        raise ValueError(f"time must have one value per sample: expected {n}, got shape {periods.shape}")
    if periods.dtype.kind not in "iuf":
        raise ValueError("time must be numeric (e.g. the year); use to_period(dates, 'Y' | 'Q' | 'M') for dates")
    _no_missing(periods, "time")
    return periods


def check_labels(y, n: int) -> np.ndarray:
    """Check the labels.

    Parameters
    ----------
    y : sequence
        One label per text, strings or numbers.
    n : int
        Number of texts.

    Returns
    -------
    array (n,)
        The same labels.

    Raises
    ------
    ValueError
        If the length is wrong, there are no texts, a label is missing, or there is only one class.
    """
    if len(y) != n:
        raise ValueError(f"X has {n} samples but y has {len(y)}")
    if n == 0:
        raise ValueError("the training data is empty")
    _no_missing(y, "y")
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError(f"y needs at least two classes, got only {y[0]!r}")
    return y


# ------------------------------------------------------------------ building blocks
def make_vectorizer(features):
    """Create the object that turns texts into features.

    Parameters
    ----------
    features : str or scikit-learn vectorizer
        "tfidf": words and word pairs, at most 200,000 terms, sublinear term frequency. Or your own vectorizer.

    Returns
    -------
    vectorizer
        New and untrained.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    if isinstance(features, str) and features == "tfidf":
        return TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=NGRAMS, min_df=MIN_DF, sublinear_tf=True)
    if isinstance(features, str):
        raise ValueError(f'features must be "tfidf", "passthrough" or a scikit-learn vectorizer, got {features!r}')
    return clone(features)


def build_method(method):
    """Turn what the user passed as `method` into a method object.

    Parameters
    ----------
    method : str or object
        A name from `available("method")`, or an object with `select(data)`.

    Returns
    -------
    object
        The method.

    Raises
    ------
    ValueError
        If the name is unknown or the object has no `select`.
    """
    method = get("method", method)() if isinstance(method, str) else method
    if not hasattr(method, "select"):
        raise ValueError(f"method must be a name or an object with select(data), got {method!r}")
    return method


class Fitted:
    """One temporal method and one model, trained together. The common part of the classifiers and the benchmark.

    Parameters
    ----------
    method : str or object
        See `build_method`.
    model : str or object
        See `build_model`.
    data : TrainingData
        The training data.
    texts : list of str or None
        The training texts, for models that read texts.
    year_range : (first, last), optional
        Periods for the time feature instead of the training periods.
    year_scale : float
        Factor on the time feature.
    seed : int
        Random seed.

    Attributes
    ----------
    classes : array
        The labels; the model works with their positions 0 .. k-1.

    Raises
    ------
    ValueError
        If the model reads texts but there are only features.
    """

    def __init__(self, method, model, data: TrainingData, texts: list | None, year_range=None, year_scale: float = 1.0,
                 seed: int = SEED):
        self.method = build_method(method)
        self.model = build_model(model, seed)
        self.periods = data.periods if year_range is None else np.asarray(year_range)
        self.scale = year_scale
        if self.model.input == "text" and texts is None:
            raise ValueError("this model reads texts, so features cannot be \"passthrough\"")
        rows, weight = self.method.select(data)
        x = [texts[i] for i in rows] if self.model.input == "text" else data.x[rows]
        self.classes, y = np.unique(data.y[rows], return_inverse=True)
        self.model.fit(x, y, weight, self._year(data.time[rows]))

    def _year(self, time) -> np.ndarray | None:
        """Compute the time feature that the method asks for.

        Parameters
        ----------
        time : array (n,) or None
            The period of each text.

        Returns
        -------
        array (n, columns) or None
            None if the method uses no time feature.

        Raises
        ------
        ValueError
            If the method needs the periods and they are missing.
        """
        if not self.method.year_feature:
            return None
        if time is None:
            raise ValueError("time is required: this method uses the period of each text")
        choice = "linear" if self.method.year_feature is True else self.method.year_feature
        feature = choice if callable(choice) else get("time", choice)
        return np.asarray(feature(np.asarray(time), self.periods), float).reshape(len(time), -1) * self.scale

    def predict(self, x, texts: list | None, time) -> np.ndarray:
        """Predict labels.

        Parameters
        ----------
        x : matrix (n, features)
            Features of the texts.
        texts : list of str or None
            The texts, for models that read texts.
        time : array (n,) or None
            The period of each text.

        Returns
        -------
        array (n,)
            The labels, as they were in the training data.
        """
        return self.classes[self.model.predict(texts if self.model.input == "text" else x, self._year(time))]


# ------------------------------------------------------------------ the classifiers to use
class TemporalClassifier(ClassifierMixin, BaseEstimator):
    """Any temporal method with any model, in the style of scikit-learn.

    Parameters
    ----------
    method : str or object
        A name from `available("method")`, or an object with `select(data)`.
    model : str or object
        A name from `available("model")`, a scikit-learn classifier, or your own model (see models.py).
    features : str or vectorizer
        "tfidf"; a scikit-learn vectorizer; or "passthrough" if X is already a matrix, e.g. of embeddings.
    year_range : (first, last), optional
        Periods for the time feature. Default: the training periods.
    year_scale : float
        Factor on the time feature; a larger one makes a linear model use it more.
    random_state : int
        Random seed.

    Attributes
    ----------
    classes_ : array
        The labels.
    data_ : TrainingData
        The training data as the method saw it.

    Examples
    --------
    >>> from dart_vtc import TemporalClassifier
    >>> texts = ["goal match team", "team wins match", "bank stock price", "stock price falls"] * 3
    >>> labels = ["sport", "sport", "money", "money"] * 3
    >>> years = [2020] * 4 + [2021] * 4 + [2022] * 4
    >>> model = TemporalClassifier(method="recency", model="nb").fit(texts, labels, years)
    >>> model.predict(["the team lost the match"]).tolist()
    ['sport']
    """

    def __init__(self, method: Any = "dart", model: Any = "svm", features: Any = "tfidf", year_range=None,
                 year_scale: float = 1.0, random_state: int = SEED):
        self.method = method
        self.model = model
        self.features = features
        self.year_range = year_range
        self.year_scale = year_scale
        self.random_state = random_state

    def _method(self):
        """The temporal method to use. `DARTVTC` overrides this to build DART from its own settings."""
        return self.method

    def _inputs(self, X) -> tuple:
        """Turn X into features.

        Parameters
        ----------
        X : list of str, or matrix with features="passthrough"
            The input of `fit` or `predict`.

        Returns
        -------
        x : matrix (n, features)
            The features.
        texts : list of str or None
            The texts; None with "passthrough".
        """
        if self.vectorizer_ is None:
            return (X.tocsr() if issparse(X) else np.asarray(X)), None
        texts = check_texts(X)
        return self.vectorizer_.transform(texts).tocsr(), texts

    def fit(self, X, y, time) -> "TemporalClassifier":
        """Train on past texts.

        Parameters
        ----------
        X : list of str, or matrix with features="passthrough"
            The training texts.
        y : sequence of length n
            Their labels.
        time : sequence of n numbers
            Their periods, e.g. the year; use `to_period` for dates. At least two periods are needed for DART.

        Returns
        -------
        self
            The trained classifier.

        Raises
        ------
        ValueError
            If something is wrong with the input or the settings; the message says what.
        """
        # 1. check everything before anything slow
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        y, time = check_labels(y, n), check_time(time, n)
        method = build_method(self._method())
        if hasattr(method, "check"):
            method.check()
        build_model(self.model, self.random_state)
        # 2. features
        passthrough = isinstance(self.features, str) and self.features == "passthrough"
        self.vectorizer_ = None if passthrough else make_vectorizer(self.features).fit(check_texts(X))
        x, texts = self._inputs(X)
        # 3. rows and weights, then the model
        self.data_ = TrainingData(x, y, time, seed=self.random_state)
        self.fitted_ = Fitted(method, self.model, self.data_, texts, self.year_range, self.year_scale,
                              self.random_state)
        self.classes_ = self.fitted_.classes
        return self

    def predict(self, X, time=None) -> np.ndarray:
        """Predict the labels of new texts.

        Parameters
        ----------
        X : list of str, or matrix with features="passthrough"
            The new texts.
        time : sequence of n numbers, optional
            Their periods. Required if the method has a time feature, as DART has by default.

        Returns
        -------
        array (n,)
            One label per text.
        """
        check_is_fitted(self, "fitted_")
        x, texts = self._inputs(X)
        return self.fitted_.predict(x, texts, None if time is None else check_time(time, x.shape[0]))

    def score(self, X, y, time=None) -> float:
        """Accuracy on labeled texts. See `scores` for macro-F1.

        Parameters
        ----------
        X, time
            As in `predict`.
        y : sequence of length n
            The true labels.

        Returns
        -------
        float
            Share of correct predictions, 0 to 1.
        """
        return accuracy_score(y, self.predict(X, time))


class DARTVTC(TemporalClassifier):
    """DART-VTC: a text classifier that adapts to change over time.

    `DARTVTC()` is the method of the paper: TF-IDF, linear SVM, drift-aware weights, replay buffer, time feature.
    Every parameter exchanges one part of it.

    Parameters
    ----------
    model : str or object
        What DART trains: a name from `available("model")`, a scikit-learn classifier, or your own model.
    signals : dict, optional
        Drift signals: {name: coefficient} or {name: (function, coefficient)}.
    weighting : bool or function
        True, False, or function(drift table) -> weights.
    replay : str, function or False
        Replay strategy: a name, function(data, size, seed) -> rows, or False.
    year_aware : bool, str or function
        Time feature: True ("linear"), False, a name, or function(time, periods).
    w_min, w_max : float
        Smallest and largest weight.
    replay_frac : float
        Size of the replay buffer as a share of the training data.
    replay_lambda : float, optional
        Weight of the replay loss, see `DART`.
    features, year_range, year_scale, random_state
        See `TemporalClassifier`.

    Examples
    --------
    >>> from dart_vtc import DARTVTC
    >>> texts = ["goal match team", "team wins match", "bank stock price", "stock price falls"] * 3
    >>> labels = ["sport", "sport", "money", "money"] * 3
    >>> years = [2020] * 4 + [2021] * 4 + [2022] * 4
    >>> model = DARTVTC().fit(texts, labels, time=years)
    >>> model.predict(["match goal", "bank price"], time=[2023, 2023]).tolist()
    ['sport', 'money']

    Exchange parts:

    >>> model = DARTVTC(model="nb", replay="random", year_aware=False)
    >>> model = DARTVTC(signals={"label_shift": 0.5, "confusion": 0.5}, weighting=lambda table: 1 + table.score ** 2)
    """

    def __init__(self, model: Any = "svm", signals: dict | None = None, weighting: bool | Callable = True,
                 replay: str | Callable | bool = "prototype_boundary", year_aware: bool | str | Callable = True,
                 w_min: float = W_MIN, w_max: float = W_MAX, replay_frac: float = REPLAY_FRAC,
                 replay_lambda: float | None = None, features: Any = "tfidf", year_range=None, year_scale: float = 1.0,
                 random_state: int = SEED):
        super().__init__("dart", model, features, year_range, year_scale, random_state)
        del self.method                                         # not a setting here: the method is always DART
        self.signals = signals
        self.weighting = weighting
        self.replay = replay
        self.year_aware = year_aware
        self.w_min = w_min
        self.w_max = w_max
        self.replay_frac = replay_frac
        self.replay_lambda = replay_lambda

    def _method(self) -> DART:
        """DART with the settings of this classifier."""
        return DART(self.signals, self.weighting, self.replay, self.year_aware, self.w_min, self.w_max,
                    self.replay_frac, self.replay_lambda)

    def drift_table(self) -> pd.DataFrame:
        """Show why a text got its weight.

        Returns
        -------
        pandas.DataFrame
            One row per (period, label) of the training data: samples, each signal, score and weight.
            A function passed as `weighting` starts from this table; its own weights are not shown.
        """
        check_is_fitted(self, "fitted_")
        return drift_table(self.data_, self.signals, self.w_min, self.w_max)


def dart_samples(X, y, time, random_state: int = SEED, **settings) -> tuple[np.ndarray, np.ndarray]:
    """DART for your own training loop: which rows to train on, and the weight of each.

    Parameters
    ----------
    X : matrix (n, features)
        Features to measure drift on, TF-IDF or embeddings. The model itself may use something else.
    y : sequence of length n
        Labels.
    time : sequence of n numbers
        Periods.
    random_state : int
        Random seed.
    **settings
        Parameters of `DART`, e.g. replay="random".

    Returns
    -------
    rows : array of int
        0 .. n-1, then the replayed rows.
    weights : array of float
        Multiply the loss of each row by it.

    Examples
    --------
    In PyTorch, train on texts[rows] with

        loss = (cross_entropy(scores, y, reduction="none") * weights).mean()
    """
    X = X.tocsr() if issparse(X) else np.asarray(X)
    n = X.shape[0]
    return DART(**settings).select(TrainingData(X, check_labels(y, n), check_time(time, n), seed=random_state))
