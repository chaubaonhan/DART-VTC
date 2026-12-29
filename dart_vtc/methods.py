"""Temporal methods: which training texts a model gets, and how much each one counts.

A method does not know the model, so every method works with every model. `dart` is DART-VTC; the others are there to
compare with. To write your own, inherit from `Method`:

    @register("method", "my_method")
    class MyMethod(Method):
        year_feature = False                        # True: the model also gets the period of each text
        def select(self, data):                     # data: TrainingData
            rows = ...                              # row numbers; a row may appear more than once
            weights = ...                           # one number per entry of rows
            return rows, weights

`twf` and `cts` are our own implementations of published ideas, adapted to training on the past and predicting the next
period. They are not the authors' code.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator

from .core import REPLAY_FRAC, W_MAX, W_MIN, TrainingData, drift_table
from .registry import get, register


class Method(BaseEstimator):
    """Base class of all temporal methods.

    Attributes
    ----------
    year_feature : bool, str or function
        What the model is told about time. False: nothing. True: the "linear" time feature. A name from
        `available("time")`, or a function(time, periods).
    """
    year_feature = False

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """Choose the training rows and their weights. Every method must define this.

        Parameters
        ----------
        data : TrainingData
            The training data.

        Returns
        -------
        rows : array of int
            Row numbers of `data`; a row that appears twice is seen twice.
        weights : array of float
            How much each entry of `rows` counts in the loss. 1 is normal.
        """
        raise NotImplementedError


@register("method", "dart")
class DART(Method):
    """DART: drift-aware weights + replay buffer + time feature.

    1. every (period, label) gets a drift score and from it a weight            -> core.drift_table
    2. a replay buffer of old texts is added to the training data               -> core.prototype_boundary
    3. the model also receives the period of each text                          -> core.linear

    Each of the three parts can be switched off or replaced.

    Parameters
    ----------
    signals : dict, optional
        {name: coefficient} or {name: (function, coefficient)}, see `drift_table`. Default: the three signals of DART.
    weighting : bool or function
        True: weight = 1 + drift score. False: all weights 1.
        function(drift table) -> one weight per row of the table.
    replay : str, function or False
        A name from `available("replay")`, a function(data, size, seed) -> row numbers, or False for no replay.
    year_aware : bool, str or function
        True: the "linear" time feature. False: none. Also "clip", "onehot" or a function(time, periods).
    w_min, w_max : float
        Smallest and largest weight.
    replay_frac : float
        Size of the replay buffer as a share of the training data, 0 to 1.
    replay_lambda : float, optional
        Weight of the replay loss in L = L_cls + lambda * L_replay, where each loss is a mean over its own texts.
        Default: a replayed text counts as much as a training text.

    Examples
    --------
    >>> import numpy as np
    >>> from dart_vtc import DART, TrainingData
    >>> data = TrainingData(np.eye(8), list("abababab"), [2020] * 4 + [2021] * 4)
    >>> rows, weights = DART(replay="random", replay_frac=0.25).select(data)
    >>> len(rows), len(weights)                      # 8 texts and 2 replayed ones
    (10, 10)
    """

    def __init__(self, signals: dict | None = None, weighting: bool | Callable = True,
                 replay: str | Callable | bool = "prototype_boundary", year_aware: bool | str | Callable = True,
                 w_min: float = W_MIN, w_max: float = W_MAX, replay_frac: float = REPLAY_FRAC,
                 replay_lambda: float | None = None):
        self.signals = signals
        self.weighting = weighting
        self.replay = replay
        self.year_aware = year_aware
        self.w_min = w_min
        self.w_max = w_max
        self.replay_frac = replay_frac
        self.replay_lambda = replay_lambda

    @property
    def year_feature(self) -> bool | str | Callable:
        """The time feature, under the name that every method uses. The same as `year_aware`."""
        return self.year_aware

    def check(self) -> None:
        """Check the settings before anything slow.

        Raises
        ------
        ValueError
            If the weights or the size of the buffer make no sense; the message says what is expected.
        """
        if not 0 < self.w_min <= self.w_max:
            raise ValueError(f"expected 0 < w_min <= w_max, got w_min={self.w_min}, w_max={self.w_max}")
        if not 0 <= self.replay_frac <= 1:
            raise ValueError(f"replay_frac is a share of the training data, between 0 and 1, got {self.replay_frac}")

    def _weights(self, data: TrainingData) -> np.ndarray:
        """Step 1: the drift-aware weight of each training text.

        Parameters
        ----------
        data : TrainingData
            The training data.

        Returns
        -------
        array (n,)
            One weight per text; texts of the same period and label have the same weight.
        """
        weights = np.ones(len(data))
        if self.weighting:
            table = drift_table(data, self.signals, self.w_min, self.w_max)
            of_group = np.asarray(self.weighting(table), float) if callable(self.weighting) else table["weight"].to_numpy()
            for pair, weight in zip(table.index, of_group):
                weights[data.groups[pair]] = weight
        return weights

    def _buffer(self, data: TrainingData) -> np.ndarray:
        """Step 2: the replay buffer.

        Parameters
        ----------
        data : TrainingData
            The training data.

        Returns
        -------
        array of int
            Row numbers of the texts to show again; empty without replay.
        """
        size = int(len(data) * self.replay_frac)
        if not self.replay or size == 0:
            return np.array([], int)
        strategy = self.replay if callable(self.replay) else get("replay", self.replay)
        return np.asarray(strategy(data, size, data.seed), int)

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """All training texts with their weights, followed by the replay buffer.

        Parameters
        ----------
        data : TrainingData
            The training data. With a single period there is no drift: all weights are 1 and nothing is replayed.

        Returns
        -------
        rows : array of int
            0, 1, ..., n-1, then the replayed rows.
        weights : array of float
            The weight of each entry. A replayed text has the weight of its period and label, times the factor that
            `replay_lambda` asks for.
        """
        self.check()
        everything = np.arange(len(data))
        if len(data.periods) < 2:
            warnings.warn("only one time period in the training data: no drift weights and no replay")
            return everything, np.ones(len(data))
        weights = self._weights(data)
        buffer = self._buffer(data)
        factor = 1.0
        if self.replay_lambda is not None and len(buffer):      # turns the two means into weights per text
            factor = self.replay_lambda * len(data) / len(buffer)
        return np.concatenate([everything, buffer]), np.concatenate([weights, weights[buffer] * factor])


# ------------------------------------------------------------------ methods to compare with
@register("method", "static")
class Static(Method):
    """No adaptation: all past texts, equal weights. Every temporal method should beat this one."""

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """All rows with weight 1.

        Parameters
        ----------
        data : TrainingData
            The training data.

        Returns
        -------
        rows, weights : arrays (n,)
            0, 1, ..., n-1 and ones.
        """
        return np.arange(len(data)), np.ones(len(data))


@register("method", "year")
class YearFeature(Static):
    """Like "static", but the model also receives the period of each text. Shows what the time feature does alone.

    Parameters
    ----------
    year_feature : bool, str or function
        See `Method`.
    """

    def __init__(self, year_feature: bool | str | Callable = True):
        self.year_feature = year_feature


@register("method", "window")
class Window(Method):
    """Forget the distant past: train on the most recent periods only.

    Parameters
    ----------
    size : int
        Number of periods to keep.
    """

    def __init__(self, size: int = 2):
        self.size = size

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """The rows of the last `size` periods with weight 1.

        Parameters
        ----------
        data : TrainingData
            The training data.

        Returns
        -------
        rows, weights : arrays
            The recent rows and ones. A label without recent texts cannot be predicted.
        """
        rows = np.flatnonzero(np.isin(data.time, data.periods[-self.size:]))
        return rows, np.ones(len(rows))


@register("method", "recency")
class Recency(Method):
    """The older a text, the less it counts: its weight halves every `half_life` periods.

    weight = 0.5 ^ (age / half_life), divided by the mean weight

    Parameters
    ----------
    half_life : float
        Number of periods after which a text counts half.
    """

    def __init__(self, half_life: float = 2.0):
        self.half_life = half_life

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """All rows, weighted by age.

        Parameters
        ----------
        data : TrainingData
            Uses `time`.

        Returns
        -------
        rows, weights : arrays (n,)
            All rows; weights with mean 1, highest in the last training period.
        """
        age = data.periods[-1] - data.time
        weights = 0.5 ** (age / self.half_life)
        return np.arange(len(data)), weights / weights.mean()


@register("method", "replay")
class ReplayOnly(DART):
    """Replay alone, without drift weights and time feature. Shows what the buffer does alone.

    Parameters
    ----------
    replay : str or function
        The replay strategy, see `DART`.
    replay_frac : float
        Size of the buffer as a share of the training data.
    """

    def __init__(self, replay: str | Callable = "random", replay_frac: float = REPLAY_FRAC):
        super().__init__(weighting=False, replay=replay, year_aware=False, replay_frac=replay_frac)


@register("method", "twf")
class TemporalWeighting(Method):
    """Learn from the data how fast old texts lose their value.

    After the temporal weighting function of Salles et al. (SIGIR 2010, doi 10.1145/1835449.1835502). A term is stable
    as long as the same label dominates it. The weight at distance d is the share of terms that stay stable for d
    periods. Here only distances into the past are used, because the period to predict is always the newest.

    Parameters
    ----------
    dominance : float
        A label dominates a term if it has more than this share of the texts with the term.
    min_count : int
        Ignore a term in a period in which fewer texts contain it.
    """

    def __init__(self, dominance: float = 0.5, min_count: int = 10):
        self.dominance = dominance
        self.min_count = min_count

    def _dominated(self, data: TrainingData, period) -> np.ndarray:
        """Which label dominates which term in one period.

        Parameters
        ----------
        data : TrainingData
            Uses `x` (sparse) and `groups`.
        period : number
            One of `data.periods`.

        Returns
        -------
        array of bool (labels, terms)
            True where the label dominates the term.
        """
        contains = (data.x > 0).tocsr()
        texts_with_term = np.array([
            np.asarray(contains[data.groups[period, label]].sum(axis=0)).ravel() if (period, label) in data.groups
            else np.zeros(data.x.shape[1]) for label in data.labels])
        total = texts_with_term.sum(axis=0)
        return (texts_with_term > self.dominance * np.maximum(total, 1)) & (total >= self.min_count)

    def curve(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """The value of a text as a function of its distance in time.

        Parameters
        ----------
        data : TrainingData
            Must have TF-IDF features.

        Returns
        -------
        distances : array
            0, 1, 2, ... periods.
        share : array
            Share of terms that are still stable at this distance; 1 at distance 0.

        Raises
        ------
        ValueError
            If `data.x` is not sparse: embeddings have no terms.
        """
        if not issparse(data.x):
            raise ValueError("twf counts terms, so it needs TF-IDF features, not embeddings")
        dominated = {period: self._dominated(data, period) for period in data.periods}
        shares = {0: [1.0]}
        for i, period in enumerate(data.periods):
            stable = dominated[period]
            at_start = stable.sum()
            for earlier in data.periods[:i][::-1]:              # step back in time; once unstable, always unstable
                stable = stable & dominated[earlier]
                if at_start:
                    shares.setdefault(period - earlier, []).append(stable.sum() / at_start)
        distances = np.array(sorted(shares), float)
        return distances, np.array([np.mean(shares[distance]) for distance in sorted(shares)])

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """All rows, weighted by their distance to the period to predict.

        Parameters
        ----------
        data : TrainingData
            Uses `x`, `time` and `target`.

        Returns
        -------
        rows, weights : arrays (n,)
            All rows; weights with mean 1. Beyond the longest known distance the last value is used.
        """
        distances, share = self.curve(data)
        weights = np.interp(data.target - data.time, distances, share)
        return np.arange(len(data)), weights / max(weights.mean(), 1e-12)


@register("method", "cts")
class CascadedOversampling(Method):
    """Fill up labels that are rare in a period with copies from neighboring periods.

    After the cascaded temporal smoothing of Salles et al.
    (https://periodicos.ufmg.br/index.php/jidm/article/view/141). Copies travel step by step from earlier and from
    later periods; each direction gives half of what is missing.

    Parameters
    ----------
    threshold : int, optional
        Number of texts that every (period, label) should have. Default: the median over the pairs; the authors tune it.
    """

    def __init__(self, threshold: int | None = None):
        self.threshold = threshold

    @staticmethod
    def _cascade(own: list, order, wanted: int, rng) -> dict:
        """Walk through the periods of one label in one direction and fill each up from the one before.

        Parameters
        ----------
        own : list of arrays
            The rows of the label in each period.
        order : sequence of int
            The periods in walking order: forward or backward.
        wanted : int
            Number of texts that each period should have.
        rng : numpy Generator
            Chooses the copies.

        Returns
        -------
        dict
            {position of the period: rows to add}. Empty where nothing is missing or there is nothing to copy yet.
        """
        copies, source = {}, np.array([], int)
        for i in order:
            missing = max(0, wanted - len(own[i]))
            copies[i] = rng.choice(source, missing) if missing and len(source) else np.array([], int)
            source = np.concatenate([own[i], copies[i]])        # copies can be copied again: that is the cascade
        return copies

    def select(self, data: TrainingData) -> tuple[np.ndarray, np.ndarray]:
        """All rows, followed by the copies, with weight 1.

        Parameters
        ----------
        data : TrainingData
            Uses `groups` and `seed`.

        Returns
        -------
        rows, weights : arrays
            0, 1, ..., n-1 and the copied rows; ones.
        """
        rng = np.random.default_rng(data.seed)
        wanted = self.threshold or int(np.median([len(rows) for rows in data.groups.values()]))
        added = []
        for label in data.labels:
            own = [data.groups.get((period, label), np.array([], int)) for period in data.periods]
            forward = self._cascade(own, range(len(own)), wanted, rng)
            backward = self._cascade(own, range(len(own) - 1, -1, -1), wanted, rng)
            for i in range(len(own)):
                missing = max(0, wanted - len(own[i]))
                if not len(backward[i]):
                    from_earlier = missing
                elif not len(forward[i]):
                    from_earlier = 0
                else:
                    from_earlier = missing // 2
                added += [forward[i][:from_earlier], backward[i][:missing - from_earlier]]
        rows = np.concatenate([np.arange(len(data)), *added]).astype(int)
        return rows, np.ones(len(rows))
