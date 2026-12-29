"""The core of DART.

    training texts with label and period
        -> drift signals          how much each label changed in each period          (a number per period and label)
        -> drift table            normalized signals, drift score, sample weight
        -> replay buffer          old texts that the model sees again
        -> time feature           what the model is told about the date

Everything here sees the training periods only, never the period to predict.

How to change a part: write a function with the same input and output as the ones below and pass it to `DARTVTC`.

    part             input                    output                                 pass it as
    drift signal     data                     {(period, label): number}              signals={"name": (function, 0.3)}
    replay           data, size, seed         row numbers                            replay=function
    time feature     time, periods            one number or one row per text         year_aware=function
    weight formula   drift table              one weight per row of the table        weighting=function

`data` is a `TrainingData`.
"""
from __future__ import annotations

from functools import cached_property
from typing import Callable

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from .registry import get, register

# ------------------------------------------------------------------ settings
SEED = 42                     # random seed of everything
MAX_FEATURES = 200_000        # TF-IDF: number of terms to keep
MIN_DF = 2                    # TF-IDF: a term must occur in at least this many texts
NGRAMS = (1, 2)               # TF-IDF: single words and pairs of words
SVM_C = 1.0                   # linear SVM: regularization
SIGNALS = {"label_shift": 0.3, "lexical_jsd": 0.4, "confusion": 0.3}    # signal: coefficient (alpha, beta, gamma)
W_MIN, W_MAX = 0.7, 2.0       # smallest and largest sample weight
REPLAY_FRAC = 0.10            # size of the replay buffer, as a share of the training data


# ------------------------------------------------------------------ what every part receives
class TrainingData:
    """The training data, as every signal, replay strategy and method receives it.

    Parameters
    ----------
    x : matrix (n texts, n features)
        One row per training text: sparse TF-IDF or dense embeddings.
    y : sequence of length n
        The label of each text.
    time : sequence of n numbers
        The period of each text, for example the year.
    target : number, optional
        The period to predict. Default: the one after the last training period.
    seed : int
        Seed for everything random.

    Attributes
    ----------
    x, y, time, target, seed
        As above, as arrays.
    periods : array
        The training periods, oldest first.
    labels : array
        The labels, sorted.
    groups : dict
        {(period, label): row numbers}.
    preliminary : tuple
        (recall of each label, margin of each text), see below.

    Examples
    --------
    >>> import numpy as np
    >>> from dart_vtc import TrainingData
    >>> data = TrainingData(np.eye(4), ["a", "b", "a", "a"], [2020, 2020, 2021, 2021])
    >>> data.periods.tolist(), data.labels.tolist(), len(data)
    ([2020, 2021], ['a', 'b'], 4)
    >>> data.groups[2021, "a"].tolist()
    [2, 3]
    """

    def __init__(self, x, y, time, target=None, seed: int = SEED):
        self.x = x.tocsr() if issparse(x) else np.asarray(x)
        self.y = np.asarray(y)
        self.time = np.asarray(time)
        self.seed = seed
        self.periods = np.unique(self.time)
        self.labels = np.unique(self.y)
        self.target = self.periods[-1] + 1 if target is None else target

    def __len__(self) -> int:
        """Number of training texts."""
        return len(self.y)

    @cached_property
    def groups(self) -> dict:
        """The rows of each (period, label).

        Returns
        -------
        dict
            {(period, label): sorted row numbers}. Pairs without any text are left out.
        """
        table = pd.DataFrame(dict(period=self.time, label=self.y))
        return {pair: np.sort(rows) for pair, rows in table.groupby(["period", "label"]).indices.items()}

    @cached_property
    def preliminary(self) -> tuple[dict, np.ndarray]:
        """How well the past predicts the most recent training period.

        A linear SVM is trained on all periods but the last. It is trained once and then remembered.

        Returns
        -------
        recall : dict
            {label: share of its texts in the last period that are recognized}. 1.0 if there is nothing to measure.
        margin : array (n,)
            For each training text, the score of its true label minus the best other score.
            Near 0: the text is close to the decision boundary. Negative: it is classified wrongly.
        """
        is_last = self.time == self.periods[-1]
        past = ~is_last
        known_labels = np.unique(self.y[past])
        if len(known_labels) == 0:                              # only one period: nothing to compare
            return {label: 1.0 for label in self.labels}, np.zeros(len(self))

        # 1. a score for each text (row) and each label of the past (column)
        if len(known_labels) == 1:                              # an SVM needs two labels
            score = np.zeros((len(self), 1))
        else:
            svm = LinearSVC(C=SVM_C, max_iter=5000, random_state=SEED).fit(self.x[past], self.y[past])
            score = svm.decision_function(self.x)
            if score.ndim == 1:                                 # two labels give one column: make it two
                score = np.column_stack([-score, score])

        # 2. recall of each label in the last period
        predicted, gold = known_labels[score.argmax(axis=1)][is_last], self.y[is_last]
        recall = {label: float(np.mean(predicted[gold == label] == label)) if (gold == label).any() else 1.0
                  for label in self.labels}

        # 3. margin of each text; a label that the past does not know gets the lowest score
        rows = np.arange(len(self))
        column = np.searchsorted(known_labels, self.y).clip(max=len(known_labels) - 1)
        known = np.isin(self.y, known_labels)
        true_score = np.where(known, score[rows, column], score.min(axis=1))
        other_scores = score.copy()
        other_scores[rows[known], column[known]] = -np.inf
        best_other = other_scores.max(axis=1)
        margin = np.where(np.isfinite(best_other), true_score - best_other, 0.0)
        return recall, margin


# ------------------------------------------------------------------ drift signals
def _between_periods(data: TrainingData, profile: Callable, distance: Callable) -> dict:
    """Compare each label with itself one period earlier.

    Parameters
    ----------
    data : TrainingData
        The training data.
    profile : function(rows of x) -> vector
        Summarizes the texts of a label in a period.
    distance : function(vector now, vector before) -> float
        How different two summaries are.

    Returns
    -------
    dict
        {(period, label): distance}. 0.0 where the label has no texts now or one period earlier.
    """
    profiles = {pair: profile(data.x[rows]) for pair, rows in data.groups.items()}
    previous = dict(zip(data.periods[1:], data.periods[:-1]))
    result = {}
    for period in data.periods:
        for label in data.labels:
            now, before = (period, label), (previous.get(period), label)
            comparable = period in previous and now in profiles and before in profiles
            result[now] = distance(profiles[now], profiles[before]) if comparable else 0.0
    return result


@register("signal", "label_shift")
def label_shift(data: TrainingData) -> dict:
    """Drift signal: did the label become more or less frequent?

    score(t, y) = | share of label y in period t  -  share of label y in period t-1 |

    Parameters
    ----------
    data : TrainingData
        Uses `time` and `y`.

    Returns
    -------
    dict
        {(period, label): score between 0 and 1}. 0 in the first period.

    Notes
    -----
    To improve: a rise and a fall count the same here; the relative change would favor rare labels.

    Examples
    --------
    >>> import numpy as np
    >>> from dart_vtc import TrainingData
    >>> data = TrainingData(np.eye(4), ["a", "b", "a", "a"], [2020, 2020, 2021, 2021])
    >>> float(label_shift(data)[2021, "a"])          # from 50% to 100%
    0.5
    """
    share = pd.crosstab(data.time, data.y, normalize="index")       # rows: periods, columns: labels
    change = share.diff().abs().fillna(0.0)
    return {(period, label): change.at[period, label] for period in change.index for label in change.columns}


@register("signal", "lexical_jsd")
def lexical_jsd(data: TrainingData) -> dict:
    """Drift signal: did the words of the label change?

    score(t, y) = Jensen-Shannon divergence between the term distributions of label y in periods t and t-1.
    A term distribution is the sum of the TF-IDF vectors of the texts, divided by its total.

    Parameters
    ----------
    data : TrainingData
        Uses `x`, which must not have negative values (TF-IDF does not).

    Returns
    -------
    dict
        {(period, label): score}. 0: the same words; 1: no word in common. 0 in the first period.

    Raises
    ------
    ValueError
        If `x` has negative values, as embeddings do. Use "lexical_cosine" for them.

    Notes
    -----
    To improve: compare with all earlier periods instead of the previous one; ignore names and numbers; use
    embeddings to tell a new topic from a new word for an old topic.
    """
    values = data.x.data if issparse(data.x) else data.x
    if values.min(initial=0) < 0:
        raise ValueError('lexical_jsd needs non-negative features such as TF-IDF; for embeddings use "lexical_cosine"')

    def term_distribution(rows):
        """Rows of TF-IDF -> one vector that sums to 1."""
        total = np.asarray(rows.sum(axis=0), float).ravel()
        return total / max(total.sum(), 1e-12)

    def jensen_shannon(p, q):
        """Two distributions -> number between 0 and 1 (logarithm to base 2)."""
        middle = (p + q) / 2

        def divergence(a):
            """Kullback-Leibler divergence of a from the middle; terms with probability 0 count nothing."""
            used = a > 0
            return float(np.sum(a[used] * np.log2(a[used] / middle[used])))
        return max(0.0, (divergence(p) + divergence(q)) / 2)

    return _between_periods(data, term_distribution, jensen_shannon)


@register("signal", "lexical_cosine")
def lexical_cosine(data: TrainingData) -> dict:
    """Drift signal: did the average text of the label move? Also works with embeddings.

    score(t, y) = 1 - cosine similarity between the mean vectors of label y in periods t and t-1.

    Parameters
    ----------
    data : TrainingData
        Uses `x`, TF-IDF or embeddings.

    Returns
    -------
    dict
        {(period, label): score}. 0: same direction. 0 in the first period.

    Notes
    -----
    To improve: one mean vector hides a label that splits into two topics; several centers per label would show it.
    """
    def center(rows):
        """Rows of x -> their mean, scaled to length 1."""
        return normalize(np.asarray(rows.mean(axis=0)).reshape(1, -1)).ravel()

    def cosine_distance(a, b):
        """Two vectors of length 1 -> 1 - cosine similarity."""
        return float(1 - a @ b)

    return _between_periods(data, center, cosine_distance)


@register("signal", "confusion")
def confusion(data: TrainingData) -> dict:
    """Drift signal: is the label hard to recognize with knowledge of the past?

    score(y) = 1 - recall of label y in the last training period, predicted by an SVM trained on the periods before.

    Parameters
    ----------
    data : TrainingData
        Uses `preliminary`.

    Returns
    -------
    dict
        {(period, label): score between 0 and 1}. A label has the same score in every period.

    Notes
    -----
    To improve: measure it for every period, not only the last; use which labels are confused with each other.
    """
    recall, _ = data.preliminary
    return {(period, label): 1 - recall[label] for period in data.periods for label in data.labels}


# ------------------------------------------------------------------ from signals to weights
def _minmax(scores: dict) -> dict:
    """Bring the scores of one signal to the range 0 to 1, so that signals can be added.

    Parameters
    ----------
    scores : dict
        {(period, label): number}.

    Returns
    -------
    dict
        The same keys; smallest score 0, largest 1. All 0 if the scores are equal.
    """
    values = np.array(list(scores.values()), float)
    low, span = values.min(), values.max() - values.min()
    return {pair: float((score - low) / span) if span > 1e-12 else 0.0 for pair, score in scores.items()}


def drift_table(data: TrainingData, signals: dict | None = None, w_min: float = W_MIN,
                w_max: float = W_MAX) -> pd.DataFrame:
    """Put the drift signals together and turn them into sample weights.

    score(t, y)  = sum of coefficient * normalized signal
    weight(t, y) = 1 + score(t, y), kept between w_min and w_max

    Parameters
    ----------
    data : TrainingData
        The training data.
    signals : dict, optional
        {name: coefficient} for registered signals, or {name: (function, coefficient)} for your own.
        Default: label_shift 0.3, lexical_jsd 0.4, confusion 0.3.
    w_min, w_max : float
        Smallest and largest weight.

    Returns
    -------
    pandas.DataFrame
        One row per (period, label) with the columns `samples`, one per signal (0 to 1), `score` and `weight`.
        Every text of a period and label gets the weight of its row.

    Notes
    -----
    To improve: learn the coefficients on the last training period; pass `weighting=function` to `DARTVTC` for
    another formula than 1 + score.

    Examples
    --------
    >>> import numpy as np
    >>> from dart_vtc import TrainingData, drift_table
    >>> data = TrainingData(np.eye(4), ["a", "b", "a", "a"], [2020, 2020, 2021, 2021])
    >>> table = drift_table(data, signals={"label_shift": 0.5})
    >>> table.loc[(2021, "a")].tolist()              # samples, label_shift, score, weight
    [2.0, 1.0, 0.5, 1.5]
    """
    table = pd.DataFrame({"samples": {pair: len(rows) for pair, rows in data.groups.items()}})
    table.index = pd.MultiIndex.from_tuples(table.index, names=["period", "label"])
    nothing = {pair: 0.0 for pair in data.groups}               # a signal may leave out pairs: they count as 0
    score = 0.0
    for name, setting in (SIGNALS if signals is None else signals).items():
        function, coefficient = setting if isinstance(setting, tuple) else (get("signal", name), setting)
        normalized = _minmax({**nothing, **function(data)})
        table[name] = [normalized[pair] for pair in table.index]
        score = score + coefficient * table[name]
    table["score"] = score
    table["weight"] = np.clip(1.0 + table["score"], w_min, w_max)
    return table


# ------------------------------------------------------------------ time feature
@register("time", "linear")
def linear(time, periods) -> np.ndarray:
    """Time feature: position of the period between the first (0) and the last (1) training period.

    r = (t - first) / (last - first)

    Parameters
    ----------
    time : sequence of n numbers
        The period of each text.
    periods : array
        The training periods, oldest first.

    Returns
    -------
    array (n,)
        One number per text. A future period gives a number above 1.

    Notes
    -----
    To improve: the model has never seen a number above 1, so it extrapolates. Compare with "clip", "onehot" and
    `year_aware=False` on your data.

    Examples
    --------
    >>> linear([2020, 2022, 2023], [2020, 2021, 2022]).tolist()
    [0.0, 1.0, 1.5]
    """
    first, last = periods[0], periods[-1]
    return (np.asarray(time, float) - first) / max(1, last - first)


@register("time", "clip")
def clip(time, periods) -> np.ndarray:
    """Time feature: like "linear", but a future period counts as the last training period.

    Parameters
    ----------
    time : sequence of n numbers
        The period of each text.
    periods : array
        The training periods, oldest first.

    Returns
    -------
    array (n,)
        One number per text, at most 1.

    Examples
    --------
    >>> clip([2020, 2022, 2023], [2020, 2021, 2022]).tolist()
    [0.0, 1.0, 1.0]
    """
    return np.minimum(linear(time, periods), 1.0)


@register("time", "onehot")
def onehot(time, periods) -> np.ndarray:
    """Time feature: one column per training period, 1 in the column of the text's period and 0 elsewhere.

    Parameters
    ----------
    time : sequence of n numbers
        The period of each text.
    periods : array
        The training periods, oldest first.

    Returns
    -------
    array (n, number of training periods)
        One row per text. A future period counts as the last training period.

    Examples
    --------
    >>> onehot([2020, 2023], [2020, 2021, 2022]).tolist()
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    """
    within = np.clip(time, periods[0], periods[-1])
    column = np.searchsorted(periods, within, side="right") - 1
    return np.eye(len(periods))[column]


# ------------------------------------------------------------------ replay
def _quota(groups, size: int) -> int:
    """How many texts each (period, label) may put into the buffer.

    Parameters
    ----------
    groups : dict or list
        The (period, label) groups that share the buffer.
    size : int
        Number of texts in the buffer.

    Returns
    -------
    int
        size / number of groups, at least 1.
    """
    return max(1, size // max(1, len(groups)))


@register("replay", "prototype_boundary")
def prototype_boundary(data: TrainingData, size: int, seed: int) -> np.ndarray:
    """Replay: typical and difficult texts of every period and label.

    Each (period, label) gives the same number of texts:
    half prototypes, closest to the mean vector of the group: they keep what is typical;
    half boundary examples, with the smallest |margin|: they keep what is hard to tell apart.

    Parameters
    ----------
    data : TrainingData
        Uses `x`, `groups` and the margins in `preliminary`.
    size : int
        Largest number of texts in the buffer.
    seed : int
        Not used: nothing here is random.

    Returns
    -------
    array of int
        Row numbers of the training texts to show again, at most `size`.

    Notes
    -----
    To improve: the closest texts are often near-duplicates of each other, so pick different ones; give more places
    to groups that drift; change the half-and-half split.
    """
    quota = _quota(data.groups, size)
    n_boundary = quota // 2
    n_prototypes = quota - n_boundary
    x = normalize(data.x)                                       # rows of length 1: product = cosine similarity
    distance_to_boundary = np.abs(data.preliminary[1])
    chosen = []
    for rows in data.groups.values():
        center = np.asarray(x[rows].mean(axis=0)).ravel()
        similarity = np.asarray(x[rows] @ center).ravel()
        prototypes = rows[np.argsort(-similarity, kind="stable")][:n_prototypes]
        others = rows[~np.isin(rows, prototypes)]
        boundary = others[np.argsort(distance_to_boundary[others], kind="stable")][:n_boundary]
        chosen += [prototypes, boundary]
    return np.concatenate(chosen)[:size]


@register("replay", "random")
def random_balanced(data: TrainingData, size: int, seed: int) -> np.ndarray:
    """Replay: random texts of the older periods, the same number from every period and label.

    Parameters
    ----------
    data : TrainingData
        Uses `time` and `y`.
    size : int
        Largest number of texts in the buffer.
    seed : int
        Seed of the random choice.

    Returns
    -------
    array of int
        Row numbers of the training texts to show again. The last training period is left out: it is not old.

    Notes
    -----
    A simple baseline: a new replay strategy should beat it.
    """
    table = pd.DataFrame(dict(period=data.time, label=data.y))
    old = table[table.period < table.period.max()]
    size = min(size, len(old))
    if size == 0:
        return np.array([], int)
    groups = [group for _, group in old.groupby(["period", "label"])]
    quota = _quota(groups, size)
    chosen = pd.concat([group.sample(min(len(group), quota), random_state=seed) for group in groups])
    if len(chosen) > size:
        chosen = chosen.sample(size, random_state=seed)
    return chosen.index.to_numpy()
