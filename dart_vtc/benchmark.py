"""Compare methods and models the way they are used: train on the past, predict the next period.

    for each target period
        training data = all periods before it
        test data     = this period
        train every method with every model and score it
"""
from __future__ import annotations

import time as clock
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .classifier import Fitted, check_labels, check_texts, check_time, make_vectorizer
from .core import SEED, TrainingData


def scores(y, pred) -> dict:
    """Score predictions, in percent.

    Parameters
    ----------
    y : sequence
        True labels.
    pred : sequence
        Predicted labels.

    Returns
    -------
    dict
        `accuracy`; `macro_f1`, where every label counts the same; `weighted_f1`, where every text counts the same.

    Examples
    --------
    >>> from dart_vtc import scores
    >>> round(scores(["a", "a", "b"], ["a", "b", "b"])["accuracy"], 1)
    66.7
    """
    return dict(accuracy=100 * accuracy_score(y, pred),
                macro_f1=100 * f1_score(y, pred, average="macro", zero_division=0),
                weighted_f1=100 * f1_score(y, pred, average="weighted", zero_division=0))


def _named(items) -> list[tuple[str, Any]]:
    """Give every method or model a name for the table.

    Parameters
    ----------
    items : str, object, list or dict
        "svm", ["svm", LogisticRegression(), ("my name", object)] or {"my name": object}.

    Returns
    -------
    list of (name, item)
        An object without a name gets the name of its class.
    """
    if isinstance(items, dict):
        return list(items.items())
    items = list(items) if isinstance(items, (list, tuple)) else [items]
    return [item if isinstance(item, tuple) else (item if isinstance(item, str) else type(item).__name__.lower(), item)
            for item in items]


def _macro_f1(gold, pred, counts, n_labels: int) -> np.ndarray:
    """Macro-F1 of many samples at once. Texts with the same true and predicted labels are counted together.

    Parameters
    ----------
    gold, pred : arrays of int (cells,)
        True and predicted label of each cell.
    counts : array (samples, cells)
        Number of texts of each cell in each sample.
    n_labels : int
        Number of labels.

    Returns
    -------
    array (samples,)
        Macro-F1 in percent; a label that does not occur in a sample is left out.
    """
    correct = np.zeros((len(counts), n_labels))
    occurrences = np.zeros((len(counts), n_labels))             # as true label + as prediction
    np.add.at(correct.T, gold[gold == pred], counts[:, gold == pred].T)
    np.add.at(occurrences.T, gold, counts.T)
    np.add.at(occurrences.T, pred, counts.T)
    f1 = np.divide(2 * correct, occurrences, out=np.zeros_like(correct), where=occurrences > 0)
    return 100 * f1.sum(axis=1) / (occurrences > 0).sum(axis=1)


class Result:
    """What `benchmark` returns.

    Parameters
    ----------
    rows : list of dict
        One entry per run.
    gold : dict
        {target: true labels}.
    predictions : dict
        {(target, method, model, seed): predicted labels}.
    random_split : dict
        {model: scores of the static method on a random split}; empty if it was not asked for.

    Attributes
    ----------
    scores : pandas.DataFrame
        One row per target, method, model and seed: accuracy, macro_f1, weighted_f1, seconds.
    gold, predictions, random_split
        As above, for your own analysis of the errors.
    """

    def __init__(self, rows: list, gold: dict, predictions: dict, random_split: dict):
        self.scores = pd.DataFrame(rows)
        self.gold = gold
        self.predictions = predictions
        self.random_split = random_split

    def table(self, metric: str = "macro_f1", reference: str = "static") -> pd.DataFrame:
        """The scores, side by side.

        Parameters
        ----------
        metric : str
            "macro_f1", "accuracy" or "weighted_f1".
        reference : str
            Name of the method to compare with.

        Returns
        -------
        pandas.DataFrame
            One row per model and method, with a column per target and
            `mean`: over the targets;
            `gain`: mean minus the mean of the reference with the same model;
            with random_split=True also `drop`: random split minus mean, and `recovery_%`: share of the drop of the
            reference that the method wins back.
        """
        table = self.scores.pivot_table(index=["model", "method"], columns="target", values=metric, sort=False)
        table["mean"] = table.mean(axis=1)
        if reference not in table.index.get_level_values("method"):
            return table
        reference_mean = table["mean"].xs(reference, level="method")
        base = pd.Series([reference_mean.get(model, np.nan) for model, _ in table.index], table.index)
        table["gain"] = table["mean"] - base
        if self.random_split:
            random = pd.Series([self.random_split.get(model, {}).get(metric, np.nan) for model, _ in table.index],
                               table.index)
            table["drop"] = random - table["mean"]
            table["recovery_%"] = 100 * table["gain"] / (random - base).where(random > base)
        return table

    def compare(self, method: str = "dart", reference: str = "static", rounds: int = 2000,
                seed: int = SEED) -> pd.DataFrame:
        """Is the difference larger than chance? Paired bootstrap over the test texts.

        Parameters
        ----------
        method : str
            Name of the method, or "all".
        reference : str
            Name of the method to compare with.
        rounds : int
            Number of bootstrap samples.
        seed : int
            Random seed.

        Returns
        -------
        pandas.DataFrame
            One row per model and method: `difference` in mean macro-F1 and its 95% interval, `low` to `high`.
            If the interval contains 0, the difference may be chance.

        Notes
        -----
        The interval covers the choice of the test texts. It does not cover the training data, the seed or the choice
        of periods: use several seeds and datasets for that.
        """
        out, rng = [], np.random.default_rng(seed)
        names = [name for name in self.scores.method.unique() if name != reference and method in (name, "all")]
        for model in self.scores.model.unique():
            for name in names:
                runs = [run for run in self.predictions
                        if run[1:3] == (name, model) and (run[0], reference) + run[2:] in self.predictions]
                if not runs:
                    continue
                sampled, observed = np.zeros(rounds), 0.0
                for run in runs:
                    # both predictions for the same texts; equal combinations are counted together
                    gold, new, old = self.gold[run[0]], self.predictions[run], self.predictions[(run[0], reference) + run[2:]]
                    labels, codes = np.unique(np.concatenate([gold, new, old]), return_inverse=True)
                    combinations = np.stack(np.split(codes.ravel(), 3), axis=1)
                    cells, count = np.unique(combinations, axis=0, return_counts=True)
                    draws = rng.multinomial(len(gold), count / len(gold), size=rounds)

                    def difference(counts):
                        """Macro-F1 of the method minus macro-F1 of the reference, for each sample."""
                        return (_macro_f1(cells[:, 0], cells[:, 1], counts, len(labels))
                                - _macro_f1(cells[:, 0], cells[:, 2], counts, len(labels)))
                    sampled += difference(draws)
                    observed += float(difference(count[None])[0])
                low, high = np.percentile(sampled / len(runs), [2.5, 97.5])
                out.append(dict(model=model, method=name, reference=reference, difference=observed / len(runs),
                                low=low, high=high))
        return pd.DataFrame(out)


def benchmark(df: pd.DataFrame, methods=("static", "dart"), models="svm", targets=None, systems: dict | None = None,
              seeds=(SEED,), features="tfidf", random_split: bool = False, year_scale: float = 1.0, year_range=None,
              verbose: bool = True) -> Result:
    """Train on the past, test on the next period, for every method and model.

    Parameters
    ----------
    df : pandas.DataFrame
        The columns `content` (text), `label` and `year` (any numeric period, see `to_period`).
    methods : list or dict
        Names, objects, or {"dart, no replay": DART(replay=False)}.
    models : str, list or dict
        Names, objects, or {"logreg C=1": LogisticRegression()}.
    targets : list, optional
        The periods to predict. Default: the last three.
    systems : dict, optional
        {"name": object with fit(texts, y, time) and predict(texts, time)}: complete systems with their own training.
    seeds : list of int
        Every run is repeated with each seed.
    features : str or vectorizer
        See `TemporalClassifier`; "passthrough" is not possible here.
    random_split : bool
        True: also train the static method on a random 90% of all texts and test on the rest, to show how much a
        random split overrates a classifier.
    year_scale, year_range
        See `TemporalClassifier`.
    verbose : bool
        Print each result as soon as it is there.

    Returns
    -------
    Result
        `.table()`, `.compare()`, `.scores` and `.predictions`.

    Notes
    -----
    Choose settings on an earlier period, not on the targets, or the comparison is unfair.

    Examples
    --------
    >>> import pandas as pd
    >>> from dart_vtc import DART, benchmark
    >>> df = pd.DataFrame(dict(content=["goal match", "match team", "bank stock", "stock price"] * 4,
    ...                        label=["sport", "sport", "money", "money"] * 4, year=[2020] * 8 + [2021] * 4 + [2022] * 4))
    >>> result = benchmark(df, {"static": "static", "no replay": DART(replay=False)}, targets=[2022], verbose=False)
    >>> float(result.table().loc[("svm", "static"), "mean"])
    100.0
    """
    content = np.array(check_texts(df["content"]), dtype=object)
    label, time = check_labels(df["label"], len(df)), check_time(df["year"], len(df))
    methods, models = _named(methods), _named(models)
    targets = sorted(np.unique(time))[-3:] if targets is None else targets
    rows, gold, predictions, random = [], {}, {}, {}

    def record(target, method, model, seed, pred, start):
        """Store and print the result of one run; `start` is the time at which it began."""
        predictions[target, method, model, seed] = pred
        row = dict(target=target, method=method, model=model, seed=seed, **scores(gold[target], pred),
                   seconds=round(clock.time() - start, 1))
        rows.append(row)
        if verbose:
            print(f"{target}  {model:<12} {method:<22} macro-F1 {row['macro_f1']:.2f}  ({row['seconds']}s)", flush=True)

    for target in targets:
        past, now = time < target, time == target
        if not past.any() or not now.any():
            raise ValueError(f"target {target}: needs texts in this period and before it")
        gold[target], texts, test = label[now], list(content[past]), list(content[now])
        if methods and models:
            vectorizer = make_vectorizer(features).fit(texts)   # once per target: the same features for everyone
            x, x_test = vectorizer.transform(texts).tocsr(), vectorizer.transform(test).tocsr()
            for seed in seeds:
                data = TrainingData(x, label[past], time[past], target, seed)
                for model_name, model in models:
                    for method_name, method in methods:
                        start = clock.time()
                        fitted = Fitted(method, model, data, texts, year_range, year_scale, seed)
                        record(target, method_name, model_name, seed, fitted.predict(x_test, test, time[now]), start)
        for name, system in (systems or {}).items():
            start = clock.time()
            system.fit(texts, label[past], time[past])
            record(target, name, name, seeds[0], np.asarray(system.predict(test, time[now])), start)

    if random_split:
        train, held_out = train_test_split(np.arange(len(df)), test_size=0.1, stratify=label, random_state=SEED)
        vectorizer = make_vectorizer(features).fit(content[train])
        data = TrainingData(vectorizer.transform(content[train]), label[train], time[train])
        x_test, test = vectorizer.transform(content[held_out]).tocsr(), list(content[held_out])
        for name, model in models:
            fitted = Fitted("static", model, data, list(content[train]))
            random[name] = scores(label[held_out], fitted.predict(x_test, test, time[held_out]))
    return Result(rows, gold, predictions, random)
