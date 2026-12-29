"""Compare methods and models: train on all periods before a target period, test on that period, for each target."""
from __future__ import annotations

import time as clock

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .classifier import Fitted, check_labels, check_texts, check_time, make_vectorizer
from .core import SEED, TrainingData


def scores(y, pred):
    return dict(accuracy=100 * accuracy_score(y, pred), macro_f1=100 * f1_score(y, pred, average="macro", zero_division=0),
                weighted_f1=100 * f1_score(y, pred, average="weighted", zero_division=0))


def _named(items):
    """["svm", ("name", object)], {"name": object} or one item -> [(name, item)]"""
    if isinstance(items, dict):
        return list(items.items())
    items = items if isinstance(items, list) else [items]
    return [i if isinstance(i, tuple) else (i if isinstance(i, str) else type(i).__name__.lower(), i) for i in items]


class Result:
    """scores: one row per target, method, model and seed. predictions: {(target, method, model, seed): labels}."""

    def __init__(self, rows, gold, predictions, random_split):
        self.scores, self.gold, self.predictions, self.random_split = pd.DataFrame(rows), gold, predictions, random_split

    def table(self, metric="macro_f1", reference="static"):
        """Score per target and mean; gain over the reference method with the same model. With a random split also
        drop = random - mean, and recovery = share of the reference's drop that is recovered (as in the paper)."""
        t = self.scores.pivot_table(index=["model", "method"], columns="target", values=metric, sort=False)
        t["mean"] = t.mean(axis=1)
        ref = t["mean"].xs(reference, level="method") if reference in t.index.get_level_values("method") else None
        if ref is not None:
            base = pd.Series([ref.get(m, np.nan) for m, _ in t.index], t.index)
            t["gain"] = t["mean"] - base
            if self.random_split:
                r = pd.Series([self.random_split.get(m, {}).get(metric, np.nan) for m, _ in t.index], t.index)
                t["drop"] = r - t["mean"]
                t["recovery_%"] = 100 * t["gain"] / (r - base).where(r > base)
        return t

    def compare(self, method="dart", reference="static", rounds=2000, seed=SEED):
        """Difference in mean macro-F1 over the targets, with a 95% interval from a paired bootstrap of the test texts.

        The interval covers the choice of test texts, not the choice of training data or of periods.
        """
        out, rng = [], np.random.default_rng(seed)
        for model in self.scores.model.unique():
            for name in [m for m in self.scores.method.unique() if m != reference and method in (m, "all")]:
                keys = [k for k in self.predictions if k[1:3] == (name, model) and (k[0], reference) + k[2:] in self.predictions]
                if not keys:
                    continue
                diff, point = np.zeros(rounds), 0.0
                for k in keys:
                    gold, a, b = self.gold[k[0]], self.predictions[k], self.predictions[(k[0], reference) + k[2:]]
                    names, codes = np.unique(np.concatenate([gold, a, b]), return_inverse=True)
                    g, a, b = codes.reshape(3, -1)
                    cells, count = np.unique(np.stack([g, a, b], 1), axis=0, return_counts=True)
                    draw = rng.multinomial(len(g), count / len(g), size=rounds)
                    f = lambda n, col: _macro_f1(cells[:, 0], cells[:, col], n, len(names))
                    diff += f(draw, 1) - f(draw, 2)
                    point += float((f(count[None], 1) - f(count[None], 2))[0])
                lo, hi = np.percentile(diff / len(keys), [2.5, 97.5])
                out.append(dict(model=model, method=name, reference=reference, difference=point / len(keys), low=lo, high=hi))
        return pd.DataFrame(out)


def _macro_f1(gold, pred, n, k):
    """Macro-F1 (%) for each row of n, the number of texts in each (gold, pred) cell."""
    hit = np.zeros((len(n), k))
    size = np.zeros((len(n), k))
    np.add.at(hit.T, gold[gold == pred], n[:, gold == pred].T)
    np.add.at(size.T, gold, n.T)
    np.add.at(size.T, pred, n.T)
    f1 = np.divide(2 * hit, size, out=np.zeros_like(hit), where=size > 0)
    return 100 * f1.sum(axis=1) / (size > 0).sum(axis=1)


def benchmark(df, methods=("static", "dart"), models="svm", targets=None, systems=None, seeds=(SEED,), features="tfidf",
              random_split=False, year_scale=1.0, year_range=None, verbose=True):
    """df: columns `content`, `label`, `year` (any numeric period). Every method sees the same texts and features.

    methods       names, objects, or {"dart, no replay": DART(replay=False)}
    models        names or objects, or {"logreg C=1": LogisticRegression()}
    targets       periods to test on; None: the last three
    systems       {"name": object with fit(texts, y, time) and predict(texts, time)}: complete systems of others
    random_split  also train the static method on a random 90% of all texts and test it on the other 10%
    """
    content, label = np.array(check_texts(df["content"]), dtype=object), check_labels(df["label"], len(df))
    time = check_time(df["year"], len(df))
    methods, models = _named(list(methods) if isinstance(methods, tuple) else methods), _named(models)
    targets = sorted(np.unique(time))[-3:] if targets is None else targets
    rows, gold, predictions, random = [], {}, {}, {}

    def record(target, method, model, seed, pred, start):
        predictions[target, method, model, seed] = pred
        rows.append(dict(target=target, method=method, model=model, seed=seed, **scores(gold[target], pred),
                         seconds=round(clock.time() - start, 1)))
        if verbose:
            r = rows[-1]
            print(f"{target}  {model:<12} {method:<22} macro-F1 {r['macro_f1']:.2f}  ({r['seconds']}s)", flush=True)

    for target in targets:
        old, new = time < target, time == target
        if not old.any() or not new.any():
            raise ValueError(f"target {target}: needs texts in this period and before it")
        gold[target], texts, test = label[new], list(content[old]), list(content[new])
        if methods and models:
            vec = make_vectorizer(features).fit(texts)
            x, z = vec.transform(texts).tocsr(), vec.transform(test).tocsr()
            for seed in seeds:
                data = TrainingData(x, label[old], time[old], target, seed)
                for model_name, model in models:
                    for method_name, method in methods:
                        start = clock.time()
                        f = Fitted(method, model, data, texts, year_range, year_scale, seed)
                        record(target, method_name, model_name, seed, f.predict(z, test, time[new]), start)
        for name, system in (systems or {}).items():
            start = clock.time()
            system.fit(texts, label[old], time[old])
            record(target, name, name, seeds[0], np.asarray(system.predict(test, time[new])), start)
    if random_split:
        a, b = train_test_split(np.arange(len(df)), test_size=0.1, stratify=label, random_state=SEED)
        vec = make_vectorizer(features).fit(content[a])
        data = TrainingData(vec.transform(content[a]), label[a], time[a])
        for name, model in models:
            f = Fitted("static", model, data, list(content[a]))
            random[name] = scores(label[b], f.predict(vec.transform(content[b]).tocsr(), list(content[b]), time[b]))
    return Result(rows, gold, predictions, random)
