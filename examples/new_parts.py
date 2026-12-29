"""Improve DART: a new drift signal, a new replay strategy, a new method, and a fair comparison.

    pip install dart-vtc
    python new_parts.py

Copy this file, replace the functions by your idea and `toy_news()` by your own table.
"""
import numpy as np
import pandas as pd

from dart_vtc import DART, Method, benchmark, register


@register("signal", "scarcity")
def scarcity(data):
    """Drift signal: labels with few texts in a period get a higher score.

    Parameters
    ----------
    data : TrainingData
        Uses `groups`: the rows of each (period, label).

    Returns
    -------
    dict
        {(period, label): score}. Any scale: DART brings it to 0..1.
    """
    return {pair: -np.log(len(rows)) for pair, rows in data.groups.items()}


@register("replay", "recent_first")
def recent_first(data, size, seed):
    """Replay strategy: random texts, the more recent the more likely.

    Parameters
    ----------
    data : TrainingData
        Uses `time` and `periods`.
    size : int
        Number of texts to replay.
    seed : int
        Random seed.

    Returns
    -------
    array of int
        Row numbers of the training texts.
    """
    p = 0.5 ** (data.periods[-1] - data.time)
    return np.random.default_rng(seed).choice(len(data), size, replace=False, p=p / p.sum())


@register("method", "last_period_twice")
class LastPeriodTwice(Method):
    """Temporal method: all texts, and those of the last period with double weight."""

    def select(self, data):
        """data -> (row numbers, one weight per row)."""
        return np.arange(len(data)), np.where(data.time == data.periods[-1], 2.0, 1.0)


def toy_news(n=300, seed=0):
    """Made-up news to try things out: five topics whose words move a little every year.

    Parameters
    ----------
    n : int
        Texts per year.
    seed : int
        Random seed.

    Returns
    -------
    pandas.DataFrame
        The columns `content`, `label` and `year` (2019 to 2025), as `benchmark` expects them.
    """
    rng, rows = np.random.RandomState(seed), []
    for year in range(2019, 2026):
        for k in rng.choice(5, n):
            topic = k * 25 + (year - 2019) * 4 + rng.randint(0, 40, 40)
            words = np.where(rng.rand(40) < 0.3, topic, rng.randint(0, 250, 40))
            rows.append((" ".join(f"w{i}" for i in words), "ABCDE"[k], year))
    return pd.DataFrame(rows, columns=["content", "label", "year"])


if __name__ == "__main__":
    df = toy_news()                                       # yours: pd.read_parquet("news.parquet")
    result = benchmark(df, methods={
        "static": "static",                               # always compare with no adaptation
        "dart": "dart",
        "dart + scarcity": DART(signals={"label_shift": 0.3, "lexical_jsd": 0.4, "confusion": 0.3, "scarcity": 0.3}),
        "dart, recent replay": DART(replay="recent_first"),
        "last period twice": "last_period_twice",
    }, models=["svm", "nb"], verbose=False)
    print(result.table().round(2).to_string())
    print(result.compare("all").round(2).to_string(index=False))
