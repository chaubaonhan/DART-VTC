"""Run with `pytest`. Every registered part is tested, new ones included, and every function must be described."""
import importlib
import inspect
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

import examples.new_parts as example
from dart_vtc import (DART, DARTVTC, TemporalClassifier, TrainingData, available, benchmark, dart_samples, describe,
                      drift_table, register, scores, to_period)
from dart_vtc.models import build_model
from dart_vtc.registry import get

NEEDS_DOWNLOAD = {"phobert"}


@pytest.fixture(scope="module")
def df():
    """Synthetic news, 2019 to 2025: five labels whose words and shares change every year."""
    rng, rows = np.random.RandomState(0), []
    for year in range(2019, 2026):
        p = rng.dirichlet(np.ones(5) * 4)
        for _ in range(300):
            k = rng.choice(5, p=p)
            topic = k * 25 + (year - 2019) * 4 + rng.randint(0, 40, 40)
            words = np.where(rng.rand(40) < 0.3, topic, rng.randint(0, 250, 40))
            rows.append((" ".join(f"w{i}" for i in words), "ABCDE"[k], year))
    return pd.DataFrame(rows, columns=["content", "label", "year"])


@pytest.fixture(scope="module")
def train(df):
    return df[df.year < 2025]


@pytest.fixture(scope="module")
def data(train):
    x = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(train.content)
    return TrainingData(x, train.label, train.year)


# ---------------------------------------------------------------- the method of the paper
def test_defaults_are_the_paper():
    p = DARTVTC().get_params()
    assert (p["model"], p["replay"], p["signals"], p["year_scale"], p["year_range"]) == ("svm", "prototype_boundary", None, 1.0, None)


def test_label_shift_by_hand():
    d = TrainingData(np.eye(8), list("AABBAAAB"), [1, 1, 1, 1, 2, 2, 2, 2])           # A: 50% -> 75%, B: 50% -> 25%
    assert get("signal", "label_shift")(d) == {(1, "A"): 0, (1, "B"): 0, (2, "A"): 0.25, (2, "B"): 0.25}


def test_jensen_shannon_by_hand():
    x = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], float)                  # A changes all its terms, B none
    s = get("signal", "lexical_jsd")(TrainingData(x, list("ABAB"), [1, 1, 2, 2]))
    assert s[2, "A"] == pytest.approx(1) and s[2, "B"] == pytest.approx(0) and s[1, "A"] == 0


def test_confusion_uses_the_last_training_period(data):
    recall, _ = data.preliminary
    s = get("signal", "confusion")(data)
    assert all(s[t, l] == pytest.approx(1 - recall[l]) for t in data.periods for l in data.labels)


def test_weight_formula(data):
    t = drift_table(data)
    s = 0.3 * t.label_shift + 0.4 * t.lexical_jsd + 0.3 * t.confusion
    assert np.allclose(t.weight, (1 + s).clip(0.7, 2.0))
    assert t[["label_shift", "lexical_jsd", "confusion"]].stack().between(0, 1).all()


def test_replay_has_prototypes_and_boundary_examples(data):
    size = len(data) // 10
    r = get("replay", "prototype_boundary")(data, size, 0)
    g = data.groups[2022, "A"]
    mine = np.intersect1d(r, g)
    centroid = np.asarray(data.x[g].mean(axis=0)).ravel()
    closest, margin = g[np.argmax(data.x[g] @ centroid)], np.abs(data.preliminary[1])
    assert closest in mine and len(mine) == size // len(data.groups)
    assert margin[g[~np.isin(g, mine)]].min() >= np.sort(margin[mine])[len(mine) // 2 - 1]


def test_replay_loss_weight(data):
    """L = L_cls + lambda * L_replay, each a mean over its own rows."""
    plain, _ = DART(replay=False).select(data)
    rows, w = DART(replay_lambda=0.5, weighting=False).select(data)
    n, b = len(plain), len(rows) - len(plain)
    assert w[n:].sum() / n == pytest.approx(0.5) and b > 0


def test_year_is_normalized_over_the_training_years(train):
    year = DARTVTC().fit(train.content, train.label, train.year).fitted_._year([2019, 2024, 2025])
    assert year.ravel().tolist() == pytest.approx([0, 1, 1.2])


@pytest.mark.parametrize("method, expected", [(DART(), 53.87), (DART(year_aware=False), 49.82), (DART(replay=False), 53.22),
                                              (DART(weighting=False), 51.83)])
def test_results_do_not_change(df, method, expected):
    """Macro-F1 of version 1.0.0 on the synthetic data. If this fails, the method itself has changed."""
    r = benchmark(df, {"dart": method}, targets=[2025], verbose=False)
    assert r.scores.macro_f1[0] == pytest.approx(expected, abs=0.5)


# ---------------------------------------------------------------- every registered part
@pytest.mark.parametrize("name", available("signal"))
def test_signal(data, name):
    t = drift_table(data, {name: 1.0})
    assert np.isfinite(t.weight).all() and t[name].between(0, 1).all()


@pytest.mark.parametrize("name", available("replay"))
def test_replay(data, name):
    size = len(data) // 10
    r, again = get("replay", name)(data, size, 7), get("replay", name)(data, size, 7)
    assert 0 < len(r) <= size and np.array_equal(r, again) and r.min() >= 0 and r.max() < len(data)


@pytest.mark.parametrize("name", available("time"))
def test_time_feature(train, name):
    periods = np.unique(train.year)
    r = np.asarray(get("time", name)(np.array([2019, 2024, 2025]), periods), float).reshape(3, -1)
    assert np.isfinite(r).all() and not np.array_equal(r[0], r[1])
    if name != "linear":
        assert np.array_equal(r[1], r[2])                                       # the future counts as the last period
    m = DARTVTC(year_aware=name).fit(train.content, train.label, train.year)
    assert len(m.predict(["w1 w2"], [2025])) == 1


def test_own_time_feature(train):
    m = DARTVTC(year_aware=lambda time, periods: np.column_stack([time >= 2022, time >= 2024]))
    assert m.fit(train.content, train.label, train.year).score(train.content, train.label, train.year) > 0.5


@pytest.mark.parametrize("name", available("method"))
def test_method(data, name):
    rows, w = get("method", name)().select(data)
    assert len(rows) == len(w) > 0 and np.isfinite(w).all() and (w >= 0).all()
    assert set(data.y[rows]) == set(data.y)


@pytest.mark.parametrize("name", [m for m in available("model") if m not in NEEDS_DOWNLOAD])
def test_model_learns_and_uses_the_weights(name):
    if name == "xgboost":
        pytest.importorskip("xgboost")
    x, y = np.tile([[1.0, 0.0], [0.0, 1.0]], (100, 1)), np.tile([0, 1], 100)
    m = build_model(name, 0)
    m.fit(x, y, np.ones(200), np.zeros(200))
    assert (m.predict(x, np.zeros(200)) == y).all()
    same = np.ones((200, 2))
    for favored in (0, 1):                                    # identical texts: the label with the weight must win
        m = build_model(name, 0)
        m.fit(same, y, np.where(y == favored, 1.0, 0.01), None)
        assert (m.predict(same, None) == favored).all()


# ---------------------------------------------------------------- comparison
def test_benchmark(df):
    class Majority:
        def fit(self, texts, y, time):
            self.y = pd.Series(y).mode()[0]

        def predict(self, texts, time):
            return [self.y] * len(texts)
    r = benchmark(df, ["static", "dart"], ["svm", "nb"], systems={"majority": Majority()}, random_split=True, verbose=False)
    t = r.table()
    assert len(r.scores) == 3 * (2 * 2 + 1) and t.loc[("svm", "static"), "gain"] == 0
    assert t.loc[("majority", "majority"), "mean"] < t.loc[("svm", "static"), "mean"]
    c = r.compare().set_index("model")
    assert c.loc["svm", "difference"] == pytest.approx(t.loc[("svm", "dart"), "gain"])
    assert (c.low <= c.difference).all() and (c.difference <= c.high).all()


def test_the_test_period_does_not_influence_training(df):
    changed = df.copy()
    changed.loc[changed.year == 2025, "content"] = "w1 w2 w3"
    a, b = (TemporalClassifier("dart").fit(*d[d.year < 2025][["content", "label", "year"]].T.values[:2],
                                           d[d.year < 2025].year) for d in (df, changed))
    assert np.array_equal(a.predict(df.content, df.year), b.predict(df.content, df.year))


def test_example_runs():
    r = benchmark(example.toy_news(60), ["static", "last_period_twice"], targets=[2025], verbose=False)
    assert len(r.scores) == 2


# ---------------------------------------------------------------- general use
def test_lists_dates_and_other_classifier(train):
    months = to_period(pd.to_datetime(train.year.astype(str) + "-03-01"), "M").tolist()
    m = clone(DARTVTC(model=LogisticRegression(max_iter=1000))).fit(train.content.tolist(), train.label.tolist(), months)
    assert m.score(train.content.tolist(), train.label.tolist(), months) > 0.5


def test_embeddings(train):
    e = np.random.RandomState(0).normal(size=(len(train), 8))
    m = DARTVTC(features="passthrough", signals={"lexical_cosine": 1.0}).fit(e, train.label, train.year)
    assert len(m.predict(e, train.year)) == len(e)
    with pytest.raises(ValueError, match="lexical_cosine"):
        DARTVTC(features="passthrough").fit(e, train.label, train.year)


def test_dart_samples(data):
    rows, w = dart_samples(data.x, data.y, data.time)
    assert len(rows) == len(w) > len(data)


def test_new_label_and_one_period(train):
    y = np.where(train.year < 2024, "old", np.where(train.label == "A", "new", "old"))
    DARTVTC().fit(train.content, y, train.year)
    one = train[train.year == 2020]
    with pytest.warns(UserWarning, match="only one time period"):
        DARTVTC().fit(one.content, one.label, one.year)


# ---------------------------------------------------------------- wrong input: the message must say what to fix
@pytest.mark.parametrize("change, message", [
    (lambda d: dict(X=[None] + d.content.tolist()[1:]), "X has 1 missing"),
    (lambda d: dict(X=d.content[1:]), "but y has"),
    (lambda d: dict(y=[float("nan")] + d.label.tolist()[1:]), "y has 1 missing"),
    (lambda d: dict(y=["A"] * len(d)), "at least two classes"),
    (lambda d: dict(time=[float("nan")] + d.year.tolist()[1:]), "time has 1 missing"),
    (lambda d: dict(time=d.year.astype(str)), "to_period"),
    (lambda d: dict(replay_frac=10), "between 0 and 1"),
    (lambda d: dict(w_min=3), "w_min <= w_max"),
    (lambda d: dict(features="tfdif"), "features must be"),
    (lambda d: dict(model="svn"), "available: "),
    (lambda d: dict(replay="randm"), "available: "),
    (lambda d: dict(model=KNeighborsClassifier()), "sample_weight"),
])
def test_wrong_input(train, change, message):
    c = change(train)
    X, y, time = (c.pop(k, v) for k, v in (("X", train.content), ("y", train.label), ("time", train.year)))
    with pytest.raises(ValueError, match=message):
        DARTVTC(**c).fit(X, y, time)


def test_wrong_input_to_predict(train):
    m = DARTVTC().fit(train.content, train.label, train.year)
    with pytest.raises(ValueError, match="list of texts"):
        m.predict("one text", [2025])
    with pytest.raises(ValueError, match="time is required"):
        m.predict(["one text"])


def test_a_name_can_be_used_once():
    with pytest.raises(ValueError, match="already exists"):
        register("method", "dart")(KNeighborsClassifier)


def test_scores_agree_with_scikit_learn():
    assert scores([0, 1, 1], [0, 1, 0])["macro_f1"] == pytest.approx(100 * f1_score([0, 1, 1], [0, 1, 0], average="macro"))


# ---------------------------------------------------------------- descriptions
def everything():
    """Every function, class and method of the library: (name, object)."""
    for module in ("core", "methods", "models", "classifier", "benchmark", "registry"):
        m = importlib.import_module(f"dart_vtc.{module}")
        for name, part in vars(m).items():
            if getattr(part, "__module__", None) != m.__name__:
                continue
            yield f"{module}.{name}", part
            if inspect.isclass(part):
                for key, member in vars(part).items():
                    member = getattr(member, "__func__", None) or getattr(member, "func", None) or getattr(member, "fget", None) or member
                    if inspect.isfunction(member) and (not key.startswith("__") or key == "__len__"):
                        yield f"{module}.{name}.{key}", member


@pytest.mark.parametrize("name, part", list(everything()), ids=lambda v: v if isinstance(v, str) else "")
def test_is_described(name, part):
    """What it does, every parameter, and what it returns."""
    text = inspect.getdoc(part)
    assert text, f"{name} has no description"
    inputs = [p for p in inspect.signature(part).parameters if p not in ("self", "cls", "args", "kwargs")]
    if not inputs:
        return
    assert "Parameters\n----------" in text, f"{name}: the section Parameters is missing"
    missing = [p for p in inputs if not re.search(rf"\b{re.escape(p)}\b", text.split("Parameters\n----------")[1])]
    assert not missing, f"{name} does not describe {missing}"
    returns = inspect.signature(part).return_annotation if inspect.isfunction(part) else "None"
    if returns not in ("None", inspect.Signature.empty):
        assert "Returns\n-------" in text, f"{name}: the section Returns is missing"


@pytest.mark.parametrize("kind", ["signal", "replay", "time", "model", "method"])
def test_describe(capsys, kind):
    for name in available(kind):
        describe(kind, name, code=True)
        out = capsys.readouterr().out
        assert name in out and "no description" not in out and ("def " in out or "class " in out)
