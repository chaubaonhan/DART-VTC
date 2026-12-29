<div align="center">

# DART-VTC

### Drift-Aware Replay and Temporal Adaptation for Text Classification

A small Python library for text classifiers that keep working when topics and words change over time.<br>Every part can be read, exchanged and improved.

[![PyPI](https://img.shields.io/pypi/v/dart-vtc?logo=pypi&logoColor=white)](https://pypi.org/project/dart-vtc/)
[![tests](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml/badge.svg)](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PACLIC_40-2E8B57)](https://paclic2026.github.io/)

[Install](#install) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Exchange a part](#exchange-a-part) · [Write your own part](#write-your-own-part) · [Compare](#compare-methods) · [Read the code](#read-the-code) · [Citation](#citation)

</div>

## Install

```bash
pip install dart-vtc
```

Transformers such as PhoBERT also need `pip install torch transformers` and a GPU. Everything else runs on a CPU.

## Quick start

You need texts, their labels, and the period of each text (a year, or any whole number). Any language works; Vietnamese texts should be word-segmented.

```python
from dart_vtc import DARTVTC

texts  = ["goal match team", "team wins match", "bank stock price", "stock price falls"] * 3
labels = ["sport", "sport", "money", "money"] * 3
years  = [2020] * 4 + [2021] * 4 + [2022] * 4

model = DARTVTC().fit(texts, labels, time=years)
print(model.predict(["match goal", "bank price"], time=[2023, 2023]))    # ['sport' 'money']
print(model.drift_table())                                               # why each text got its weight
```

With dates, choose the period yourself: `to_period(dates, "Y")`, `"Q"` for quarters or `"M"` for months.

## How it works

<p align="center"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/pipeline.png" alt="DART-VTC analyzes temporal drift in the training years, then trains with drift-aware weights, a replay buffer and a time feature." width="860"></p>

| Step | What happens | Input → output | Code |
|:--|:--|:--|:--|
| 1. Drift signals | measure how much each label changed in each period | training data → a number per (period, label) | `core.label_shift`, `core.lexical_jsd`, `core.confusion` |
| 2. Weights | texts of unstable labels count more | signals → `clip(1 + score, 0.7, 2.0)` | `core.drift_table` |
| 3. Replay | typical and difficult old texts are shown again | training data → row numbers | `core.prototype_boundary` |
| 4. Time feature | the model is told the period of a text | periods → numbers | `core.linear` |
| 5. Model | a linear SVM on TF-IDF is trained on all this | rows, weights → classifier | `models.svm` |

## Exchange a part

```python
from dart_vtc import DARTVTC, EncoderModel

DARTVTC(model="logreg")                                             # another model
DARTVTC(model=EncoderModel("vinai/phobert-base-v2"))                # a transformer
DARTVTC(signals={"label_shift": 0.5, "confusion": 0.5})             # other drift signals
DARTVTC(weighting=lambda table: 1 + table.score ** 2)               # another weight formula
DARTVTC(replay="random")                                            # another replay strategy
DARTVTC(year_aware="clip")                                          # another time feature
DARTVTC(replay=False, year_aware=False)                             # switch parts off
```

| Part | Parameter | Names |
|:--|:--|:--|
| Model | `model` | `svm`, `logreg`, `sgd`, `nb`, `xgboost`, `phobert`, or any scikit-learn classifier |
| Drift signal | `signals` | `label_shift`, `lexical_jsd`, `lexical_cosine`, `confusion` |
| Replay | `replay` | `prototype_boundary`, `random` |
| Time feature | `year_aware` | `linear`, `clip`, `onehot` |
| Text features | `features` | `tfidf`, any scikit-learn vectorizer, `passthrough` for embeddings |

`available()` lists the names; `describe("replay", "random")` explains one.

## Write your own part

A part is a small function. `data` holds the training periods: `data.x` (features), `data.y` (labels), `data.time`, `data.periods`, `data.labels` and `data.groups` (the rows of each period and label).

| Part | Write | Return |
|:--|:--|:--|
| Drift signal | `f(data)` | `{(period, label): number}` |
| Replay | `f(data, size, seed)` | row numbers |
| Time feature | `f(time, periods)` | one number or one row per text |
| Weight formula | `f(table)` | one weight per row of the drift table |
| Model | a class with `fit(x, y, weight, year)` and `predict(x, year)` | labels |
| Method | a class with `select(data)` | row numbers and weights |

```python
import numpy as np
from dart_vtc import DARTVTC

def rare_label(data):
    """Labels with few texts in a period get a higher score."""
    return {pair: -np.log(len(rows)) for pair, rows in data.groups.items()}

def recent_first(data, size, seed):
    """Replay random texts, recent ones more often."""
    p = 0.5 ** (data.periods[-1] - data.time)
    return np.random.default_rng(seed).choice(len(data), size, replace=False, p=p / p.sum())

model = DARTVTC(signals={"confusion": 0.5, "rare_label": (rare_label, 0.5)}, replay=recent_first)
```

[`examples/new_parts.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/examples/new_parts.py) is a complete program to copy and change.

## Compare methods

`benchmark` trains on the past and predicts the next period, for every method and model. `df` has the columns `content`, `label` and `year`.

```python
from dart_vtc import DART, benchmark

result = benchmark(df, methods={"static": "static", "recency": "recency", "DART": "dart", "mine": DART(replay=recent_first)},
                   models=["svm", "logreg"])
print(result.table())            # macro-F1 per period, mean, gain over the static method
print(result.compare("all"))     # each difference with a 95% interval
```

| Method | What it does |
|:--|:--|
| `static` | all past texts, equal weights |
| `window` | only the last periods |
| `recency` | older texts count less |
| `year` | static, with the time feature |
| `replay` | static, with a random replay buffer |
| `twf` | weights learned from how long terms stay stable, after [Salles et al. (2010)](https://doi.org/10.1145/1835449.1835502) |
| `cts` | copies texts into rare label-period pairs, after [Salles et al.](https://periodicos.ufmg.br/index.php/jidm/article/view/141) |
| `dart` | DART-VTC |

`twf` and `cts` are our own implementations, not the authors' code.

> **Which one is best depends on the data and the model.** Always compare with `static` and `recency`, try `year_aware=False`, and choose settings on an earlier period than the one you report.

## Read the code

After `pip install`, everything can be read inside Python:

```python
import dart_vtc
from dart_vtc import DARTVTC, available, describe

help(dart_vtc)                                   # overview
help(DARTVTC)                                    # all parameters, with examples
available()                                      # names of all parts
describe("signal", "confusion")                  # what a part does, its input and output
describe("signal", "confusion", code=True)       # and its source code
print(dart_vtc.__file__)                         # the folder with the code
```

```
dart_vtc/
├── core.py          drift signals, drift table, time features, replay
├── methods.py       DART and the methods to compare with
├── models.py        SVM, other scikit-learn models, transformers
├── classifier.py    DARTVTC: fit and predict
├── benchmark.py     evaluation on future periods
└── registry.py      names of the parts
```

Every function says what it does, what it receives and what it returns; the main parts also say how they could be improved.

## Contribute

New signals, replay strategies, models and comparisons are welcome, negative results too: see [CONTRIBUTING.md](https://github.com/chaubaonhan/DART-VTC/blob/main/CONTRIBUTING.md). Found a bug? Open an [issue](https://github.com/chaubaonhan/DART-VTC/issues/new/choose). Changes are listed in the [changelog](https://github.com/chaubaonhan/DART-VTC/blob/main/CHANGELOG.md).

## Citation

If you use this library, please cite the paper that introduced the method:

```bibtex
@inproceedings{chau2026dartvtc,
  title     = {{DART-VTC}: Drift-Aware Replay and Temporal Adaptation for
               Large-Scale {V}ietnamese Topic Classification},
  author    = {Chau, Bao Nhan and Tran, Tam Khoi and Tran, Phuoc},
  booktitle = {Proceedings of the 40th Pacific Asia Conference on Language,
               Information and Computation (PACLIC 40)},
  address   = {Taipei, Taiwan},
  year      = {2026}
}
```

## Authors and license

Developed and maintained by **Bao Nhan Chau** ([ORCID](https://orcid.org/0009-0009-5027-314X)). The method was introduced in the paper with Tam Khoi Tran and Phuoc Tran.

Contact: Bao Nhan Chau, 522h0093@student.tdtu.edu.vn · Phuoc Tran (corresponding author of the paper), tranthanhphuoc@tdtu.edu.vn

[MIT License](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)
