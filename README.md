<div align="center">

# DART-VTC

### Drift-Aware Replay and Temporal Adaptation for Text Classification

A small Python library for text classifiers that keep working when topics and words change over time.<br>Every part can be read, exchanged and improved.

🇬🇧 **English** &nbsp;|&nbsp; 🇻🇳 [Tiếng Việt](https://github.com/chaubaonhan/DART-VTC/blob/main/README.vi.md)

[![PyPI](https://img.shields.io/pypi/v/dart-vtc?logo=pypi&logoColor=white&label=PyPI&color=3775A9&cacheSeconds=600)](https://pypi.org/project/dart-vtc/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb)
[![tests](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml/badge.svg)](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PACLIC_40-2E8B57?logo=readthedocs&logoColor=white)](https://paclic2026.github.io/)

<a href="#install"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/install.svg" width="172" height="38" alt="Install"></a>
<a href="#quick-start"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/start.svg" width="172" height="38" alt="Quick start"></a>
<a href="#learn"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/learn.svg" width="172" height="38" alt="Learn in Colab"></a>
<a href="#how-it-works"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/how.svg" width="172" height="38" alt="How it works"></a>
<br>
<a href="#exchange-a-part"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/exchange.svg" width="172" height="38" alt="Exchange a part"></a>
<a href="#write-your-own-part"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/write.svg" width="172" height="38" alt="Write a part"></a>
<a href="#compare-methods"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/compare.svg" width="172" height="38" alt="Compare"></a>
<a href="#read-the-code"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/code.svg" width="172" height="38" alt="Read the code"></a>

</div>

<a id="install"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/install.svg" width="24" height="24" align="absmiddle" alt=""> Install

```bash
pip install dart-vtc
```

Transformers such as PhoBERT also need `pip install torch transformers` and a GPU. Everything else runs on a CPU.

<a id="quick-start"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/start.svg" width="24" height="24" align="absmiddle" alt=""> Quick start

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

<a id="learn"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/learn.svg" width="24" height="24" align="absmiddle" alt=""> Learn in Colab

One notebook opens every function of the library: **the full code, what happens inside, and what comes out**. At the end you improve DART yourself: remove a part, add an idea, and test it fairly. The results are saved in it, so you can read it without running anything.

| Language | Run it | Only read it |
|:--|:--|:--|
| 🇬🇧 English | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb) | [view on GitHub](https://github.com/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb) |
| 🇻🇳 Tiếng Việt | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb) | [view on GitHub](https://github.com/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb) |

<a id="how-it-works"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/how.svg" width="24" height="24" align="absmiddle" alt=""> How it works

<p align="center"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/pipeline.png" alt="DART-VTC analyzes temporal drift in the training years, then trains with drift-aware weights, a replay buffer and a time feature." width="860"></p>

| Step | What happens | Input → output | Code |
|:--|:--|:--|:--|
| 1. Drift signals | measure how much each label changed in each period | training data → a number per (period, label) | `core.label_shift`, `core.lexical_jsd`, `core.confusion` |
| 2. Weights | texts of unstable labels count more | signals → `clip(1 + score, 0.7, 2.0)` | `core.drift_table` |
| 3. Replay | typical and difficult old texts are shown again | training data → row numbers | `core.prototype_boundary` |
| 4. Time feature | the model is told the period of a text | periods → numbers | `core.linear` |
| 5. Model | a linear SVM on TF-IDF is trained on all this | rows, weights → classifier | `models.svm` |

<a id="exchange-a-part"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/exchange.svg" width="24" height="24" align="absmiddle" alt=""> Exchange a part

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

<a id="write-your-own-part"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/write.svg" width="24" height="24" align="absmiddle" alt=""> Write your own part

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

<a id="compare-methods"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/compare.svg" width="24" height="24" align="absmiddle" alt=""> Compare methods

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

<a id="read-the-code"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/code.svg" width="24" height="24" align="absmiddle" alt=""> Read the code

Start with these three files, in this order:

| | File | What is in it |
|:--|:--|:--|
| 1 | [`core.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/core.py) | drift signals, weights, replay, time feature |
| 2 | [`methods.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/methods.py) | how DART puts them together, and the methods to compare with |
| 3 | [`models.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/models.py) | SVM, other scikit-learn models, PhoBERT and other transformers |
| | [`classifier.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/classifier.py) | `DARTVTC`: fit and predict |
| | [`benchmark.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/benchmark.py) | evaluation on future periods |
| | [`registry.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/registry.py) | names of the parts |

Every function says what it does, what it receives and what it returns; the main parts also say how they could be improved. You can read all this inside Python, too:

```python
import dart_vtc
from dart_vtc import DARTVTC, available, describe

available()                                      # names of all parts
describe("signal", "confusion")                  # what a part does, its input and output
describe("signal", "confusion", code=True)       # and its source code
help(DARTVTC)                                    # all parameters, with examples
print(dart_vtc.__file__)                         # the folder with the code
```

<a id="contribute"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/contribute.svg" width="24" height="24" align="absmiddle" alt=""> Contribute

New signals, replay strategies, models and comparisons are welcome, negative results too: see [CONTRIBUTING.md](https://github.com/chaubaonhan/DART-VTC/blob/main/CONTRIBUTING.md). Found a bug? Open an [issue](https://github.com/chaubaonhan/DART-VTC/issues/new/choose). Changes are listed in the [changelog](https://github.com/chaubaonhan/DART-VTC/blob/main/CHANGELOG.md).

<a id="citation"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/cite.svg" width="24" height="24" align="absmiddle" alt=""> Citation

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

<a id="authors"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/authors.svg" width="24" height="24" align="absmiddle" alt=""> Authors and license

Developed and maintained by **Bao Nhan Chau**. The method was introduced in the paper with Tam Khoi Tran and Phuoc Tran.

- **Bao Nhan Chau**, chaubaonhan89@gmail.com
- **Phuoc Tran** (corresponding author of the paper), tranthanhphuoc@tdtu.edu.vn

<div align="center">

---

[![GitHub](https://img.shields.io/badge/GitHub-DART--VTC-181717?logo=github&logoColor=white)](https://github.com/chaubaonhan/DART-VTC)
[![PyPI](https://img.shields.io/badge/PyPI-dart--vtc-3775A9?logo=pypi&logoColor=white)](https://pypi.org/project/dart-vtc/)
[![Colab](https://img.shields.io/badge/Colab-tutorial-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-Bao_Nhan_Chau-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-5027-314X)
[![Email](https://img.shields.io/badge/Email-contact-EA4335?logo=gmail&logoColor=white)](mailto:chaubaonhan89@gmail.com)
[![MIT](https://img.shields.io/badge/License-MIT-lightgrey)](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)

</div>
