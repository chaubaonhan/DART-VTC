<div align="center">

# DART-VTC

### Drift-Aware Replay and Temporal Adaptation<br>for Large-Scale Vietnamese Topic Classification

**Bao Nhan Chau**<sup>1</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-5027-314X) &nbsp;·&nbsp; **Tam Khoi Tran**<sup>1</sup> &nbsp;·&nbsp; **Phuoc Tran**<sup>2,✉</sup> [![ORCID](https://img.shields.io/badge/ORCID-iD-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-0793-9590)

<sup>1</sup> Faculty of Information Technology, Ton Duc Thang University, Vietnam<br>
<sup>2</sup> Natural Language Processing and Knowledge Discovery Research Group,<br>Faculty of Information Technology, Ton Duc Thang University, Vietnam

[![PACLIC 40](https://img.shields.io/badge/PACLIC_40-Accepted-2E8B57?style=for-the-badge)](https://paclic2026.github.io/)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-1F5FA8?style=for-the-badge)](#-citation)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PhoBERT](https://img.shields.io/badge/🤗_Baseline-PhoBERT-FFD21E)](https://huggingface.co/vinai/phobert-base-v2)

[Citation](#-citation) · [Introduction](#-introduction) · [Results](#-results) · [Installation](#%EF%B8%8F-installation) · [Usage](#-usage) · [Build on it](#-build-on-dart-vtc) · [Data](#-data)

</div>

> [!NOTE]
> 📝 **This paper was accepted at [PACLIC 40](https://paclic2026.github.io/)**, the 40th Pacific Asia Conference on Language, Information and Computation (Taipei, December 2026). The paper file is not distributed here.

**Research areas:** Natural Language Processing · Text Classification · Temporal Adaptation

**Keywords:** `temporal drift` `topic classification` `experience replay` `sample weighting` `chronological evaluation` `Vietnamese`

## 📌 Citation

> [!TIP]
> **If you use this code or the results, please cite our paper.** Copy the BibTeX below, or use GitHub's **“Cite this repository”** button in the sidebar.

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

<details>
<summary><b>Dataset BN-VN3S (IEEE Access, 2026)</b></summary>
<br>

```bibtex
@article{chau2026bnvn3s,
  author  = {Chau, Bao Nhan and Duong, Dat and Tran, Phuoc},
  title   = {A Large-Scale {V}ietnamese News Dataset for Text Classification: Construction and Evaluation},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {109797--109808},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3711994}
}
```

</details>

## 📖 Introduction

News classifiers are usually tested on a random split, but they are used on articles written **after** the training data. Events, names and topic shares change, so a random split can look too good.

We train on past years of Vietnamese news and test on the next year (2023, 2024 and 2025), over **ten topics and three news sites**. DART-VTC adapts the classifier with three parts:

<p align="center"><img src="assets/pipeline.png" alt="Top: a static classifier trained on historical data loses accuracy on future documents. Bottom: DART-VTC analyzes temporal drift, then trains with drift-aware weights, a replay buffer and year-aware features." width="900"></p>

| Part | What it does |
|:--|:--|
| **Year feature** | adds the publication year to the TF-IDF features |
| **Replay buffer** | shows the classifier earlier years again, balanced by year and topic |
| **Drift-aware weights** | gives more weight to topics and years with label shift, lexical drift or confusion |

## 📊 Results

Macro-F1 (%) **as reported in the paper**.

| Method | Random split | 2023 | 2024 | 2025 | Average | Drop | Δ static | Recovery |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| *Static baselines* | | | | | | | | |
| TF-IDF + Linear SVM | **92.58** | 90.80 | 91.82 | 90.69 | 91.10 | 1.48 | – | – |
| fastText | 92.25 | 89.90 | 91.17 | 90.15 | 90.41 | 1.84 | – | – |
| PhoBERT | 89.98 | 87.60 | 88.29 | 87.11 | 87.67 | 2.31 | – | – |
| *Temporal adaptation* | | | | | | | | |
| DART-VTC w/o year feature | – | 90.37 | 91.21 | 90.22 | 90.60 | 1.98 | −0.50 | −33.78% |
| DART-VTC w/o replay | – | 90.42 | 91.32 | 90.31 | 90.68 | 1.90 | −0.42 | −28.38% |
| DART-VTC w/o weighting | – | 90.46 | 91.34 | 90.38 | 90.73 | 1.85 | −0.37 | −25.00% |
| **DART-VTC** | – | **91.50** | **92.10** | **91.48** | **91.69** | **0.89** | **+0.59** | **+40.00%** |

<sub>*Drop*: random-split score minus the average over the three future years; the DART-VTC rows use the random-split score of the SVM. *Δ static*: difference from TF-IDF + Linear SVM. *Recovery*: share of the static SVM's drop that is recovered.</sub>

## 🛠️ Installation

```bash
git clone https://github.com/chaubaonhan/DART-VTC.git
cd DART-VTC

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Usage

```bash
# 1. clean and segment the articles
python prepare_data.py --input articles.parquet --stopwords vietnamese-stopwords.txt --output news.parquet

# 2. DART-VTC and its three ablations on 2023, 2024 and 2025 (CPU)
python run_dart.py --data news.parquet

# 3. other temporal methods and models
python run_benchmark.py --data news.parquet --methods static recency twf cts dart --models svm logreg

# 4. static baselines of the paper
python run_static.py --model svm      --data news.parquet
python run_static.py --model fasttext --data news.parquet
python run_static.py --model phobert  --data news.parquet    # needs a GPU
```

`run_dart.py` prints the scores and writes them to `outputs/dart.csv`. The code follows the description of the method in the paper; `run_dart.py --as-released` runs the parts of the first public code (cosine distance, random replay, year × 5).

<details>
<summary><b>Settings in the code</b></summary>
<br>

| Setting | Value |
|:--|:--|
| Text | lowercased, without punctuation, digits and stop words, segmented with `underthesea`, at least 50 tokens |
| Classifier | TF-IDF (1–2-grams, 200,000 features, `min_df` 2, sublinear TF) and `LinearSVC` with C = 1 |
| Year feature | year normalized over the training years, one more feature |
| Replay | 10% of the training set, balanced by year and topic: half prototypes (closest to the centroid), half boundary examples (smallest margin) |
| Sample weight | 1 + 0.3 × label shift + 0.4 × lexical drift + 0.3 × confusion, clipped to [0.7, 2.0] |
| Lexical drift | Jensen-Shannon divergence between the TF-IDF term distributions of a topic in consecutive years |
| fastText | learning rate 0.5, 15 epochs, word bigrams, 300 dimensions |
| PhoBERT | `vinai/phobert-base-v2` with LoRA (r = 8, α = 16), maximum length 128, 3 epochs, learning rate 1e-5 |
| Seed | 42 |

</details>

## 🧩 Build on DART-VTC

```bash
pip install git+https://github.com/chaubaonhan/DART-VTC.git
```

You need texts, labels and the time of each text. Any language, label set and time unit works.

```python
from dart_vtc import DARTVTC, to_period

model = DARTVTC().fit(train_texts, train_labels, time=train_years)      # the method of the paper
pred = model.predict(test_texts, time=test_years)

months = to_period(train_dates, "M")                                    # drift by month, quarter ("Q") or year ("Y")
```

**DART is the core, everything around it can be exchanged:**

| Part | Default | Exchange it |
|:--|:--|:--|
| Model | linear SVM | `DARTVTC(model="logreg")`, `"nb"`, `"sgd"`, `"xgboost"`, `"phobert"`, any scikit-learn classifier, `EncoderModel("uitnlp/CafeBERT")` |
| Drift signals | label shift 0.3, lexical drift 0.4, confusion 0.3 | `DARTVTC(signals={"label_shift": 0.5, "confusion": 0.5})` or your own function |
| Weights | clip(1 + score, 0.7, 2.0) | `DARTVTC(weighting=function)`, or `False` |
| Replay | prototypes and boundary examples | `DARTVTC(replay="random")`, your own function, or `False` |
| Year feature | normalized year | `DARTVTC(year_aware="clip")` (the future counts as the last training year), `"onehot"`, your own function, or `False` |
| Text features | TF-IDF | `DARTVTC(features=vectorizer)`, or `"passthrough"` for embeddings |

`"phobert"` and other encoders need `pip install torch transformers` and a GPU.

**Compare temporal methods.** Each target period is predicted by models trained on the periods before it:

```python
from dart_vtc import DART, benchmark

result = benchmark(df, methods={"static": "static", "recency": "recency", "twf": "twf", "dart": "dart",
                                "my DART": DART(replay=my_replay)},
                   models=["svm", "logreg"], systems={"my network": MyNetwork()})
result.table()            # macro-F1 per period, mean, gain over the static method
result.compare("all")     # difference to the static method with a 95% interval
```

| Method | What it does |
|:--|:--|
| `static` | all past texts, equal weights |
| `window` | only the last periods |
| `recency` | older texts count less |
| `year` | static, with the period as a feature |
| `replay` | static, with a random balanced replay buffer |
| `twf` | weight by distance in time, after the temporal weighting function of [Salles et al. (2010)](https://doi.org/10.1145/1835449.1835502) |
| `cts` | fills rare label-period pairs from neighboring periods, after [the cascaded temporal smoothing of Salles et al.](https://periodicos.ufmg.br/index.php/jidm/article/view/141) |
| `dart` | the method of the paper |

`twf` and `cts` are our own implementations, adapted to training on the past and testing on the future; they are not the authors' code. A complete system with its own training loop goes into `systems`.

**Add your own part.** [`examples/new_parts.py`](examples/new_parts.py) shows a new signal, replay strategy and method in a few lines; [CONTRIBUTING.md](CONTRIBUTING.md) says how to add it to this repository. Negative results are welcome.

> The gain of a temporal method depends on the data and the model. Always report the static method next to it, check `year_aware=False` too, and do not tune on the target period.

**Found a bug?** Open an [issue](https://github.com/chaubaonhan/DART-VTC/issues/new/choose) with the output of `dart_vtc.show_versions()` and a short example. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## 📂 Data

The experiments use **BN-VN3S** ([Chau et al., IEEE Access, 2026](https://doi.org/10.1109/ACCESS.2026.3711994)): Vietnamese news from VnExpress, VietNamNet and Dân Trí, 2019 to 2025.

<p align="center">
<img src="assets/year_distribution.png" alt="Number of articles per topic and year, 2019 to 2025" width="560">
<img src="assets/source_distribution.png" alt="Share of articles by source: VietNamNet 40.3%, VnExpress 35.5%, Dân Trí 24.2%" width="300">
</p>

| ID | Topic | Articles | Avg. words | Train | Dev | Test |
|:-:|:--|--:|--:|--:|--:|--:|
| 1 | Education | 59,796 | 255.45 | 47,837 | 5,979 | 5,980 |
| 2 | Entertainment | 90,791 | 244.03 | 72,633 | 9,079 | 9,079 |
| 3 | Business | 126,006 | 274.22 | 100,805 | 12,600 | 12,601 |
| 4 | Law | 68,792 | 182.23 | 55,034 | 6,879 | 6,879 |
| 5 | Health | 99,430 | 244.37 | 79,544 | 9,943 | 9,943 |
| 6 | World | 137,909 | 201.52 | 110,327 | 13,791 | 13,791 |
| 7 | Sports | 124,393 | 200.57 | 99,514 | 12,439 | 12,440 |
| 8 | Politics | 137,475 | 225.36 | 109,980 | 13,747 | 13,748 |
| 9 | Automotive | 47,310 | 231.71 | 37,848 | 4,731 | 4,731 |
| 10 | Lifestyle | 54,794 | 261.16 | 43,835 | 5,479 | 5,480 |
| | **Total** | **946,696** | | **757,357** | **94,667** | **94,672** |

<sub>Train, dev and test are the sizes of the random split. The IDs are the labels in the chart.</sub>

The articles belong to their publishers and are **not** redistributed here. `prepare_data.py` reads a Parquet file with the columns `text`, `label` and `date` (any format that contains the four-digit year).

## 🗂️ Repository structure

```
DART-VTC/
├── dart_vtc/
│   ├── core.py          the DART core: drift signals, weights, replay
│   ├── methods.py       DART and the temporal methods to compare with
│   ├── models.py        SVM and the other models
│   ├── classifier.py    DARTVTC: fit and predict
│   ├── benchmark.py     evaluation on future periods
│   └── registry.py      names of the exchangeable parts
├── run_dart.py          experiment of the paper: DART-VTC and its three ablations
├── run_benchmark.py     methods x models on future periods
├── run_static.py        static baselines of the paper: SVM, fastText, PhoBERT
├── prepare_data.py      cleaning and word segmentation
├── examples/            how to add your own part
├── tests/               run with `pytest`
└── assets/              figures of this page
```

## 📬 Contact

Bao Nhan Chau, 522h0093@student.tdtu.edu.vn · Phuoc Tran (corresponding author), tranthanhphuoc@tdtu.edu.vn

## 📄 License

The code is released under the [MIT License](LICENSE). The license does not cover the news articles, which remain the property of their publishers.
