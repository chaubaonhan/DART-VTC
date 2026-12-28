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

[Citation](#-citation) · [Introduction](#-introduction) · [Results](#-results) · [Installation](#%EF%B8%8F-installation) · [Usage](#-usage) · [Data](#-data)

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

# 3. static baselines
python run_static.py --model svm      --data news.parquet
python run_static.py --model fasttext --data news.parquet
python run_static.py --model phobert  --data news.parquet    # needs a GPU
```

`run_dart.py` prints the scores and writes them to `outputs/dart.csv`.

<details>
<summary><b>Settings in the code</b></summary>
<br>

| Setting | Value |
|:--|:--|
| Text | lowercased, without punctuation, digits and stop words, segmented with `underthesea`, at least 50 tokens |
| Classifier | TF-IDF (1–2-grams, 200,000 features, `min_df` 2, sublinear TF) and `LinearSVC` with C = 1 |
| Year feature | normalized year × 5 |
| Replay | 10% of the training set, drawn at random from the years before the last training year, balanced by year and topic |
| Sample weight | 1 + 0.3 × label shift + 0.4 × lexical drift + 0.3 × confusion, clipped to [0.7, 2.0] |
| Lexical drift | cosine distance between the TF-IDF centroids of a topic in consecutive years |
| fastText | learning rate 0.5, 15 epochs, word bigrams, 300 dimensions |
| PhoBERT | `vinai/phobert-base-v2` with LoRA (r = 8, α = 16), maximum length 128, 3 epochs, learning rate 1e-5 |
| Seed | 42 |

</details>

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
├── dart_vtc.py        drift scores, sample weights, replay buffer, training and evaluation
├── prepare_data.py    cleaning and word segmentation
├── run_dart.py        DART-VTC and its three ablations
├── run_static.py      static baselines: SVM, fastText, PhoBERT
└── assets/            figures of this page
```

## 📬 Contact

Bao Nhan Chau, 522h0093@student.tdtu.edu.vn · Phuoc Tran (corresponding author), tranthanhphuoc@tdtu.edu.vn

## 📄 License

The code is released under the [MIT License](LICENSE). The license does not cover the news articles, which remain the property of their publishers.
