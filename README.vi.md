<div align="center">

# DART-VTC

### Drift-Aware Replay and Temporal Adaptation for Text Classification

Thư viện Python nhỏ cho các bộ phân loại văn bản vẫn chạy tốt khi chủ đề và từ ngữ thay đổi theo thời gian.<br>Phần nào cũng đọc được, thay được và cải tiến được.

🇻🇳 **Tiếng Việt** &nbsp;|&nbsp; 🇬🇧 [English](https://github.com/chaubaonhan/DART-VTC/blob/main/README.md)

[![PyPI](https://img.shields.io/pypi/v/dart-vtc?logo=pypi&logoColor=white&label=PyPI&color=3775A9&cacheSeconds=600)](https://pypi.org/project/dart-vtc/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb)
[![tests](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml/badge.svg)](https://github.com/chaubaonhan/DART-VTC/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PACLIC_40-2E8B57?logo=readthedocs&logoColor=white)](https://paclic2026.github.io/)

<a href="#install"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/install.vi.svg" width="172" height="38" alt="Cài đặt"></a>
<a href="#quick-start"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/start.vi.svg" width="172" height="38" alt="Bắt đầu nhanh"></a>
<a href="#learn"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/learn.vi.svg" width="172" height="38" alt="Học trên Colab"></a>
<a href="#how-it-works"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/how.vi.svg" width="172" height="38" alt="Cách hoạt động"></a>
<br>
<a href="#exchange-a-part"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/exchange.vi.svg" width="172" height="38" alt="Thay một phần"></a>
<a href="#write-your-own-part"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/write.vi.svg" width="172" height="38" alt="Tự viết một phần"></a>
<a href="#compare-methods"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/compare.vi.svg" width="172" height="38" alt="So sánh"></a>
<a href="#read-the-code"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/nav/code.vi.svg" width="172" height="38" alt="Đọc code"></a>

</div>

<a id="install"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/install.svg" width="24" height="24" align="absmiddle" alt=""> Cài đặt

```bash
pip install dart-vtc
```

Các transformer như PhoBERT cần thêm `pip install torch transformers` và GPU. Những phần còn lại chạy trên CPU.

<a id="quick-start"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/start.svg" width="24" height="24" align="absmiddle" alt=""> Bắt đầu nhanh

Bạn cần văn bản, nhãn, và thời điểm của từng văn bản (năm, hoặc một số nguyên bất kỳ). Ngôn ngữ nào cũng dùng được; văn bản tiếng Việt nên được tách từ trước.

```python
from dart_vtc import DARTVTC

texts  = ["goal match team", "team wins match", "bank stock price", "stock price falls"] * 3
labels = ["sport", "sport", "money", "money"] * 3
years  = [2020] * 4 + [2021] * 4 + [2022] * 4

model = DARTVTC().fit(texts, labels, time=years)
print(model.predict(["match goal", "bank price"], time=[2023, 2023]))    # ['sport' 'money']
print(model.drift_table())                                               # vì sao mỗi văn bản có trọng số đó
```

Nếu có ngày tháng, bạn tự chọn đơn vị thời gian: `to_period(dates, "Y")` theo năm, `"Q"` theo quý, `"M"` theo tháng.

<a id="learn"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/learn.svg" width="24" height="24" align="absmiddle" alt=""> Học trên Colab

Một notebook mở từng hàm của thư viện cho bạn xem: **nguyên code, trong hàm có gì, chạy ra kết quả gì**. Cuối notebook, bạn tự cải tiến DART: bỏ một phần, thêm một ý tưởng, rồi kiểm tra công bằng. Kết quả đã lưu sẵn, không cần chạy cũng đọc được.

| Ngôn ngữ | Chạy thử | Chỉ đọc |
|:--|:--|:--|
| 🇬🇧 English | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb) | [xem trên GitHub](https://github.com/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour.ipynb) |
| 🇻🇳 Tiếng Việt | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb) | [xem trên GitHub](https://github.com/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb) |

<a id="how-it-works"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/how.svg" width="24" height="24" align="absmiddle" alt=""> Cách hoạt động

<p align="center"><img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/pipeline.png" alt="DART-VTC phân tích drift theo thời gian trong các năm huấn luyện, rồi huấn luyện với trọng số theo drift, bộ nhớ replay và đặc trưng thời gian." width="860"></p>

| Bước | Việc xảy ra | Đầu vào → đầu ra | Code |
|:--|:--|:--|:--|
| 1. Tín hiệu drift | đo mỗi nhãn thay đổi bao nhiêu trong từng năm | dữ liệu huấn luyện → một số cho mỗi (năm, nhãn) | `core.label_shift`, `core.lexical_jsd`, `core.confusion` |
| 2. Trọng số | văn bản của nhãn không ổn định được tính nhiều hơn | tín hiệu → `clip(1 + score, 0.7, 2.0)` | `core.drift_table` |
| 3. Replay | cho học lại các văn bản cũ điển hình và khó | dữ liệu huấn luyện → số dòng | `core.prototype_boundary` |
| 4. Đặc trưng thời gian | báo cho mô hình biết văn bản thuộc năm nào | năm → số | `core.linear` |
| 5. Mô hình | SVM tuyến tính trên TF-IDF học từ tất cả những thứ trên | dòng, trọng số → bộ phân loại | `models.svm` |

<a id="exchange-a-part"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/exchange.svg" width="24" height="24" align="absmiddle" alt=""> Thay một phần

```python
from dart_vtc import DARTVTC, EncoderModel

DARTVTC(model="logreg")                                             # mô hình khác
DARTVTC(model=EncoderModel("vinai/phobert-base-v2"))                # một transformer
DARTVTC(signals={"label_shift": 0.5, "confusion": 0.5})             # tín hiệu drift khác
DARTVTC(weighting=lambda table: 1 + table.score ** 2)               # công thức trọng số khác
DARTVTC(replay="random")                                            # chiến lược replay khác
DARTVTC(year_aware="clip")                                          # đặc trưng thời gian khác
DARTVTC(replay=False, year_aware=False)                             # tắt bớt các phần
```

| Phần | Tham số | Tên có sẵn |
|:--|:--|:--|
| Mô hình | `model` | `svm`, `logreg`, `sgd`, `nb`, `xgboost`, `phobert`, hoặc bộ phân loại scikit-learn bất kỳ |
| Tín hiệu drift | `signals` | `label_shift`, `lexical_jsd`, `lexical_cosine`, `confusion` |
| Replay | `replay` | `prototype_boundary`, `random` |
| Đặc trưng thời gian | `year_aware` | `linear`, `clip`, `onehot` |
| Đặc trưng văn bản | `features` | `tfidf`, vectorizer scikit-learn bất kỳ, `passthrough` cho embedding |

`available()` liệt kê các tên; `describe("replay", "random")` giải thích một phần.

<a id="write-your-own-part"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/write.svg" width="24" height="24" align="absmiddle" alt=""> Tự viết một phần

Mỗi phần là một hàm nhỏ. `data` chứa các năm huấn luyện: `data.x` (đặc trưng), `data.y` (nhãn), `data.time`, `data.periods`, `data.labels` và `data.groups` (các dòng của mỗi năm và nhãn).

| Phần | Bạn viết | Trả về |
|:--|:--|:--|
| Tín hiệu drift | `f(data)` | `{(năm, nhãn): số}` |
| Replay | `f(data, size, seed)` | số dòng |
| Đặc trưng thời gian | `f(time, periods)` | một số hoặc một dòng cho mỗi văn bản |
| Công thức trọng số | `f(table)` | một trọng số cho mỗi dòng của bảng drift |
| Mô hình | một lớp có `fit(x, y, weight, year)` và `predict(x, year)` | nhãn |
| Phương pháp | một lớp có `select(data)` | số dòng và trọng số |

```python
import numpy as np
from dart_vtc import DARTVTC

def rare_label(data):
    """Nhãn có ít văn bản trong một năm thì điểm cao hơn."""
    return {pair: -np.log(len(rows)) for pair, rows in data.groups.items()}

def recent_first(data, size, seed):
    """Cho học lại văn bản ngẫu nhiên, ưu tiên văn bản mới."""
    p = 0.5 ** (data.periods[-1] - data.time)
    return np.random.default_rng(seed).choice(len(data), size, replace=False, p=p / p.sum())

model = DARTVTC(signals={"confusion": 0.5, "rare_label": (rare_label, 0.5)}, replay=recent_first)
```

[`examples/new_parts.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/examples/new_parts.py) là một chương trình hoàn chỉnh để bạn chép về rồi sửa.

<a id="compare-methods"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/compare.svg" width="24" height="24" align="absmiddle" alt=""> So sánh các phương pháp

`benchmark` huấn luyện trên quá khứ rồi dự đoán năm kế tiếp, cho mọi phương pháp và mô hình. `df` có các cột `content`, `label` và `year`.

```python
from dart_vtc import DART, benchmark

result = benchmark(df, methods={"static": "static", "recency": "recency", "DART": "dart", "mine": DART(replay=recent_first)},
                   models=["svm", "logreg"])
print(result.table())            # macro-F1 từng năm, trung bình, mức tăng so với static
print(result.compare("all"))     # từng chênh lệch kèm khoảng tin cậy 95%
```

| Phương pháp | Cách làm |
|:--|:--|
| `static` | mọi văn bản quá khứ, trọng số bằng nhau |
| `window` | chỉ vài năm gần nhất |
| `recency` | văn bản càng cũ càng nhẹ |
| `year` | static, thêm đặc trưng thời gian |
| `replay` | static, thêm bộ nhớ replay ngẫu nhiên |
| `twf` | trọng số học từ việc từ ngữ giữ nghĩa được bao lâu, theo [Salles và cộng sự (2010)](https://doi.org/10.1145/1835449.1835502) |
| `cts` | chép thêm văn bản cho cặp nhãn và năm ít bài, theo [Salles và cộng sự](https://periodicos.ufmg.br/index.php/jidm/article/view/141) |
| `dart` | DART-VTC |

`twf` và `cts` là bản do chúng tôi tự viết, không phải code của tác giả gốc.

> **Phương pháp nào tốt nhất còn tùy dữ liệu và mô hình.** Luôn so với `static` và `recency`, thử `year_aware=False`, và chọn cấu hình trên một năm trước năm mà bạn báo cáo.

<a id="read-the-code"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/code.svg" width="24" height="24" align="absmiddle" alt=""> Đọc code

Bắt đầu với ba file này, theo thứ tự:

| | File | Bên trong có gì |
|:--|:--|:--|
| 1 | [`core.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/core.py) | tín hiệu drift, trọng số, replay, đặc trưng thời gian |
| 2 | [`methods.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/methods.py) | cách DART ghép các phần đó, và các phương pháp để so sánh |
| 3 | [`models.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/models.py) | SVM, các mô hình scikit-learn khác, PhoBERT và các transformer khác |
| | [`classifier.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/classifier.py) | `DARTVTC`: fit và predict |
| | [`benchmark.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/benchmark.py) | đánh giá trên các năm tương lai |
| | [`registry.py`](https://github.com/chaubaonhan/DART-VTC/blob/main/dart_vtc/registry.py) | tên của các phần |

Hàm nào cũng ghi nó làm gì, nhận gì và trả về gì; các phần chính còn ghi có thể cải tiến ra sao. Bạn cũng đọc được tất cả ngay trong Python:

```python
import dart_vtc
from dart_vtc import DARTVTC, available, describe

available()                                      # tên của mọi phần
describe("signal", "confusion")                  # một phần làm gì, đầu vào, đầu ra
describe("signal", "confusion", code=True)       # kèm cả code
help(DARTVTC)                                    # mọi tham số, có ví dụ
print(dart_vtc.__file__)                         # thư mục chứa code
```

<a id="contribute"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/contribute.svg" width="24" height="24" align="absmiddle" alt=""> Đóng góp

Hoan nghênh tín hiệu, chiến lược replay, mô hình và so sánh mới, kể cả kết quả không tốt: xem [CONTRIBUTING.md](https://github.com/chaubaonhan/DART-VTC/blob/main/CONTRIBUTING.md). Gặp lỗi? Mở một [issue](https://github.com/chaubaonhan/DART-VTC/issues/new/choose). Các thay đổi được ghi trong [changelog](https://github.com/chaubaonhan/DART-VTC/blob/main/CHANGELOG.md).

<a id="citation"></a>

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/cite.svg" width="24" height="24" align="absmiddle" alt=""> Trích dẫn

Nếu dùng thư viện này, bạn vui lòng trích dẫn bài báo giới thiệu phương pháp:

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

## <img src="https://raw.githubusercontent.com/chaubaonhan/DART-VTC/main/assets/icons/authors.svg" width="24" height="24" align="absmiddle" alt=""> Tác giả và giấy phép

**Bao Nhan Chau** phát triển và duy trì thư viện. Phương pháp được giới thiệu trong bài báo viết cùng Tam Khoi Tran và Phuoc Tran.

- **Bao Nhan Chau**, chaubaonhan89@gmail.com
- **Phuoc Tran** (tác giả liên hệ của bài báo), tranthanhphuoc@tdtu.edu.vn

<div align="center">

---

[![GitHub](https://img.shields.io/badge/GitHub-DART--VTC-181717?logo=github&logoColor=white)](https://github.com/chaubaonhan/DART-VTC)
[![PyPI](https://img.shields.io/badge/PyPI-dart--vtc-3775A9?logo=pypi&logoColor=white)](https://pypi.org/project/dart-vtc/)
[![Colab](https://img.shields.io/badge/Colab-hướng_dẫn-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/chaubaonhan/DART-VTC/blob/main/notebooks/dart_vtc_tour_vi.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-Bao_Nhan_Chau-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-5027-314X)
[![Email](https://img.shields.io/badge/Email-liên_hệ-EA4335?logo=gmail&logoColor=white)](mailto:chaubaonhan89@gmail.com)
[![MIT](https://img.shields.io/badge/License-MIT-lightgrey)](https://github.com/chaubaonhan/DART-VTC/blob/main/LICENSE)

</div>
