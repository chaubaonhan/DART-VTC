# Changelog

Versions: `1.0.x` fixes a bug, `1.x.0` adds something, `x.0.0` changes results or how the code is called.

## Unreleased

- New: a Colab notebook that shows every function with its code and output, and how to improve DART, in English and Vietnamese (`notebooks/`).
- New: README in Vietnamese. No change in the library.

## 1.1.0 (2026-12-30)

- Every function says what it does, what it receives and returns; the main parts say how they could be improved.
- New: `describe(kind, name)` prints the description of a part, `code=True` also its source.
- The repository holds the library only. The scripts of the paper's experiment (`run_dart.py`, `run_static.py`, `prepare_data.py`, `run_benchmark.py`) are in [v1.0.0](https://github.com/chaubaonhan/DART-VTC/tree/v1.0.0).
- Same results as 1.0.0.

## 1.0.0 (2026-12-30)

First version of the framework.

- The method follows its description in the paper: Jensen-Shannon divergence for lexical drift, replay of prototypes and boundary examples, year normalized over the training years. `run_dart.py --as-released` gives the results of the first public code.
- Installable package with `DARTVTC`, exchangeable models, drift signals, replay strategies, time features and weights.
- `benchmark` with other temporal methods to compare with, several models, and bootstrap intervals.
- `register` to add parts, `CONTRIBUTING.md`, tests.
