# Contributing

DART-VTC is a frame for text classification over time. `DARTVTC()` stays as it is; everything around it can be exchanged.

| Part | Write | File | Receives | Returns |
|:--|:--|:--|:--|:--|
| Drift signal | function | `core.py` | `data` | `{(period, label): score}` |
| Replay strategy | function | `core.py` | `data, size, seed` | row numbers |
| Time feature | function | `core.py` | `time, periods` | numbers, one row per text |
| Temporal method | class with `select` | `methods.py` | `data` | row numbers, weights |
| Model | class with `fit`, `predict` | `models.py` | `x, y, weight, year` | labels |

`data` is `TrainingData` in `core.py`. It holds training periods only, so a part cannot see the period to predict.

## Add a part

1. Start from [`examples/new_parts.py`](examples/new_parts.py) and try your idea in your own code.
2. Compare it with `static`, `recency` and `dart` on at least one dataset with dates: `benchmark(df, methods=[...])`.
3. Add it to the file in the table with `@register(kind, name)`.
4. Describe it, see below.
5. Run `pip install -e . pytest` and `pytest`. The tests run every registered part and every example in the descriptions.
6. Open a pull request with the table of step 2, also if the result is negative.

## Describe every function

The tests fail if a function has no description or leaves out a parameter.

```python
def my_signal(data: TrainingData) -> dict:
    """Drift signal: one line that says what it measures.

    score(t, y) = the formula, in plain text

    Parameters
    ----------
    data : TrainingData
        What it uses, e.g. `x` and `groups`.

    Returns
    -------
    dict
        {(period, label): score}. What 0 means, what a large value means.

    Notes
    -----
    The paper it comes from. How it could be improved.
    """
```

## Rules

- `DARTVTC()` with no arguments must keep its results.
- Do not tune on the period that you report. Use an earlier one.
- If you implement the method of another paper, name the paper and say what differs from it.

## Fix a bug

Put the example from the issue in a new test, see it fail, fix the code, see all tests pass.
