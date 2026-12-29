# Contributing

DART-VTC is a frame for text classification over time. The core stays fixed; everything around it can be exchanged.

| Part | Write | File | Receives | Returns |
|:--|:--|:--|:--|:--|
| Drift signal | function | `core.py` | `data` | `{(period, label): score}` |
| Replay strategy | function | `core.py` | `data, size, seed` | row numbers |
| Time feature | function | `core.py` | `time, periods` | numbers, one row per text |
| Temporal method | class with `select` | `methods.py` | `data` | row numbers, weights |
| Model | class with `fit`, `predict` | `models.py` | `x, y, weight, year` | labels |

`data` is `TrainingData` in `core.py`: `x`, `y`, `time`, `periods`, `labels`, `groups`, `preliminary`, `target`. It holds training periods only, so a part cannot see the test period.

## Add a part

1. Start from [`examples/new_parts.py`](examples/new_parts.py) and try your idea in your own code.
2. Compare it with `static` and `dart` on at least one dataset with dates: `benchmark(df, methods=[...])`.
3. Add it to the file in the table with `@register(kind, name)`. The docstring says what it does and names the paper it comes from.
4. Run `pytest`. The tests run every registered part, yours included.
5. Open a pull request with the table of step 2, also if the result is negative.

## Rules

- `DARTVTC()` with no arguments is the method of the paper. A pull request must not change its results.
- Do not tune on the target period. Use an earlier one.
- If you implement the method of another paper, name the paper and say what differs from it.

## Report a bug

Open an issue with `dart_vtc.show_versions()` and a short example. To fix one: put the example in a new test, see it fail, fix the code, see all tests pass.
