"""Names of the parts that can be exchanged.

    @register("signal", "my_signal")     then  DARTVTC(signals={"my_signal": 0.5, "confusion": 0.5})
    @register("replay", "my_replay")     then  DARTVTC(replay="my_replay")
    @register("time", "my_time")         then  DARTVTC(year_aware="my_time")
    @register("model", "my_model")       then  DARTVTC(model="my_model")
    @register("method", "my_method")     then  benchmark(df, methods=["static", "my_method", "dart"])

The docstring of `core.py`, `models.py` and `methods.py` says what each kind of part receives and returns.
"""
KINDS = ("signal", "replay", "time", "model", "method")
_parts = {k: {} for k in KINDS}


def register(kind, name):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    def add(part):
        if name in _parts[kind] and _parts[kind][name].__qualname__ != part.__qualname__:
            raise ValueError(f"the {kind} {name!r} already exists; choose another name")
        _parts[kind][name] = part
        return part
    return add


def get(kind, name):
    if name not in _parts[kind]:
        raise ValueError(f"unknown {kind} {name!r}; available: {', '.join(sorted(_parts[kind]))}")
    return _parts[kind][name]


def available(kind=None):
    """Names that can be used: available("model"), or all kinds."""
    return sorted(_parts[kind]) if kind else {k: sorted(v) for k, v in _parts.items()}
