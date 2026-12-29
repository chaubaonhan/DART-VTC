"""The list of exchangeable parts, and how to add or look up one.

There are five kinds of part:

    kind       what it decides                                   written in
    signal     how unstable a label is in a period               core.py
    replay     which old texts are shown to the model again      core.py
    time       what the model is told about the date of a text   core.py
    model      the classifier that is trained                    models.py
    method     which rows and weights a model gets               methods.py
"""
from __future__ import annotations

import inspect
from typing import Any, Callable

KINDS = ("signal", "replay", "time", "model", "method")
_parts: dict[str, dict[str, Any]] = {kind: {} for kind in KINDS}


def register(kind: str, name: str) -> Callable:
    """Give a part a name, so that it can be chosen by this name. Use it as a decorator.

    Parameters
    ----------
    kind : str
        "signal", "replay", "time", "model" or "method".
    name : str
        The new name. It must not be in use for this kind.

    Returns
    -------
    callable
        A decorator that stores the function or class and returns it unchanged.

    Raises
    ------
    ValueError
        If the kind does not exist or the name is taken.

    Examples
    --------
    >>> from dart_vtc import DARTVTC, register
    >>> @register("signal", "rare_label")
    ... def rare_label(data):
    ...     return {pair: 1 / len(rows) for pair, rows in data.groups.items()}
    >>> model = DARTVTC(signals={"rare_label": 0.5, "confusion": 0.5})
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    def add(part):
        """Store the part and return it unchanged. A cell of a notebook may be run again: same name, same part."""
        if name in _parts[kind] and _parts[kind][name].__qualname__ != part.__qualname__:
            raise ValueError(f"the {kind} {name!r} already exists; choose another name")
        _parts[kind][name] = part
        return part
    return add


def get(kind: str, name: str) -> Any:
    """Look up a part by its name.

    Parameters
    ----------
    kind : str
        "signal", "replay", "time", "model" or "method".
    name : str
        A name from `available(kind)`.

    Returns
    -------
    function or class
        The part, as it was registered.

    Raises
    ------
    ValueError
        If the name does not exist; the message lists the names that do.
    """
    if name not in _parts[kind]:
        raise ValueError(f"unknown {kind} {name!r}; available: {', '.join(sorted(_parts[kind]))}")
    return _parts[kind][name]


def available(kind: str | None = None) -> list[str] | dict[str, list[str]]:
    """List the names that can be used.

    Parameters
    ----------
    kind : str, optional
        One kind of part. Without it, all kinds are listed.

    Returns
    -------
    list of str, or dict
        The names of this kind; without `kind`, {kind: names}.

    Examples
    --------
    >>> from dart_vtc import available
    >>> "clip" in available("time")
    True
    """
    return sorted(_parts[kind]) if kind else {k: sorted(v) for k, v in _parts.items()}


def describe(kind: str, name: str, code: bool = False) -> None:
    """Print what a part does, what it receives and returns, and where its code is.

    Parameters
    ----------
    kind : str
        "signal", "replay", "time", "model" or "method".
    name : str
        A name from `available(kind)`.
    code : bool
        True: also print the source code, ready to copy and change.

    Returns
    -------
    None
        The text is printed.

    Examples
    --------
    >>> from dart_vtc import describe
    >>> describe("signal", "confusion")            # doctest: +SKIP
    >>> describe("replay", "random", code=True)    # doctest: +SKIP
    """
    part = get(kind, name)
    source, line = inspect.getsourcelines(part)
    print(f"{kind} {name!r}: {part.__name__} in {inspect.getsourcefile(part)}, line {line}\n")
    print(inspect.getdoc(part) or "(no description)")
    if code:
        print("\n" + "".join(source))
