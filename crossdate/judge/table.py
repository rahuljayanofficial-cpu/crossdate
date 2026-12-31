"""Shares with their 95% range, and plain text tables."""
from __future__ import annotations

import numpy as np

DISTANCES = ((1, 1), (2, 3), (4, 7), (8, 15), (16, None))
FEWEST = 5                                                                 # groups; with fewer no range is given


def share(group, value, weight=None, draws: int = 2000, seed: int = 0):
    """Mean of `value`, and its 95% range when whole groups (lines, places) are drawn again and again."""
    weight = np.ones(len(value)) if weight is None else weight
    if not len(value) or weight.sum() <= 0:
        return None, None
    names, g = np.unique(group, return_inverse=True)
    top, below = np.bincount(g, value * weight), np.bincount(g, weight)
    mean = float(top.sum() / below.sum())
    if len(names) < FEWEST:
        return mean, None
    s = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    with np.errstate(invalid="ignore"):
        low, high = np.nanquantile(top[s].sum(1) / below[s].sum(1), [0.025, 0.975])
    return mean, [float(low), float(high)]


def bands(starts):
    """(10, 46, 64) -> [(10, 46, "10-45"), (46, 64, "46-63"), (64, inf, "64 up")]"""
    out = []
    for a, b in zip(starts, [*starts[1:], np.inf]):
        out.append((a, b, f"{a} up" if np.isinf(b) else f"{a}-{b - 1}" if b - a > 1 else f"{a}"))
    return out


def number(v, digits: int = 2, sign: str = "") -> str:
    return "-" if v is None else f"{v:{sign}.{digits}f}"


def percent(v, digits: int = 1) -> str:
    return "-" if v is None else f"{100 * v:.{digits}f}%"


def points(v, digits: int = 1) -> str:
    """A difference of two shares in percentage points."""
    return "-" if v is None else f"{100 * v:+.{digits}f}"


def span(v, digits: int = 0, factor: float = 100.0) -> str:
    return "-" if v is None else f"{factor * v[0]:.{digits}f} to {factor * v[1]:.{digits}f}"


def text(title: str, columns) -> str:
    """`columns`: (heading, cells) one after the other; the first is set left, the others right."""
    cells = [[head, *map(str, values)] for head, values in columns]
    wide = [max(map(len, c)) for c in cells]
    lines = [[c[i].ljust(w) if k == 0 else c[i].rjust(w) for k, (c, w) in enumerate(zip(cells, wide))]
             for i in range(len(cells[0]))]
    return "\n".join([title, *("  ".join(line).rstrip() for line in lines)])
