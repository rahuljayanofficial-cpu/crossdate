"""The nearest points, searched by several threads, with an answer that is checked."""
from __future__ import annotations

import functools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def nearest(tree, x, k: int = 1, reach: float = np.inf, threads: int | None = None):
    """Distance and index of the k points of a scipy cKDTree that lie nearest to every row of x, as from `tree.query`.

    When one of scipy's own threads (`workers`) runs out of memory, its error is printed, the program goes on, and what stands in the rows of that thread
    is chance. Here every error arrives, and every distance is held against the point that it speaks of. If anything is wrong, the search is made again,
    one part after the other. If that is wrong, too, the program stops. threads: None = one for every processor"""
    x, ask = np.asarray(x), functools.partial(tree.query, k=k, distance_upper_bound=reach)
    parts = np.array_split(x, min(threads or os.cpu_count() or 1, max(len(x), 1)))
    with ThreadPoolExecutor(len(parts)) as pool:
        for each in (pool.map, map):
            try:
                far, at = (np.concatenate(v) for v in zip(*each(ask, parts)))
                if _fits(tree, x, far, at):
                    return far, at
            except MemoryError:
                pass
    raise MemoryError(f"not enough memory to look for the {k} nearest of {tree.n:,} points at {len(x):,} places. Fewer threads need less")


def _fits(tree, x, far, at) -> bool:
    """Does every distance belong to its point? Where there is none within reach, the index is tree.n and the distance infinite"""
    there = at < tree.n
    if (at < 0).any() or not np.isinf(far[~there]).all():
        return False
    return np.allclose(np.sqrt(((tree.data[at[there]] - x[np.nonzero(there)[0]]) ** 2).sum(1)), far[there])
