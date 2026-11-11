"""Classical unstructured-search baseline using the same predicate."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np


def expected_queries_first_hit(N: int, M: int) -> float:
    """Random order without replacement: E[queries to first marked item] = (N+1)/(M+1)."""
    return (N + 1) / (M + 1) if M > 0 else float(N)


def classical_scan(predicate: Callable[[int], int], N: int, rng: np.random.Generator) -> dict:
    """Evaluate records in random order. A complete enumeration must examine all N."""
    t0 = time.perf_counter()
    first = None
    hits = []
    for q, i in enumerate(rng.permutation(N), start=1):
        if predicate(int(i)):
            hits.append(int(i))
            if first is None:
                first = q
    return {"queries_to_first": first if first is not None else N, "queries_to_all": N,
            "found": sorted(hits), "seconds": time.perf_counter() - t0}
