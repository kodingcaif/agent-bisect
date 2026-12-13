"""Small-sample statistics for comparing failure rates."""
from __future__ import annotations

from math import comb


def fisher_greater(fail_a: int, n_a: int, fail_b: int, n_b: int) -> float:
    """One-sided Fisher exact p-value that rate B is higher than rate A."""
    total, fails = n_a + n_b, fail_a + fail_b
    if total == 0 or fails == 0:
        return 1.0
    denom = comb(total, n_b)
    return min(1.0, sum(comb(fails, k) * comb(total - fails, n_b - k)
                        for k in range(fail_b, min(fails, n_b) + 1)) / denom)


def ddmin(items: list, reproduces) -> list:
    """Zeller's delta debugging: a 1-minimal subset of `items` that reproduces."""
    n = 2
    while len(items) >= 2:
        size = len(items) / n
        chunks = [items[round(i * size):round((i + 1) * size)] for i in range(n)]
        chunks = [c for c in chunks if c]
        for chunk in chunks:
            if reproduces(chunk):
                items, n = chunk, 2
                break
        else:
            for chunk in chunks:
                rest = [x for x in items if x not in chunk]
                if len(chunks) > 2 and reproduces(rest):
                    items, n = rest, max(n - 1, 2)
                    break
            else:
                if n >= len(items):
                    break
                n = min(len(items), n * 2)
    return items
