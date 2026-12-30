"""How latency is measured, the same way for PyTorch and ONNX Runtime."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

# The message every latency is measured on.
LATENCY_TEXT = "hi, where is my order 48213? it was supposed to arrive on monday. thanks, anna"


def median_ms(
    step: Callable[[], object],
    n: int = 50,
    warmup: int = 5,
    sync: Callable[[], object] = lambda: None,
) -> float:
    """Median wall time of `step` in ms after `warmup` calls; `sync` brackets every timed call."""
    for _ in range(warmup):
        step()
    times = []
    for _ in range(n):
        sync()
        t = time.perf_counter()
        step()
        sync()
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 2)
