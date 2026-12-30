"""Small complexity helpers that do not affect the experiment pipeline."""

from __future__ import annotations

import time

import numpy as np


def parameter_count(module) -> dict[str, int]:
    parameters = list(module.parameters())
    return {
        "parameters": int(sum(value.numel() for value in parameters)),
        "trainable_parameters": int(
            sum(value.numel() for value in parameters if value.requires_grad)
        ),
        "parameter_bytes": int(
            sum(value.numel() * value.element_size() for value in parameters)
        ),
    }


def benchmark(function, warmup: int = 2, repeats: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        function()
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        durations.append(time.perf_counter() - started)
    return {
        "median_seconds": float(np.median(durations)),
        "mean_seconds": float(np.mean(durations)),
        "std_seconds": float(np.std(durations)),
    }
