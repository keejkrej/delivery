"""Find the first clear expression rise and exclude the sustained falling tail."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 5
PERSISTENCE = 3
MIN_FIT_POINTS = 6


@dataclass(frozen=True)
class FitRegion:
    times: np.ndarray
    values: np.ndarray
    # Keep the unfiltered region bounds even when an observation is rejected.
    start: float
    end: float
    onset_upper: float


def _sustained(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(sliding_window_view(mask, PERSISTENCE).all(axis=1))


def select_fit_region(times: np.ndarray, values: np.ndarray) -> FitRegion | None:
    """Take sorted samples in minutes; return one contiguous fit window or None."""
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        return None
    distinct, indices, counts = np.unique(times, return_index=True, return_counts=True)
    if len(distinct) < WINDOW + PERSISTENCE - 1:
        return None
    if len(distinct) != len(times):
        values = np.array(
            [np.median(values[i : i + count]) for i, count in zip(indices, counts, strict=True)]
        )
        times = distinct

    # A robust noise estimate from deviations from local linear interpolation.
    fraction = (times[1:-1] - times[:-2]) / (times[2:] - times[:-2])
    residual = values[1:-1] - ((1 - fraction) * values[:-2] + fraction * values[2:])
    residual /= np.sqrt(1 + (1 - fraction) ** 2 + fraction**2)
    noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    eps = np.finfo(float).eps
    threshold = max(0.55 * noise / np.median(np.diff(times)), eps)

    i, j = np.triu_indices(WINDOW, k=1)
    tw = sliding_window_view(times, WINDOW)
    yw = sliding_window_view(values, WINDOW)
    slopes = np.median((yw[:, j] - yw[:, i]) / (tw[:, j] - tw[:, i]), axis=1)
    start = None
    for first in _sustained(slopes > threshold):
        # Also require a gain between disjoint windows: overlapping slopes
        # can share the same outliers and agree for the wrong reason.
        before = values[first : first + WINDOW // 2 + 1]
        after = values[first + WINDOW : first + 2 * WINDOW]
        if len(after) >= 3 and np.median(after) - np.median(before) > 4 * noise:
            start = int(first)
            break
    if start is None:
        return None

    falling = _sustained(slopes < -threshold)
    falling = falling[falling >= start + PERSISTENCE]
    end = int(falling[0]) + WINDOW // 2 if falling.size else len(times) - 1
    subset = slice(start, end + 1)

    # Remove isolated reversals, not real steps or a coherent decline.
    # Use neighbors even when they fall outside the selected region.
    spike_threshold = max(6 * noise, eps)
    prev, nxt = values[1:-1] - values[:-2], values[1:-1] - values[2:]
    spike = (np.abs(residual) > spike_threshold) & (
        ((prev > spike_threshold) & (nxt > spike_threshold))
        | ((prev < -spike_threshold) & (nxt < -spike_threshold))
    )
    keep = np.ones(len(times), dtype=bool)
    keep[1:-1] = ~spike
    keep = keep[subset]
    if np.count_nonzero(keep) < MIN_FIT_POINTS:
        return None
    return FitRegion(
        times[subset][keep],
        values[subset][keep],
        float(times[start]),
        float(times[end]),
        float(times[start + WINDOW // 2 + 1]),
    )
