"""Profile least squares for the translation model without protein degradation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FitResult:
    baseline_intensity: float
    protein_degradation_rate: float
    mrna_degradation_rate: float
    onset_time: float
    expression_amplitude: float


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    variance = float(x @ x)
    return float(x @ (y - y.mean())) / variance if variance > 0 else 0.0


def fit_points(
    times: np.ndarray,
    values: np.ndarray,
    onset_upper: float,
    *,
    min_onset_minutes: float = 0.0,
    frame_grid_only: bool = False,
) -> FitResult | None:
    """Fit a sorted trace; the frame-grid mode is a benchmark control."""
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        return None
    distinct = np.unique(times)
    if len(distinct) < 3 or np.ptp(values) <= 1e-12:
        return None

    lower = max(0.0, float(distinct[0]), min_onset_minutes)
    upper = min(onset_upper, float(distinct[-2]))
    if lower > upper:
        return None
    if lower == upper:
        knots = [lower]
    elif len(distinct) < 4:
        return None
    else:
        knots = [lower, *distinct[(distinct > lower) & (distinct < upper)], upper]
    knot_delays = [np.maximum(times - onset, 0.0) for onset in knots]
    splits = np.searchsorted(times, knots[:-1], side="right")
    observations = [
        (left, right, times[i:] - left, values[i:], float(values[:i].mean()))
        for left, right, i in zip(knots[:-1], knots[1:], splits, strict=True)
        if i > 0 and len(times) - i >= 2 and times[i] < times[-1]
    ]

    best: FitResult | None = None
    best_sse = math.inf
    mean_y = float(values.mean())

    def profile(log_rate: float) -> float:
        nonlocal best, best_sse
        rate = math.exp(log_rate)
        score = math.inf

        def evaluate(onset: float, delays: np.ndarray) -> None:
            nonlocal best, best_sse, score
            basis = -np.expm1(-rate * delays)
            amplitude = _slope(basis, values)
            if not math.isfinite(amplitude) or amplitude <= 0:
                return
            baseline = mean_y - amplitude * float(basis.mean())
            residual = (values - baseline) - amplitude * basis
            sse = float(residual @ residual)
            score = min(score, sse)
            if sse < best_sse:
                best_sse = sse
                best = FitResult(baseline, 0.0, rate, float(onset), amplitude)

        for onset, delays in zip(knots, knot_delays, strict=True):
            evaluate(onset, delays)
        if not frame_grid_only:
            for left, right, delays, post, baseline in observations:
                # Within a frame gap the pre-onset samples are unchanged.
                # The post-onset samples fit P + D * (1 - exp(-rate * (t - left))).
                # (P-B)/D = exp(-rate * (onset-left)) - 1 encodes the gap bounds.
                basis = -np.expm1(-rate * delays)
                slope = _slope(basis, post)
                if slope <= 0:
                    continue
                ratio = (float(post.mean()) - slope * float(basis.mean()) - baseline) / slope
                if math.expm1(-rate * (right - left)) < ratio < 0:
                    onset = left - math.log1p(ratio) / rate
                    evaluate(onset, np.maximum(times - onset, 0.0))
        return score

    min_dt = float(np.diff(distinct).min())
    min_rate = max(1e-6, 1e-4 / max(float(distinct[-1]), min_dt, 1.0))
    max_rate = max(min_rate * 10, 10 / min_dt)
    if not math.isfinite(max_rate):
        return None
    rates = np.linspace(math.log(min_rate), math.log(max_rate), 24)
    scores = [profile(rate) for rate in rates]
    if best is None:
        return None
    index = int(np.argmin(scores))
    a, b = rates[max(0, index - 1)], rates[min(len(rates) - 1, index + 1)]
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    f_c, f_d = profile(c), profile(d)
    for _ in range(32):
        if f_c <= f_d:
            b, d, f_d = d, c, f_c
            c = b - phi * (b - a)
            f_c = profile(c)
        else:
            a, c, f_c = c, d, f_d
            d = a + phi * (b - a)
            f_d = profile(d)
    return best
