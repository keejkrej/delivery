"""Historical two-pass pooled-protein grid search for opt-in comparisons."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from transfection.core.continuous_fit import FitResult
from transfection.core.frame_time import frame_minutes

RATE_COARSE_CANDIDATE_COUNT = 24
RATE_REFINE_CANDIDATE_COUNT = 12
RATE_REFINE_PASSES = 2
FIXED_ONSET_TIME = 0.0


def fit_trace_legacy(
    trace_df: pd.DataFrame,
    *,
    interval: float,
    fixed_protein_degradation_rate: float | None = None,
    max_onset_minutes: float | None = 0.0,
) -> FitResult | None:
    """Grid-based fit, optionally with fixed protein decay."""
    sorted_df = trace_df.sort_values("t").reset_index(drop=True)
    if len(sorted_df) < 3:
        return None

    times = frame_minutes(sorted_df["t"].to_numpy(dtype=float), interval)
    values = sorted_df["corrected"].astype(float).to_numpy(dtype=float)
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        return None
    if np.allclose(times, times[0]) or np.ptp(values) <= 1e-12:
        return None

    return _fit_trace_points(
        times,
        values,
        fixed_protein_degradation_rate=fixed_protein_degradation_rate,
        max_onset_minutes=max_onset_minutes,
    )


def fit_traces_legacy(
    traces: list[pd.DataFrame],
    *,
    interval: float,
    max_onset_minutes: float,
) -> list[FitResult | None]:
    """Original two-pass pooled fitter, retained for benchmarking only."""
    first_pass = [fit_trace_legacy(trace, interval=interval) for trace in traces]
    rates = [fit.protein_degradation_rate for fit in first_pass if fit is not None]
    if not rates:
        return [None] * len(traces)
    pooled_rate = float(np.median(rates))
    return [
        fit_trace_legacy(
            trace,
            interval=interval,
            fixed_protein_degradation_rate=pooled_rate,
            max_onset_minutes=max_onset_minutes,
        )
        for trace in traces
    ]


def _fit_trace_points(
    times: np.ndarray,
    values: np.ndarray,
    *,
    fixed_protein_degradation_rate: float | None = None,
    max_onset_minutes: float | None = 0.0,
) -> FitResult | None:
    positive_diffs = np.diff(times)
    positive_diffs = positive_diffs[positive_diffs > 0]
    if len(positive_diffs) == 0:
        return None

    max_time = max(float(times.max()), float(positive_diffs.min()), 1.0)
    min_positive_dt = float(positive_diffs.min())
    min_rate = max(1e-6, 1e-4 / max_time)
    max_rate = max(min_rate * 10.0, 10.0 / min_positive_dt)

    if fixed_protein_degradation_rate is not None:
        return _fit_trace_points_with_fixed_protein(
            times,
            values,
            fixed_protein_degradation_rate=fixed_protein_degradation_rate,
            min_rate=min_rate,
            max_rate=max_rate,
            max_onset_minutes=max_onset_minutes,
        )

    protein_lower = math.log(min_rate)
    protein_upper = math.log(max_rate)
    mrna_lower = math.log(min_rate)
    mrna_upper = math.log(max_rate)

    best_result: FitResult | None = None
    best_sse: float | None = None
    for candidate_count in (
        RATE_COARSE_CANDIDATE_COUNT,
        *(RATE_REFINE_CANDIDATE_COUNT for _ in range(RATE_REFINE_PASSES)),
    ):
        protein_logs = np.linspace(protein_lower, protein_upper, candidate_count, dtype=float)
        mrna_logs = np.linspace(mrna_lower, mrna_upper, candidate_count, dtype=float)

        stage_best: tuple[float, FitResult] | None = None
        best_indices: tuple[int, int] | None = None
        for protein_index, protein_log in enumerate(protein_logs):
            protein_degradation_rate = math.exp(float(protein_log))
            for mrna_index, mrna_log in enumerate(mrna_logs):
                mrna_degradation_rate = math.exp(float(mrna_log))
                if mrna_degradation_rate <= protein_degradation_rate:
                    continue
                candidate = _evaluate_rate_candidate(
                    times,
                    values,
                    protein_degradation_rate=protein_degradation_rate,
                    mrna_degradation_rate=mrna_degradation_rate,
                )
                if candidate is None:
                    continue
                if stage_best is None or candidate[0] < stage_best[0]:
                    stage_best = candidate
                    best_indices = (protein_index, mrna_index)

        if stage_best is None or best_indices is None:
            break
        if best_sse is None or stage_best[0] < best_sse:
            best_sse = stage_best[0]
            best_result = stage_best[1]

        if candidate_count <= 1:
            break
        protein_index, mrna_index = best_indices
        protein_lower = float(protein_logs[max(protein_index - 1, 0)])
        protein_upper = float(protein_logs[min(protein_index + 1, len(protein_logs) - 1)])
        mrna_lower = float(mrna_logs[max(mrna_index - 1, 0)])
        mrna_upper = float(mrna_logs[min(mrna_index + 1, len(mrna_logs) - 1)])
        if not (protein_upper > protein_lower and mrna_upper > mrna_lower):
            break

    return best_result


def _fit_trace_points_with_fixed_protein(
    times: np.ndarray,
    values: np.ndarray,
    *,
    fixed_protein_degradation_rate: float,
    min_rate: float,
    max_rate: float,
    max_onset_minutes: float | None,
) -> FitResult | None:
    if not math.isfinite(fixed_protein_degradation_rate) or fixed_protein_degradation_rate <= 0:
        return None

    mrna_min_rate = max(min_rate, fixed_protein_degradation_rate * 1.001)
    if mrna_min_rate >= max_rate:
        return None

    best_result: FitResult | None = None
    best_sse: float | None = None
    for onset_index in _candidate_onset_indices(times, max_onset_minutes=max_onset_minutes):
        t_onset = float(times[onset_index])
        if np.count_nonzero(times >= t_onset) < 2:
            continue

        mrna_lower = math.log(mrna_min_rate)
        mrna_upper = math.log(max_rate)
        onset_best: tuple[float, FitResult] | None = None
        for candidate_count in (
            RATE_COARSE_CANDIDATE_COUNT,
            *(RATE_REFINE_CANDIDATE_COUNT for _ in range(RATE_REFINE_PASSES)),
        ):
            mrna_logs = np.linspace(mrna_lower, mrna_upper, candidate_count, dtype=float)
            stage_best: tuple[float, FitResult] | None = None
            best_index: int | None = None
            for index, mrna_log in enumerate(mrna_logs):
                candidate = _evaluate_rate_candidate(
                    times,
                    values,
                    protein_degradation_rate=fixed_protein_degradation_rate,
                    mrna_degradation_rate=math.exp(float(mrna_log)),
                    onset_time=t_onset,
                )
                if candidate is None:
                    continue
                if stage_best is None or candidate[0] < stage_best[0]:
                    stage_best = candidate
                    best_index = index

            if stage_best is None or best_index is None:
                break
            if onset_best is None or stage_best[0] < onset_best[0]:
                onset_best = stage_best

            if candidate_count <= 1:
                break
            mrna_lower = float(mrna_logs[max(best_index - 1, 0)])
            mrna_upper = float(mrna_logs[min(best_index + 1, len(mrna_logs) - 1)])
            if not mrna_upper > mrna_lower:
                break

        if onset_best is None:
            continue
        if best_sse is None or onset_best[0] < best_sse:
            best_sse = onset_best[0]
            best_result = onset_best[1]

    return best_result


def _evaluate_rate_candidate(
    times: np.ndarray,
    values: np.ndarray,
    *,
    protein_degradation_rate: float,
    mrna_degradation_rate: float,
    onset_time: float = FIXED_ONSET_TIME,
) -> tuple[float, FitResult] | None:
    dt = np.maximum(times - onset_time, 0.0)
    basis = np.exp(-protein_degradation_rate * dt) - np.exp(-mrna_degradation_rate * dt)
    basis[times < onset_time] = 0.0
    if not np.isfinite(basis).all():
        return None

    design = np.column_stack([np.ones_like(times), basis])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    baseline_intensity = float(coefficients[0])
    expression_amplitude = float(coefficients[1])
    if not math.isfinite(baseline_intensity) or not math.isfinite(expression_amplitude):
        return None
    if expression_amplitude <= 0:
        return None

    predicted = baseline_intensity + expression_amplitude * basis
    if not np.isfinite(predicted).all():
        return None

    sse = float(np.square(predicted - values).sum())
    if not math.isfinite(sse):
        return None

    return sse, FitResult(
        baseline_intensity=baseline_intensity,
        protein_degradation_rate=float(protein_degradation_rate),
        mrna_degradation_rate=float(mrna_degradation_rate),
        onset_time=float(onset_time),
        expression_amplitude=expression_amplitude,
    )


def _candidate_onset_indices(times: np.ndarray, *, max_onset_minutes: float | None) -> range:
    if max_onset_minutes is None or max_onset_minutes <= 0:
        return range(1)

    last_candidate_index = max(len(times) - 2, 0)
    matching_indices = np.flatnonzero(times <= max_onset_minutes)
    if len(matching_indices) == 0:
        return range(1)
    last_candidate_index = min(last_candidate_index, int(matching_indices[-1]))
    return range(last_candidate_index + 1)
