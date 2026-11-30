"""Compare onset estimators on reproducible synthetic fluorescence traces."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd

from transfection.core.continuous_fit import FitResult, fit_points
from transfection.legacy import fit_traces_legacy

CAP_MINUTES = 120.0
FRAME_MINUTES = 10.0
TRACES_PER_SCENARIO = 24


def synthetic_traces(
    *, noise: float, missing_frames: bool, protein_decay: bool, background_bleach: bool = False
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    rng = np.random.default_rng(20260723)
    traces = []
    for _ in range(TRACES_PER_SCENARIO):
        times = FRAME_MINUTES * np.arange(73, dtype=float)
        if missing_frames:
            keep = rng.random(len(times)) > 0.25
            keep[0] = True
            times = times[keep]
        onset = rng.uniform(12, 112)
        mrna_decay = np.log(2) / rng.uniform(25, 180)
        beta = np.log(2) / rng.uniform(400, 1400) if protein_decay else 0.0
        amplitude = rng.uniform(50, 150)
        dt = np.maximum(times - onset, 0)
        y = rng.uniform(-10, 20) + amplitude * (
            np.exp(-beta * dt) - np.exp(-mrna_decay * dt)
        )
        if background_bleach:
            # Illustrative residual PVA signal in corrected intensity. It
            # bleaches from acquisition start, independently of expression.
            y += amplitude * 0.25 * np.exp(-np.log(2) * times / 25.0)
        y += rng.normal(0, noise * np.ptp(y), size=len(y))
        traces.append((times, y, onset))
    return traces


def legacy_batch(traces: list[tuple[np.ndarray, np.ndarray, float]]) -> list[FitResult | None]:
    dfs = [pd.DataFrame({"t": t / FRAME_MINUTES, "corrected": y}) for t, y, _ in traces]
    return fit_traces_legacy(dfs, interval=FRAME_MINUTES, max_onset_minutes=CAP_MINUTES)


def main() -> None:
    for label, noise, missing, decay, bleach in [
        ("clean", 0, False, False, False),
        ("2% noise", 0.02, False, False, False),
        ("5% noise + missing frames", 0.05, True, False, False),
        ("2% noise + actual protein decay", 0.02, False, True, False),
        ("2% noise + early PVA bleaching", 0.02, False, False, True),
    ]:
        traces = synthetic_traces(
            noise=noise, missing_frames=missing, protein_decay=decay, background_bleach=bleach
        )
        print(f"\n{label} ({len(traces)} traces)")
        print(f"{'method':18} {'success':>7} {'MAE (min)':>10} {'p90 (min)':>10} {'ms/trace':>10}")

        def report(name: str, fit: Callable[[], list[FitResult | None]]) -> None:
            start = perf_counter()
            results = fit()
            ms = 1000 * (perf_counter() - start) / len(traces)
            errors = [
                abs(result.onset_time - truth)
                for result, (_, _, truth) in zip(results, traces, strict=True)
                if result is not None
            ]
            mae, p90 = (np.mean(errors), np.percentile(errors, 90)) if errors else (np.nan, np.nan)
            print(f"{name:18} {len(errors):7d} {mae:10.3f} {p90:10.3f} {ms:10.2f}")

        report("legacy pooled", lambda: legacy_batch(traces))
        report(
            "frame grid",
            lambda: [fit_points(t, y, CAP_MINUTES, frame_grid_only=True) for t, y, _ in traces],
        )
        report("continuous", lambda: [fit_points(t, y, CAP_MINUTES) for t, y, _ in traces])


if __name__ == "__main__":
    main()
