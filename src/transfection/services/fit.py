from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from transfection import core as paths
from transfection.core import (
    load_assay_for_workspace,
    load_trace_csv,
    parse_trace_path,
)
from transfection.core.continuous_fit import FitResult, fit_points
from transfection.core.export import write_csv_only
from transfection.core.fit_region import select_fit_region
from transfection.core.frame_time import frame_minutes
from transfection.core.kinetics import LN2, half_life_minutes
from transfection.core.parallel import worker_count
from transfection.core.workspace import analysis_position_table_csv


# Fit CSV columns — Müller et al. 2024 basic model (no maturation).
# Written tables store paper observables only. Optimizer structs still hold
# β, δ, and amplitude internally; those are not exported.
#
#   onset_time                 t0  (minutes after acquisition start)
#   expression_rate            m0·kTL  (initial protein-production slope)
#   mrna_lifetime              ln(2)/δ  (half-life of delivered mRNA, minutes)
#   protein_lifetime           ln(2)/β for legacy fits, 0 for unmeasured
#   baseline_intensity         additive baseline (not a kinetic rate)
# Recover at plot/fit-curve time: β = ln(2)/protein_lifetime for positive entries,
# otherwise β = 0 for the unmeasured sentinel.
# δ = ln(2)/mrna_lifetime, amplitude = expression_rate / (δ − β).
# Paper Eq. (4): AUC = (ln 2)^2 · m0 k_TL · τ_mRNA · τ_EGFP holds only for these
# half-lives. Trace-integrated AUC from fluorescence is a separate quantity.
OUTPUT_COLUMNS = (
    "roi",
    "baseline_intensity",
    "onset_time",
    "expression_rate",
    "mrna_lifetime",
    "protein_lifetime",
    "success",
)
OUTPUT_COLUMNS_WITH_CHANNEL = ("channel", *OUTPUT_COLUMNS)

def run_fit_with_jobs(
    trace_csvs: list[Path],
    *,
    interval: float,
    output_csv: Path | None,
    results_workspace: Path | None = None,
) -> list[Path]:
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"--interval must be > 0, got {interval}")

    resolved_csvs = sorted(
        (csv_path.resolve() for csv_path in trace_csvs),
        key=lambda path: (path.parent.name, path.name),
    )
    fit_df = compute_fit_table(
        resolved_csvs,
        interval=interval,
    )
    workspace = results_workspace
    if workspace is None:
        if output_csv is not None:
            raise ValueError("fit writes analysis/PosN/fit.csv; pass results_workspace")
        raise ValueError("fit requires a workspace to write analysis/PosN/fit.csv")
    positions = {parse_trace_path(path)[0] for path in resolved_csvs}
    return _write_position_fit_tables(fit_df, workspace=workspace, positions=positions)


def integrate_fit_csvs(
    trace_csvs: list[Path],
    *,
    interval: float,
    output_csv: Path | None,
) -> list[Path]:
    return run_fit_with_jobs(
        trace_csvs,
        interval=interval,
        output_csv=output_csv,
    )


def fit_trace(
    trace_df: pd.DataFrame,
    *,
    interval: float,
) -> FitResult | None:
    """Fit only a detected rise and plateau, with protein degradation set to zero."""
    sorted_df = trace_df.sort_values("t", kind="stable")
    times = frame_minutes(sorted_df["t"].to_numpy(dtype=float), interval)
    values = sorted_df["corrected"].to_numpy(dtype=float)
    region = select_fit_region(times, values)
    if region is None:
        return None
    return fit_points(
        region.times,
        region.values,
        region.onset_upper,
        min_onset_minutes=region.start,
    )


def auc_from_fit_half_lives(
    expression_rate: float,
    mrna_lifetime: float,
    protein_lifetime: float,
) -> float:
    """Paper Eq. (4): AUC = (ln 2)^2 · m0 k_TL · τ_mRNA · τ_EGFP.

    Returns NaN if either half-life is nonpositive (including the unmeasured
    protein lifetime sentinel).
    This is not the trace-integrated fluorescence AUC written to ``auc.csv``.
    """
    if protein_lifetime <= 0 or mrna_lifetime <= 0:
        return math.nan
    return (LN2**2) * expression_rate * mrna_lifetime * protein_lifetime


def derive_parameters(result: FitResult) -> dict[str, float]:
    expression_rate = result.expression_amplitude * (
        result.mrna_degradation_rate - result.protein_degradation_rate
    )
    protein_lifetime = (
        half_life_minutes(result.protein_degradation_rate)
        if result.protein_degradation_rate != 0
        else 0.0
    )
    mrna_lifetime = half_life_minutes(result.mrna_degradation_rate)
    return {
        "baseline_intensity": result.baseline_intensity,
        "protein_degradation_rate": result.protein_degradation_rate,
        "protein_lifetime": protein_lifetime,
        "mrna_degradation_rate": result.mrna_degradation_rate,
        "mrna_lifetime": mrna_lifetime,
        "onset_time": result.onset_time,
        "expression_amplitude": result.expression_amplitude,
        "expression_rate": expression_rate,
    }


def compute_fit_table(
    trace_csvs: list[Path],
    *,
    interval: float,
) -> pd.DataFrame:
    if not trace_csvs:
        raise ValueError("No fit rows produced")
    tasks: list[tuple[int, int, dict[str, int], list[float], list[float], float]] = []
    for csv_path in trace_csvs:
        df = load_trace_csv(csv_path)
        position, signal_channel = parse_trace_path(csv_path)
        if "roi" not in df.columns:
            raise ValueError(f"{csv_path} has no roi column")

        for group_key, trace_df in df.groupby(["roi"], sort=True):
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            group_values = {"roi": int(group_key[0]), "pos": int(position), "channel": int(signal_channel)}
            tasks.append(
                (
                    position,
                    signal_channel,
                    group_values,
                    trace_df["t"].astype(float).tolist(),
                    trace_df["corrected"].astype(float).tolist(),
                    interval,
                )
            )

    if not tasks:
        return pd.DataFrame(columns=["pos", *OUTPUT_COLUMNS_WITH_CHANNEL])

    rows = _run_fit_tasks(tasks)
    result = pd.DataFrame(rows)
    sort_columns = [column for column in ("pos", "channel", "roi") if column in result.columns]
    return result.sort_values(sort_columns).reset_index(drop=True)


def _run_fit_tasks(
    tasks: list[tuple[int, int, dict[str, int], list[float], list[float], float]],
) -> list[dict[str, object]]:
    max_workers = worker_count(len(tasks))
    if max_workers == 1:
        return [_fit_trace_task(task) for task in tasks]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_fit_trace_task, tasks))


def _failed_fit_row(group_values: dict[str, int]) -> dict[str, object]:
    return {
        **group_values,
        "baseline_intensity": None,
        "protein_degradation_rate": None,
        "protein_lifetime": None,
        "mrna_degradation_rate": None,
        "mrna_lifetime": None,
        "onset_time": None,
        "expression_amplitude": None,
        "expression_rate": None,
        "success": False,
    }


def _fit_trace_task(
    task: tuple[int, int, dict[str, int], list[float], list[float], float],
) -> dict[str, object]:
    _position, _channel, group_values, raw_times, raw_values, interval = task
    row: dict[str, object] = dict(group_values)
    trace_df = pd.DataFrame({"t": raw_times, "corrected": raw_values})
    fit_result = fit_trace(
        trace_df,
        interval=interval,
    )
    if fit_result is None:
        row.update(_failed_fit_row(group_values))
    else:
        row.update(
            {
                **derive_parameters(fit_result),
                "success": True,
            }
        )
    return row


def _write_position_fit_tables(
    fit_df: pd.DataFrame, *, workspace: Path, positions: set[int]
) -> list[Path]:
    written: list[Path] = []
    parts = dict(tuple(fit_df.groupby("pos")))
    for position in sorted(positions):
        part = parts.get(position, fit_df.iloc[:0])
        include_channel = part["channel"].nunique() > 1
        columns = OUTPUT_COLUMNS_WITH_CHANNEL if include_channel else OUTPUT_COLUMNS
        table = part.loc[:, [column for column in columns if column in part.columns]].copy()
        table["success"] = table["success"].map(lambda value: "true" if bool(value) else "false")
        output_csv = analysis_position_table_csv(workspace, int(position), "fit")
        write_csv_only(table, output_csv)
        written.append(output_csv)
    return written


def format_written_fit_csv_message(output_csvs: list[Path]) -> str:
    return "\n".join(f"Wrote analysis fit CSV: {path}" for path in output_csvs)


def run_fit(
    *,
    workspace: Path,
    interval: float,
    assay: Path | None = None,
) -> list[Path]:
    trace_csvs = paths.discover_trace_csvs(paths.workspace_analysis_dir(workspace))
    return run_fit_with_jobs(
        trace_csvs,
        interval=interval,
        output_csv=None,
        results_workspace=workspace,
    )
