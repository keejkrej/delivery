from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from transfection import core as plot_layout
from transfection.core import (
    SampleMapping,
    infer_workspace_root,
    load_assay_for_workspace,
    load_trace_csv,
    parse_trace_path,
    require_samples,
    resolve_sample,
)
from transfection.core.frame_time import frame_minutes
from transfection.core.plot_style import (
    IQR_ALPHA,
    TRACE_ALPHA,
    median_color,
    sample_color,
    style_technical_axes,
)
from transfection.core.sample_pack import (
    concat_sample_traces,
    sample_pack_dir,
    sample_pack_dirnames,
)


# (sample name, [(source path, Trace table)])
SamplePanel = tuple[str, list[tuple[Path, pd.DataFrame]]]
# Per sample: (t_minutes, mean, median, q25, q75, trace_count)
SampleSummary = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]


def write_sample_traces_plots(
    sample_panels: list[SamplePanel],
    traces_png: Path,
    *,
    interval: float,
    columns: int | None,
    shared_ylim: tuple[float, float] | None = None,
    shared_summary_ylim: tuple[float, float] | None = None,
    shared_area_ylim: tuple[float, float] | None = None,
    sample_index: int = 0,
) -> list[Path]:
    written = list(
        write_metric_plots(
            sample_panels,
            traces_png,
            y_column="corrected",
            y_label="intensity",
            interval=interval,
            columns=columns,
            include_summary=True,
            shared_ylim=shared_ylim,
            shared_summary_ylim=shared_summary_ylim,
            sample_index=sample_index,
        )
    )
    if all("area" in df.columns for _, frames in sample_panels for _, df in frames):
        written.extend(
            write_metric_plots(
                sample_panels,
                metric_output_path(traces_png, "area"),
                y_column="area",
                y_label="mask area",
                interval=interval,
                columns=columns,
                include_summary=False,
                shared_ylim=shared_area_ylim,
                sample_index=sample_index,
            )
        )
    return written


def sample_panels_from_traces_table(traces_csv: Path) -> list[SamplePanel]:
    """Split a concatenated Trace table on its ``sample`` column (first-seen order)."""
    df = load_trace_csv(traces_csv)
    if "sample" not in df.columns:
        raise ValueError(f"{traces_csv} is missing sample (expected a concatenated traces table)")
    panels: list[SamplePanel] = []
    for sample in pd.unique(df["sample"]):
        panel_df = df.loc[df["sample"] == sample].reset_index(drop=True)
        panels.append((str(sample), [(traces_csv, panel_df)]))
    return panels


def group_panels_by_sample(
    panels: list[tuple[Path, pd.DataFrame]],
    mapping: SampleMapping,
) -> list[SamplePanel]:
    """Group ``analysis/Pos{n}/ch{c}.csv`` tables by Sample, in assay order."""
    grouped: dict[str, list[tuple[Path, pd.DataFrame]]] = defaultdict(list)
    for csv_path, df in panels:
        sample = resolve_sample(csv_path, mapping)
        position, _signal_channel = parse_trace_path(csv_path)
        panel_df = df if "pos" in df.columns else df.assign(pos=position)
        grouped[sample].append((csv_path, panel_df))
    return [(sample, grouped[sample]) for sample in mapping if sample in grouped]


def write_metric_plots(
    sample_panels: list[SamplePanel],
    output_plot: Path,
    *,
    y_column: str,
    y_label: str,
    interval: float,
    columns: int | None,
    include_summary: bool = True,
    shared_ylim: tuple[float, float] | None = None,
    shared_summary_ylim: tuple[float, float] | None = None,
    sample_index: int = 0,
) -> tuple[Path, ...]:
    """Write one-panel traces (or area), optional summary, and shared-y companions."""
    _ = columns
    panel_ylims = [
        percentile_ylim(
            np.concatenate([panel_values(df, y_column) for _, df in frames]) if frames else np.array([])
        )
        for _, frames in sample_panels
    ]
    write_sample_panel(
        sample_panels,
        output_plot,
        y_column=y_column,
        y_label=y_label,
        interval=interval,
        ylim_fn=lambda i: panel_ylims[i],
        sample_index=sample_index,
    )
    written: list[Path] = [output_plot]
    if shared_ylim is not None:
        shared_plot = metric_shared_y_output_path(output_plot)
        write_sample_panel(
            sample_panels,
            shared_plot,
            y_column=y_column,
            y_label=y_label,
            interval=interval,
            ylim_fn=lambda _i: shared_ylim,
            sample_index=sample_index,
        )
        written.append(shared_plot)
    if not include_summary:
        return tuple(written)
    summary_plot = summary_output_path(output_plot)
    write_summary_metric_plots(
        sample_panels,
        summary_plot,
        y_column=y_column,
        y_label=y_label,
        interval=interval,
        sample_index=sample_index,
    )
    written.append(summary_plot)
    if shared_summary_ylim is not None:
        summary_shared = metric_shared_y_output_path(summary_plot)
        write_summary_metric_plots(
            sample_panels,
            summary_shared,
            y_column=y_column,
            y_label=y_label,
            interval=interval,
            shared_ylim=shared_summary_ylim,
            sample_index=sample_index,
        )
        written.append(summary_shared)
    return tuple(written)


def write_summary_metric_plots(
    sample_panels: list[SamplePanel],
    output_plot: Path,
    *,
    y_column: str,
    y_label: str,
    interval: float,
    shared_ylim: tuple[float, float] | None = None,
    sample_index: int = 0,
) -> Path:
    """Write a mean / median / IQR summary panel."""
    summaries = [
        sample_summary_curves(frames, y_column=y_column, interval=interval)
        for _, frames in sample_panels
    ]
    if shared_ylim is None:
        panel_ylims = [summary_ylim(summary) for summary in summaries]

        def ylim_fn(index: int) -> tuple[float, float]:
            return panel_ylims[index]

    else:

        def ylim_fn(index: int) -> tuple[float, float]:
            return shared_ylim
    write_summary_panel(
        sample_panels,
        summaries,
        output_plot,
        y_label=y_label,
        ylim_fn=ylim_fn,
        sample_index=sample_index,
    )
    return output_plot


def sample_summary_curves(
    frames: list[tuple[Path, pd.DataFrame]],
    *,
    y_column: str,
    interval: float,
) -> SampleSummary | None:
    """Align ROI traces on time and compute mean, median, and IQR per sample."""
    series_list: list[pd.Series] = []
    for _, df in frames:
        if y_column not in df.columns or "t" not in df.columns:
            continue
        trace_groups = df.groupby(trace_group_columns(df), sort=True, dropna=False)
        for _, roi_df in trace_groups:
            t_minutes = frame_minutes(roi_df["t"].to_numpy(dtype=float), interval)
            y_values = roi_df[y_column].astype(float).to_numpy(dtype=float)
            finite = np.isfinite(t_minutes) & np.isfinite(y_values)
            if not np.any(finite):
                continue
            series = pd.Series(y_values[finite], index=t_minutes[finite])
            if series.index.has_duplicates:
                series = series.groupby(level=0).mean()
            series_list.append(series)
    if not series_list:
        return None

    aligned = pd.concat(series_list, axis=1).sort_index()
    t_minutes = aligned.index.to_numpy(dtype=float)
    mean = aligned.mean(axis=1, skipna=True).to_numpy(dtype=float)
    median = aligned.median(axis=1, skipna=True).to_numpy(dtype=float)
    q25 = aligned.quantile(0.25, axis=1, interpolation="linear").to_numpy(dtype=float)
    q75 = aligned.quantile(0.75, axis=1, interpolation="linear").to_numpy(dtype=float)
    return (t_minutes, mean, median, q25, q75, len(series_list))


def summary_ylim(summary: SampleSummary | None) -> tuple[float, float]:
    if summary is None:
        return (0.0, 1.0)
    _t, mean, median, q25, q75, _trace_count = summary
    values = np.concatenate([mean, median, q25, q75])
    return percentile_ylim(values)


def default_output_plot_path(
    trace_csvs: list[Path],
    output: Path | None,
    *,
    results_dir: Path | None = None,
) -> Path:
    if output is not None:
        return output.resolve()
    if results_dir is not None:
        return (results_dir.resolve() / "traces.png").resolve()
    return trace_csvs[0].with_name("traces.png").resolve()


def metric_output_path(primary_plot: Path, metric_name: str) -> Path:
    return primary_plot.with_name(f"{metric_name}.png")


def summary_output_path(primary_plot: Path) -> Path:
    return primary_plot.with_name(f"{primary_plot.stem}_summary.png")


def metric_shared_y_output_path(primary_plot: Path) -> Path:
    return primary_plot.with_name(f"{primary_plot.stem}_shared_y.png")


def unified_y_output_path(primary_plot: Path) -> Path:
    return metric_shared_y_output_path(primary_plot)


def panel_values(df: pd.DataFrame, column: str) -> np.ndarray:
    return df[column].astype(float).to_numpy(dtype=float)


def percentile_ylim(
    values: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
    low_margin: float = 0.1,
    high_margin: float = 0.9,
) -> tuple[float, float]:
    """Y-limits from percentiles with margins: ``low_margin * p_lo`` … ``p_hi / high_margin``.

    Default is ``0.1 * p1`` … ``p99 / 0.9`` so extreme outliers are rejected while
    leaving a little headroom above the upper percentile.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0.0, 1.0)
    if not (0.0 < low_margin <= 1.0):
        raise ValueError(f"low_margin must be in (0, 1], got {low_margin}")
    if not (0.0 < high_margin <= 1.0):
        raise ValueError(f"high_margin must be in (0, 1], got {high_margin}")
    if not (0.0 <= low_percentile < high_percentile <= 100.0):
        raise ValueError(
            f"need 0 <= low_percentile < high_percentile <= 100, got "
            f"{low_percentile}, {high_percentile}"
        )
    low, high = np.percentile(arr, [low_percentile, high_percentile])
    low_f = float(low) * low_margin
    high_f = float(high) / high_margin
    return expand_degenerate_ylim(low_f, high_f)


def expand_degenerate_ylim(low: float, high: float) -> tuple[float, float]:
    if not math.isfinite(low) or not math.isfinite(high):
        return (0.0, 1.0)
    if low < high:
        return (low, high)
    pad = 1.0 if low == 0 else abs(low) * 0.05
    return (low - pad, high + pad)


def subplot_title(sample: str, trace_count: int | None = None) -> str:
    if trace_count is None:
        return sample
    return f"{sample} ({trace_count} traces)"


def trace_group_columns(df) -> list[str]:
    columns = ["roi"]
    if "pos" in df.columns:
        columns.insert(0, "pos")
    return columns


def trace_naming_haystack(
    sample: str,
    frames: list[tuple[Path, pd.DataFrame]],
) -> str:
    """Text used to infer fluor colors (sample name plus CSV names)."""
    parts = [sample]
    parts.extend(csv_path.name for csv_path, _ in frames)
    return " ".join(parts)


def open_sample_figure() -> tuple[plt.Figure, plt.Axes]:
    """One axes at the shared single-panel size (traces, summary, area)."""
    fig, ax = plt.subplots(
        figsize=plot_layout.FIGURE_SIZE_SINGLE_IN,
        layout="constrained",
    )
    fig.set_facecolor("#F4F7FA")
    style_technical_axes(ax)
    return fig, ax


def save_sample_figure(fig: plt.Figure, output_plot: Path) -> None:
    """Save at a fixed canvas size so traces/summary PNGs match pixel-for-pixel."""
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    # No bbox_inches="tight": that crops to artists and makes summary (legend)
    # differ in size from the individual-trace figure.
    fig.savefig(output_plot, dpi=plot_layout.FIGURE_DPI)
    plt.close(fig)


def write_sample_panel(
    sample_panels: list[SamplePanel],
    output_plot: Path,
    *,
    y_column: str,
    y_label: str,
    interval: float,
    ylim_fn: Callable[[int], tuple[float, float]],
    sample_index: int = 0,
) -> None:
    if len(sample_panels) != 1:
        raise ValueError(
            f"per-sample plots must be one axes, got {len(sample_panels)} panels"
        )
    fig, ax = open_sample_figure()
    sample, frames = sample_panels[0]
    trace_color = sample_color(sample_index)
    trace_count = 0
    for _csv_path, df in frames:
        trace_groups = df.groupby(trace_group_columns(df), sort=True, dropna=False)
        for _, roi_df in trace_groups:
            t_minutes = frame_minutes(roi_df["t"].to_numpy(dtype=float), interval)
            ax.plot(t_minutes, roi_df[y_column], color=trace_color, alpha=TRACE_ALPHA)
        trace_count += int(trace_groups.ngroups)
    ax.set_title(subplot_title(sample, trace_count))
    ax.set_xlabel("time (min)")
    ax.set_ylabel(y_label)
    y_low, y_high = ylim_fn(0)
    ax.set_ylim(y_low, y_high)
    save_sample_figure(fig, output_plot)


def write_summary_panel(
    sample_panels: list[SamplePanel],
    summaries: list[SampleSummary | None],
    output_plot: Path,
    *,
    y_label: str,
    ylim_fn: Callable[[int], tuple[float, float]],
    sample_index: int = 0,
) -> None:
    if len(sample_panels) != 1:
        raise ValueError(
            f"per-sample plots must be one axes, got {len(sample_panels)} panels"
        )
    fig, ax = open_sample_figure()
    (sample, _frames), summary = sample_panels[0], summaries[0]
    ink = sample_color(sample_index)
    if summary is None:
        ax.set_title(subplot_title(sample, 0))
        ax.set_xlabel("time (min)")
        ax.set_ylabel(y_label)
        y_low, y_high = ylim_fn(0)
        ax.set_ylim(y_low, y_high)
        save_sample_figure(fig, output_plot)
        return

    t_minutes, mean, median, q25, q75, trace_count = summary
    ax.fill_between(
        t_minutes,
        q25,
        q75,
        color=ink,
        alpha=IQR_ALPHA,
        linewidth=0,
        label="IQR",
        zorder=1,
    )
    ax.plot(
        t_minutes,
        median,
        color=median_color(ink),
        linestyle="-",
        linewidth=2.4,
        label="median",
        zorder=2,
    )
    ax.plot(
        t_minutes,
        mean,
        color=sample_color(sample_index + 2),
        linestyle="--",
        linewidth=2.0,
        label="mean",
        zorder=3,
    )
    ax.set_title(subplot_title(sample, trace_count))
    ax.set_xlabel("time (min)")
    ax.set_ylabel(y_label)
    y_low, y_high = ylim_fn(0)
    ax.set_ylim(y_low, y_high)
    ax.legend(loc="best", frameon=False)
    save_sample_figure(fig, output_plot)


def format_written_traces_plot_message(output_plot: Path) -> str:
    return f"Wrote plot: {output_plot}"


def run_plot_traces(
    *,
    metrics_dir: Path,
    interval: float,
    output: Path | None = None,
    columns: int | None = None,
    assay: Path | None = None,
) -> tuple[Path, ...]:
    if interval <= 0:
        raise ValueError(f"--interval must be > 0, got {interval}")
    workspace = infer_workspace_root(metrics_dir)
    config = load_assay_for_workspace(workspace, assay)
    mapping = require_samples(config)
    _ = columns
    tables = concat_sample_traces(workspace, mapping)
    dirnames = sample_pack_dirnames(mapping)
    written: list[Path] = []
    sample_indices = {sample: index for index, sample in enumerate(mapping)}
    jobs: list[tuple[str, pd.DataFrame, Path]] = []
    for sample, table in tables.items():
        dirname = dirnames.get(sample)
        if dirname is None:
            continue
        dest = sample_pack_dir(workspace, dirname) / "traces.png"
        if output is not None and len(tables) == 1:
            dest = output.resolve()
        if table.empty:
            area = metric_output_path(dest, "area")
            summary = summary_output_path(dest)
            for path in (dest, area, summary):
                path.unlink(missing_ok=True)
                metric_shared_y_output_path(path).unlink(missing_ok=True)
            continue
        jobs.append((sample, table, dest))
    shared_ylim = percentile_ylim(
        np.concatenate([panel_values(table, "corrected") for _, table, _ in jobs])
        if jobs
        else np.array([])
    )
    summary_values: list[np.ndarray] = []
    for _, table, dest in jobs:
        summary = sample_summary_curves(
            [(dest, table)], y_column="corrected", interval=interval
        )
        if summary is not None:
            _t, mean, median, q25, q75, _n = summary
            summary_values.extend([mean, median, q25, q75])
    shared_summary_ylim = percentile_ylim(
        np.concatenate(summary_values) if summary_values else np.array([])
    )
    area_arrays = [
        panel_values(table, "area") for _, table, _ in jobs if "area" in table.columns
    ]
    shared_area_ylim = (
        percentile_ylim(np.concatenate(area_arrays)) if area_arrays else None
    )
    for sample, table, dest in jobs:
        written.extend(
            write_sample_traces_plots(
                [(sample, [(dest, table)])],
                dest,
                interval=interval,
                columns=1,
                shared_ylim=shared_ylim,
                shared_summary_ylim=shared_summary_ylim,
                shared_area_ylim=shared_area_ylim,
                sample_index=sample_indices[sample],
            )
        )
    if not tables:
        raise ValueError("no traces panels to plot")
    return tuple(written)
