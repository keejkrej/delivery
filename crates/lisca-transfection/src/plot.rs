//! Shared plotting helpers used across assay pipelines.

mod mplot_config;
mod util;

use mplot_config::{median_color, IQR_ALPHA};
pub(crate) use mplot_config::{sample_color, TRACE_ALPHA};

// Plot builder re-exports used across assay plot modules.
#[allow(unused_imports)]
pub use mplot_config::{
    figure_builder_joint, figure_builder_single, save_figure, trace_line_style, FIGURE_DPI,
    FIGURE_SINGLE_HEIGHT_IN, FIGURE_SINGLE_WIDTH_IN, SAVE_PAD_SINGLE_INCHES,
};
#[allow(unused_imports)] // re-exported public API for assay modules / bins
pub use util::{
    boxplot_tick_label, boxplot_x_axis_label, boxplot_ylim, expand_degenerate_ylim,
    full_range_ylim, log_joint_limits, marginal_count_ticks, percentile_ylim, percentile_ylim_with,
    sample_labels, sample_subplot_title, DEFAULT_PLOT_COLUMNS, JOINT_HIST_BINS,
};

use std::collections::BTreeMap;
use std::path::Path;

use mplot::prelude::{AxesStyle, FillBetweenStyle, GridPos, LegendStyle, LineDash, TickFormat};

use super::array::quantile;
use super::frame_time::frame_minutes;
use super::sample::SampleMapping;
use super::traces::TracePanel;

pub(crate) fn remove_stale_plot(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("could not remove {}: {error}", path.display())),
    }
}

/// Write individual-trace plot plus mean/median/IQR summary.
///
/// Outputs (when primary is `traces.png`): `traces.png`, `traces_shared_y.png`,
/// `traces_summary.png`, `traces_summary_shared_y.png`. For `area.png`, pass
/// `include_summary = false` (still writes `area_shared_y.png` when `shared_ylim`
/// is set). Shared-y ylims are computed across all samples by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_metric_plots(
    panels: &[TracePanel],
    output_plot: &Path,
    y_label: &str,
    interval: f64,
    mapping: &SampleMapping,
    include_summary: bool,
    shared_ylim: Option<(f64, f64)>,
    shared_summary_ylim: Option<(f64, f64)>,
) -> Result<(), String> {
    if panels.iter().all(|panel| panel.traces.is_empty()) {
        remove_stale_plot(output_plot)?;
        remove_stale_plot(&companion_plot_path(output_plot, "shared_y"))?;
        if include_summary {
            let summary_plot = companion_plot_path(output_plot, "summary");
            remove_stale_plot(&summary_plot)?;
            remove_stale_plot(&companion_plot_path(&summary_plot, "shared_y"))?;
        }
        return Ok(());
    }
    let panel_ylims: Vec<(f64, f64)> = panels
        .iter()
        .map(|panel| full_range_ylim(&panel.y_values))
        .collect();
    write_sample_panel(panels, output_plot, y_label, interval, mapping, |index| {
        panel_ylims.get(index).copied().unwrap_or((0.0, 1.0))
    })?;
    if let Some(shared) = shared_ylim {
        write_sample_panel(
            panels,
            &companion_plot_path(output_plot, "shared_y"),
            y_label,
            interval,
            mapping,
            |_| shared,
        )?;
    }
    if include_summary {
        let summary_plot = companion_plot_path(output_plot, "summary");
        write_summary_metric_plots(panels, &summary_plot, y_label, interval, mapping, None)?;
        if let Some(shared) = shared_summary_ylim {
            write_summary_metric_plots(
                panels,
                &companion_plot_path(&summary_plot, "shared_y"),
                y_label,
                interval,
                mapping,
                Some(shared),
            )?;
        }
    }
    Ok(())
}

pub(crate) fn companion_plot_path(primary: &Path, suffix: &str) -> std::path::PathBuf {
    let stem = primary
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("plot");
    primary.with_file_name(format!("{stem}_{suffix}.png"))
}

pub(crate) fn shared_summary_ylim(panels: &[TracePanel], interval: f64) -> (f64, f64) {
    let mut values = Vec::new();
    for panel in panels {
        if let Some(summary) = sample_summary_curves(&panel.traces, interval) {
            values.extend_from_slice(&summary.mean);
            values.extend_from_slice(&summary.median);
            values.extend_from_slice(&summary.q25);
            values.extend_from_slice(&summary.q75);
        }
    }
    percentile_ylim(&values)
}

fn write_summary_metric_plots(
    panels: &[TracePanel],
    output_plot: &Path,
    y_label: &str,
    interval: f64,
    mapping: &SampleMapping,
    shared_ylim: Option<(f64, f64)>,
) -> Result<(), String> {
    let summaries: Vec<Option<SampleSummary>> = panels
        .iter()
        .map(|panel| sample_summary_curves(&panel.traces, interval))
        .collect();
    let panel_ylims: Vec<(f64, f64)> = summaries
        .iter()
        .map(|summary| summary_ylim(summary.as_ref()))
        .collect();
    write_summary_panel(panels, &summaries, output_plot, y_label, mapping, |index| {
        shared_ylim.unwrap_or_else(|| panel_ylims.get(index).copied().unwrap_or((0.0, 1.0)))
    })?;
    Ok(())
}

#[derive(Debug, Clone)]
struct SampleSummary {
    t_minutes: Vec<f64>,
    mean: Vec<f64>,
    median: Vec<f64>,
    q25: Vec<f64>,
    q75: Vec<f64>,
    trace_count: usize,
}

fn sample_summary_curves(traces: &[Vec<(f64, f64)>], interval: f64) -> Option<SampleSummary> {
    // Align ROI traces on time (minutes); key microseconds so near-equal floats group.
    let mut by_time: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
    let mut trace_count = 0usize;
    for trace in traces {
        let finite: Vec<(f64, f64)> = trace
            .iter()
            .copied()
            .filter(|(t, y)| t.is_finite() && y.is_finite())
            .collect();
        if finite.is_empty() {
            continue;
        }
        let labels: Vec<f64> = finite.iter().map(|(t, _)| *t).collect();
        let minutes = frame_minutes(&labels, interval);
        for (minute, (_, y)) in minutes.iter().zip(finite.iter()) {
            let key = (minute * 1_000_000.0).round() as i64;
            by_time.entry(key).or_default().push(*y);
        }
        trace_count += 1;
    }
    if by_time.is_empty() || trace_count == 0 {
        return None;
    }

    let mut t_minutes = Vec::with_capacity(by_time.len());
    let mut mean = Vec::with_capacity(by_time.len());
    let mut median = Vec::with_capacity(by_time.len());
    let mut q25 = Vec::with_capacity(by_time.len());
    let mut q75 = Vec::with_capacity(by_time.len());
    for (key, values) in by_time {
        t_minutes.push(key as f64 / 1_000_000.0);
        let n = values.len() as f64;
        mean.push(values.iter().sum::<f64>() / n);
        median.push(quantile(&values, 0.5));
        q25.push(quantile(&values, 0.25));
        q75.push(quantile(&values, 0.75));
    }
    Some(SampleSummary {
        t_minutes,
        mean,
        median,
        q25,
        q75,
        trace_count,
    })
}

fn summary_ylim(summary: Option<&SampleSummary>) -> (f64, f64) {
    let Some(summary) = summary else {
        return (0.0, 1.0);
    };
    let mut values = Vec::with_capacity(
        summary.mean.len() + summary.median.len() + summary.q25.len() + summary.q75.len(),
    );
    values.extend_from_slice(&summary.mean);
    values.extend_from_slice(&summary.median);
    values.extend_from_slice(&summary.q25);
    values.extend_from_slice(&summary.q75);
    percentile_ylim(&values)
}

fn require_single_panel(panels: &[TracePanel]) -> Result<(), String> {
    if panels.len() != 1 {
        return Err(format!(
            "per-sample plots must be one axes, got {} panels",
            panels.len()
        ));
    }
    Ok(())
}

fn write_sample_panel(
    panels: &[TracePanel],
    output_plot: &Path,
    y_label: &str,
    interval: f64,
    mapping: &SampleMapping,
    ylim_for_panel: impl Fn(usize) -> (f64, f64),
) -> Result<(), String> {
    require_single_panel(panels)?;
    let panel = &panels[0];
    let (y_low, y_high) = ylim_for_panel(0);
    let max_t = panel
        .traces
        .iter()
        .map(|trace| {
            let labels: Vec<f64> = trace.iter().map(|point| point.0).collect();
            frame_minutes(&labels, interval)
                .into_iter()
                .fold(0.0_f64, f64::max)
        })
        .fold(0.0_f64, f64::max);
    let color = sample_color(panel.sample);
    let title = sample_subplot_title(panel.sample, panel.traces.len(), mapping);
    let traces = panel.traces.clone();
    let y_label = y_label.to_string();
    // Intensity traces (not area) use scientific y-tick labels.
    let y_scientific = y_label.contains("intensity");

    let figure = figure_builder_single()
        .panel(GridPos::new(1, 1, 1), move |axes| {
            for trace in &traces {
                let labels: Vec<f64> = trace.iter().map(|(time, _)| *time).collect();
                let x = frame_minutes(&labels, interval);
                let y: Vec<f64> = trace.iter().map(|(_, value)| *value).collect();
                axes.line(&x, &y, trace_line_style(color, TRACE_ALPHA));
            }
            let mut style = AxesStyle::new()
                .despine()
                .title(title)
                .x_label("time (min)")
                .y_label(y_label)
                .y_range(y_low, y_high)
                .x_range(0.0, max_t.max(interval));
            if y_scientific {
                style = style.y_tick_format(TickFormat::Scientific);
            }
            axes.axes(style);
        })
        .build()
        .map_err(|error| error.to_string())?;
    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

fn write_summary_panel(
    panels: &[TracePanel],
    summaries: &[Option<SampleSummary>],
    output_plot: &Path,
    y_label: &str,
    mapping: &SampleMapping,
    ylim_for_panel: impl Fn(usize) -> (f64, f64),
) -> Result<(), String> {
    require_single_panel(panels)?;
    let panel = &panels[0];
    let (y_low, y_high) = ylim_for_panel(0);
    let color = sample_color(panel.sample);
    let mean_color = sample_color(panel.sample + 2);
    let y_label = y_label.to_string();
    let y_scientific = y_label.contains("intensity");
    let summary = summaries.first().and_then(|value| value.as_ref()).cloned();
    let title = sample_subplot_title(
        panel.sample,
        summary.as_ref().map(|s| s.trace_count).unwrap_or(0),
        mapping,
    );

    let figure = figure_builder_single()
        .panel(GridPos::new(1, 1, 1), move |p| {
            let max_t = if let Some(summary) = summary.as_ref() {
                p.fill_between(
                    &summary.t_minutes,
                    &summary.q25,
                    &summary.q75,
                    FillBetweenStyle::new()
                        .color(color)
                        .alpha(IQR_ALPHA)
                        .label("IQR"),
                );
                p.line(
                    &summary.t_minutes,
                    &summary.median,
                    trace_line_style(median_color(color), 1.0)
                        .width(2.4)
                        .dash(LineDash::Solid)
                        .label("median"),
                );
                p.line(
                    &summary.t_minutes,
                    &summary.mean,
                    trace_line_style(mean_color, 1.0)
                        .width(2.0)
                        .dash(LineDash::Dashed)
                        .label("mean"),
                );
                summary
                    .t_minutes
                    .iter()
                    .copied()
                    .fold(0.0f64, f64::max)
                    .max(1.0)
            } else {
                1.0
            };

            let mut axes = AxesStyle::new()
                .despine()
                .title(title)
                .x_label("time (min)")
                .y_label(y_label)
                .y_range(y_low, y_high)
                .x_range(0.0, max_t);
            if y_scientific {
                axes = axes.y_tick_format(TickFormat::Scientific);
            }
            if summary.is_some() {
                axes = axes.legend(LegendStyle::show());
            }
            p.axes(axes);
        })
        .build()
        .map_err(|error| error.to_string())?;
    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_uses_sample_ink_and_distinct_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("summary.svg");
        let panel = TracePanel {
            sample: 1,
            traces: vec![
                vec![(0.0, 1.0), (1.0, 2.0)],
                vec![(0.0, 2.0), (1.0, 4.0)],
                vec![(0.0, 6.0), (1.0, 8.0)],
            ],
            y_values: vec![],
        };
        let summary = sample_summary_curves(&panel.traces, 10.0);
        write_summary_panel(
            &[panel],
            &[summary],
            &path,
            "intensity",
            &SampleMapping::default(),
            |_| (0.0, 10.0),
        )
        .unwrap();

        let svg = std::fs::read_to_string(path).unwrap();
        assert!(svg.contains("fill=\"#F4F7FA\""));
        assert!(svg.contains("fill=\"#FBFDFF\""));
        assert!(svg.contains("stroke=\"#56718D\""));
        // Assay sample 1 is amber even in a single-panel figure.
        assert!(svg
            .lines()
            .any(|line| { line.contains("fill=\"#A86400\"") && line.contains("opacity=\"0.239") }));
        assert!(svg.contains("stroke=\"#7E4B00\"")); // dark amber median
        assert!(svg.contains("stroke=\"#007A64\"")); // teal mean
        assert_eq!(sample_color(9), sample_color(1));
    }
}
