use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mplot::prelude::{
    AxesStyle, BarHStyle, BarStyle, BoxplotStyle, Color, GridPos, GridSpec, HorizontalAlignment,
    Marker, Scale, ScatterStyle, TextStyle, TickFormat, TickLabelRotation,
};

use crate::array::{
    degradation_rate_per_minute, fitted_trace_value, half_life_minutes,
    protein_degradation_rate_from_lifetime, KineticFitCoeffs,
};
use crate::csv_io::{column_index, parse_f64, read_csv};
use crate::frame_time::frame_minutes;
use crate::plot::remove_stale_plot;
use crate::plot::{
    boxplot_tick_label, boxplot_x_axis_label, boxplot_ylim, companion_plot_path,
    figure_builder_joint, figure_builder_single, full_range_ylim, log_joint_limits,
    marginal_count_ticks, percentile_ylim, sample_color, sample_labels, sample_subplot_title,
    save_figure, trace_line_style, JOINT_HIST_BINS, SAVE_PAD_SINGLE_INCHES, TRACE_ALPHA,
};
use crate::sample::{require_samples, SampleMapping};
use crate::sample_pack::{concat_kind_rows, sample_pack_dir, sample_pack_dirnames};
use crate::traces::{discover_trace_csvs, group_trace_rows, parse_trace_path, resolve_sample};
use crate::workspace_layout::{analysis_dir, results_dir};

// Display labels: Müller et al. 2024 basic model (no maturation).
// CSV column ids match field names (no alternate aliases).
// Time-valued kinetics are stored in minutes; PNG axes convert to hours.
const MINUTES_PER_HOUR: f64 = 60.0;
const ONSET_TIME_AXIS_LABEL: &str = "onset time t0 (h)";
const EXPRESSION_RATE_AXIS_LABEL: &str = "expression rate m0 k_TL";
const MRNA_LIFETIME_AXIS_LABEL: &str = "mRNA lifetime τ_mRNA (h)";
const PROTEIN_LIFETIME_AXIS_LABEL: &str = "protein lifetime τ_EGFP (h)";
const BASELINE_INTENSITY_AXIS_LABEL: &str = "baseline intensity";
const ONSET_SCATTER_PNG: &str = "expression_rate_vs_onset_time.png";
const LIFETIME_SCATTER_PNG: &str = "expression_rate_vs_mrna_lifetime.png";
const NO_SUCCESSFUL_FITS: &str = "No successful fits";

const PLOTTED_PARAMETERS: [(&str, &str, bool); 5] = [
    ("baseline_intensity", BASELINE_INTENSITY_AXIS_LABEL, false),
    ("protein_lifetime", PROTEIN_LIFETIME_AXIS_LABEL, true),
    ("mrna_lifetime", MRNA_LIFETIME_AXIS_LABEL, true),
    ("onset_time", ONSET_TIME_AXIS_LABEL, true),
    ("expression_rate", EXPRESSION_RATE_AXIS_LABEL, false),
];

#[derive(Debug, Clone)]
struct FitPlotRow {
    /// Sample index (assay order).
    sample: usize,
    pos: i64,
    roi: i64,
    success: bool,
    baseline_intensity: Option<f64>,
    protein_degradation_rate: Option<f64>,
    mrna_degradation_rate: Option<f64>,
    onset_time: Option<f64>,
    expression_amplitude: Option<f64>,
    protein_lifetime: Option<f64>,
    mrna_lifetime: Option<f64>,
    expression_rate: Option<f64>,
}

pub fn run_plot_fit(
    workspace: &Path,
    mapping: &SampleMapping,
    interval: f64,
    columns: Option<usize>,
) -> Result<(), String> {
    let _ = columns;
    let named = require_samples(mapping)?;
    let dirnames = sample_pack_dirnames(named)?;
    let labels = sample_labels(named);
    let (headers, grouped) = concat_kind_rows(workspace, named, "fit")?;
    let trace_csvs = discover_trace_csvs(&analysis_dir(workspace))?;
    let mut all_corrected = Vec::new();
    for csv_path in &trace_csvs {
        let (headers, data_rows) = read_csv(csv_path)?;
        let groups = group_trace_rows(&headers, &data_rows, "corrected")?;
        for (_roi, trace) in groups {
            all_corrected.extend(trace.iter().map(|(_, value)| *value));
        }
    }
    let shared_fit_ylim = (!all_corrected.is_empty()).then(|| percentile_ylim(&all_corrected));
    let mut all_parsed: Vec<FitPlotRow> = Vec::new();

    for (sample, rows) in grouped {
        let Some(dirname) = dirnames.get(&sample) else {
            continue;
        };
        let dest_dir = sample_pack_dir(workspace, dirname);
        if rows.is_empty() {
            for name in [
                "traces_fit.png",
                "traces_fit_shared_y.png",
                ONSET_SCATTER_PNG,
                LIFETIME_SCATTER_PNG,
            ] {
                remove_stale_plot(&dest_dir.join(name))?;
            }
            continue;
        }
        let parsed = parse_fit_rows(&headers, &rows, sample)?;
        all_parsed.extend(parsed.iter().cloned());
        let sample_csvs: Vec<PathBuf> = trace_csvs
            .iter()
            .filter(|path| resolve_sample(path, named).ok() == Some(sample))
            .cloned()
            .collect();
        write_fitted_trace_plots(
            &parsed,
            &sample_csvs,
            &dest_dir.join("traces_fit.png"),
            interval,
            named,
            shared_fit_ylim,
        )?;
        write_optional_kinetic_joint_scatter(
            &parsed,
            &dest_dir.join(ONSET_SCATTER_PNG),
            &labels,
            |row| row.onset_time.map(|minutes| minutes / MINUTES_PER_HOUR),
            |row| row.expression_rate,
            ONSET_TIME_AXIS_LABEL,
            EXPRESSION_RATE_AXIS_LABEL,
        )?;
        write_optional_kinetic_joint_scatter(
            &parsed,
            &dest_dir.join(LIFETIME_SCATTER_PNG),
            &labels,
            |row| row.mrna_lifetime.map(|minutes| minutes / MINUTES_PER_HOUR),
            |row| row.expression_rate,
            MRNA_LIFETIME_AXIS_LABEL,
            EXPRESSION_RATE_AXIS_LABEL,
        )?;
    }
    let results_root = results_dir(workspace);
    for (parameter, label, as_hours) in PLOTTED_PARAMETERS {
        let dest = results_root.join(format!("{parameter}.png"));
        if all_parsed.is_empty() {
            remove_stale_plot(&dest)?;
        } else {
            write_fit_boxplot(
                &all_parsed,
                parameter,
                label,
                &dest,
                &labels,
                false,
                as_hours,
            )?;
        }
    }
    Ok(())
}

fn parse_fit_rows(
    headers: &[String],
    rows: &[Vec<String>],
    sample: usize,
) -> Result<Vec<FitPlotRow>, String> {
    load_fit_from_headers(headers, rows, sample)
}

fn load_fit_from_headers(
    headers: &[String],
    rows: &[Vec<String>],
    sample: usize,
) -> Result<Vec<FitPlotRow>, String> {
    let pos_index = column_index(headers, "pos");
    let roi_index = column_index(headers, "roi").ok_or("missing roi")?;
    let success_index = column_index(headers, "success").ok_or("missing success")?;

    let read_opt = |row: &Vec<String>, name: &str| -> Option<f64> {
        column_index(headers, name).and_then(|index| parse_f64(&row[index]))
    };

    let mut parsed = Vec::new();
    for row in rows {
        let pos = pos_index
            .and_then(|index| parse_f64(&row[index]).map(|value| value as i64))
            .unwrap_or(0);
        let roi = parse_f64(&row[roi_index]).ok_or("invalid roi")? as i64;
        let success = row[success_index].trim().eq_ignore_ascii_case("true");
        let protein_rate_on_disk = read_opt(row, "protein_degradation_rate");
        let mrna_rate_on_disk = read_opt(row, "mrna_degradation_rate");
        let amplitude_on_disk = read_opt(row, "expression_amplitude");
        let protein_lifetime = read_opt(row, "protein_lifetime")
            .or_else(|| protein_rate_on_disk.map(half_life_minutes));
        let mrna_lifetime =
            read_opt(row, "mrna_lifetime").or_else(|| mrna_rate_on_disk.map(half_life_minutes));
        let protein_degradation_rate = protein_rate_on_disk
            .or_else(|| protein_lifetime.map(protein_degradation_rate_from_lifetime));
        let mrna_degradation_rate =
            mrna_rate_on_disk.or_else(|| mrna_lifetime.map(degradation_rate_per_minute));
        let rate_difference = mrna_degradation_rate
            .zip(protein_degradation_rate)
            .map(|(mrna, protein)| mrna - protein);
        let expression_rate = read_opt(row, "expression_rate")
            .or_else(|| amplitude_on_disk.zip(rate_difference).map(|(a, d)| a * d));
        let expression_amplitude =
            amplitude_on_disk.or_else(|| expression_rate.zip(rate_difference).map(|(r, d)| r / d));
        parsed.push(FitPlotRow {
            sample,
            pos,
            roi,
            success,
            baseline_intensity: read_opt(row, "baseline_intensity"),
            protein_degradation_rate,
            mrna_degradation_rate,
            onset_time: read_opt(row, "onset_time"),
            expression_amplitude,
            protein_lifetime,
            mrna_lifetime,
            expression_rate,
        });
    }
    if parsed.is_empty() {
        return Err("fit table has no rows".to_string());
    }
    Ok(parsed)
}

fn parameter_value(row: &FitPlotRow, parameter: &str) -> Option<f64> {
    match parameter {
        "baseline_intensity" => row.baseline_intensity,
        "protein_lifetime" => row
            .protein_lifetime
            .filter(|value| row.success && value.is_finite() && *value > 0.0),
        "mrna_lifetime" => row.mrna_lifetime,
        "onset_time" => row.onset_time,
        "expression_rate" => row.expression_rate,
        _ => None,
    }
}

fn write_fit_boxplot(
    rows: &[FitPlotRow],
    parameter: &str,
    ylabel: &str,
    output_plot: &Path,
    labels: &BTreeMap<usize, String>,
    log_scale: bool,
    as_hours: bool,
) -> Result<(), String> {
    let mut grouped: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for row in rows {
        let Some(mut value) = parameter_value(row, parameter) else {
            continue;
        };
        if as_hours {
            value /= MINUTES_PER_HOUR;
        }
        if log_scale && value <= 0.0 {
            continue;
        }
        grouped.entry(row.sample).or_default().push(value);
    }
    if grouped.is_empty() {
        if !rows.iter().any(|row| row.success) {
            return write_fit_placeholder(output_plot, NO_SUCCESSFUL_FITS);
        }
        if parameter == "protein_lifetime" {
            return write_fit_placeholder(output_plot, "Protein lifetime not measured");
        }
        return Err(format!(
            "No finite rows available to plot parameter {parameter:?}"
        ));
    }

    let samples: Vec<usize> = grouped.keys().copied().collect();
    let grouped_values: Vec<Vec<f64>> = samples
        .iter()
        .map(|sample| grouped.get(sample).cloned().unwrap_or_default())
        .collect();
    let ticks: Vec<i32> = (1..=samples.len()).map(|index| index as i32).collect();
    let tick_labels: Vec<String> = samples
        .iter()
        .enumerate()
        .map(|(index, sample)| boxplot_tick_label(*sample, grouped_values[index].len(), labels))
        .collect();
    let (y_low, y_high) = boxplot_ylim(&grouped_values);
    let x_label = boxplot_x_axis_label().to_string();
    let ylabel = ylabel.to_string();

    let figure = figure_builder_single()
        .panel(GridPos::new(1, 1, 1), move |p| {
            let mut axes = AxesStyle::new()
                .despine()
                .x_label(x_label)
                .y_label(ylabel)
                .x_tick_labels(&ticks, &tick_labels)
                .x_tick_label_rotation(TickLabelRotation::Degrees(-30));
            if log_scale {
                axes = axes.y_scale(Scale::Log);
            } else {
                axes = axes.y_range(y_low, y_high);
            }
            p.boxplot(&grouped_values, BoxplotStyle::new()).axes(axes);
        })
        .build()
        .map_err(|error| error.to_string())?;

    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

fn write_fit_placeholder(output_plot: &Path, message: &str) -> Result<(), String> {
    let figure = figure_builder_single()
        .panel(GridPos::new(1, 1, 1), |p| {
            p.text(
                0.5,
                0.5,
                message,
                TextStyle::new()
                    .fontsize(17.0)
                    .ha(HorizontalAlignment::Center),
            )
            .axes(
                AxesStyle::new()
                    .x_range(0.0, 1.0)
                    .y_range(0.0, 1.0)
                    .hide(true),
            );
        })
        .build()
        .map_err(|error| error.to_string())?;
    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

fn successful_finite_xy(row: &FitPlotRow, x: Option<f64>, y: Option<f64>) -> Option<(f64, f64)> {
    if !row.success {
        return None;
    }
    let x = x.filter(|value| value.is_finite())?;
    let y = y.filter(|value| value.is_finite())?;
    Some((x, y))
}

fn positive_xy(x: f64, y: f64) -> Option<(f64, f64)> {
    (x > 0.0 && y > 0.0).then_some((x, y))
}

fn collect_positive_scatter_xy(
    rows: &[FitPlotRow],
    x_of: impl Fn(&FitPlotRow) -> Option<f64>,
    y_of: impl Fn(&FitPlotRow) -> Option<f64>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut sample = rows.first().map(|row| row.sample).unwrap_or(0);
    for row in rows {
        let Some((x, y)) = successful_finite_xy(row, x_of(row), y_of(row)) else {
            continue;
        };
        let Some((x, y)) = positive_xy(x, y) else {
            continue;
        };
        sample = row.sample;
        xs.push(x);
        ys.push(y);
    }
    (xs, ys, sample)
}

fn logspace_edges(low: f64, high: f64, n_bins: usize) -> Vec<f64> {
    let log_lo = low.log10();
    let log_hi = high.log10();
    (0..=n_bins)
        .map(|i| 10.0_f64.powf(log_lo + (log_hi - log_lo) * (i as f64) / n_bins as f64))
        .collect()
}

fn histogram_counts(values: &[f64], edges: &[f64]) -> Vec<f64> {
    let n_bins = edges.len().saturating_sub(1);
    let mut counts = vec![0.0; n_bins];
    if n_bins == 0 {
        return counts;
    }
    let first = edges[0];
    let last = edges[n_bins];
    for &value in values {
        if value < first || value > last {
            continue;
        }
        let mut index = n_bins - 1;
        for i in 0..n_bins {
            if value < edges[i + 1] {
                index = i;
                break;
            }
        }
        counts[index] += 1.0;
    }
    counts
}

fn log_lerp(low: f64, high: f64, t: f64) -> f64 {
    10.0_f64.powf(low.log10() + t * (high.log10() - low.log10()))
}

/// One matplotlib `hist` bar: width is `diff(bins)`, centered, `linewidth=0`.
fn hist_bar_style(color: Color, width: f64) -> BarStyle {
    BarStyle::new()
        .color(color)
        .alpha(0.75)
        .width(width)
        .edge_color(color)
        .edge_width(0.0)
}

fn hist_barh_style(color: Color, height: f64) -> BarHStyle {
    BarHStyle::new()
        .color(color)
        .alpha(0.75)
        .height(height)
        .edge_color(color)
        .edge_width(0.0)
}

fn pearson_r(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let den_x: f64 = x.iter().map(|value| (value - mean_x).powi(2)).sum();
    let den_y: f64 = y.iter().map(|value| (value - mean_y).powi(2)).sum();
    // A constant axis has no correlation. `pearsonr` reports that as r = 0.
    if den_x == 0.0 || den_y == 0.0 {
        return None;
    }
    marray::sp::stats::pearsonr(
        &marray::np::array(x.to_vec()),
        &marray::np::array(y.to_vec()),
    )
    .ok()
    .map(|(coefficient, _p_value)| coefficient)
    .filter(|coefficient| coefficient.is_finite())
}

fn pearson_annotation(r: Option<f64>, n: usize) -> String {
    match r {
        Some(value) => format!("r = {value:.2}\nn = {n}"),
        None => format!("n = {n}"),
    }
}

fn scatter_marker_style(color: Color) -> ScatterStyle {
    ScatterStyle::new()
        .color(color)
        .marker(Marker::Circle)
        .alpha(0.55)
        .size(36.0)
        .edge_width(0.0)
}

fn write_optional_kinetic_joint_scatter(
    rows: &[FitPlotRow],
    output_plot: &Path,
    labels: &BTreeMap<usize, String>,
    x_of: impl Fn(&FitPlotRow) -> Option<f64>,
    y_of: impl Fn(&FitPlotRow) -> Option<f64>,
    xlabel: &str,
    ylabel: &str,
) -> Result<(), String> {
    write_kinetic_joint_scatter(rows, output_plot, labels, x_of, y_of, xlabel, ylabel).map(|_| ())
}

#[allow(clippy::too_many_arguments)]
fn write_kinetic_joint_scatter(
    rows: &[FitPlotRow],
    output_plot: &Path,
    labels: &BTreeMap<usize, String>,
    x_of: impl Fn(&FitPlotRow) -> Option<f64>,
    y_of: impl Fn(&FitPlotRow) -> Option<f64>,
    xlabel: &str,
    ylabel: &str,
) -> Result<bool, String> {
    let (xs, ys, sample) = collect_positive_scatter_xy(rows, x_of, y_of);
    if xs.is_empty() {
        remove_stale_plot(output_plot)?;
        return Ok(false);
    }
    let name = labels
        .get(&sample)
        .cloned()
        .unwrap_or_else(|| format!("sample {sample}"));
    let color = sample_color(sample);
    write_log_joint_scatter(xs, ys, output_plot, xlabel, ylabel, name, color)?;
    Ok(true)
}

fn write_log_joint_scatter(
    xs: Vec<f64>,
    ys: Vec<f64>,
    output_plot: &Path,
    xlabel: &str,
    ylabel: &str,
    title: String,
    color: Color,
) -> Result<(), String> {
    let (x_low, x_high) = log_joint_limits(&xs);
    let (y_low, y_high) = log_joint_limits(&ys);
    let annotation = pearson_annotation(pearson_r(&xs, &ys), xs.len());
    let text_x = log_lerp(x_low, x_high, 0.05);
    let x_edges = logspace_edges(x_low, x_high, JOINT_HIST_BINS);
    let y_edges = logspace_edges(y_low, y_high, JOINT_HIST_BINS);
    let x_counts = histogram_counts(&xs, &x_edges);
    let y_counts = histogram_counts(&ys, &y_edges);
    let x_count_peak = x_counts.iter().copied().fold(0.0_f64, f64::max);
    let y_count_peak = y_counts.iter().copied().fold(0.0_f64, f64::max);
    let (x_count_max, top_y_ticks, top_y_labels) = marginal_count_ticks(x_count_peak, 3);
    let (y_count_max, right_x_ticks, right_x_labels) = marginal_count_ticks(y_count_peak, 2);
    let xlabel = xlabel.to_string();
    let ylabel = ylabel.to_string();
    // Three rows of ten for the marginal, matching matplotlib's attached hist
    // (`JOINT_HIST_FRAC` is 22% of the main axes, not a crushed fifth).
    let gs = GridSpec::new(10, 5);

    let figure = figure_builder_joint()
        .panel(gs.span(0, 0, 3, 4), {
            let x_edges = x_edges.clone();
            let x_counts = x_counts.clone();
            let title = title.clone();
            move |p| {
                for (index, count) in x_counts.iter().enumerate() {
                    if *count <= 0.0 {
                        continue;
                    }
                    let left = x_edges[index];
                    let right = x_edges[index + 1];
                    let width = right - left;
                    if width <= 0.0 {
                        continue;
                    }
                    p.bar(
                        &[left + width / 2.0],
                        &[*count],
                        hist_bar_style(color, width),
                    );
                }
                p.axes(
                    AxesStyle::new()
                        .title(title)
                        .x_scale(Scale::Log)
                        .x_range(x_low, x_high)
                        .y_range(0.0, x_count_max)
                        .y_tick_format(TickFormat::Integer)
                        .y_tick_labels(&top_y_ticks, &top_y_labels)
                        // Shared with the scatter: no x labels or marks.
                        .x_tick_labels(&[x_low], &[""])
                        .hide_x_ticks(true),
                );
            }
        })
        .panel(gs.span(3, 0, 7, 4), {
            let xs = xs.clone();
            let ys = ys.clone();
            let xlabel = xlabel.clone();
            let ylabel = ylabel.clone();
            let annotation = annotation.clone();
            move |p| {
                p.scatter(&xs, &ys, scatter_marker_style(color));
                // Plotters drops `\n` inside a single Text element, so stack
                // each annotation line explicitly to avoid `r = -0.38n = 115`.
                for (line_index, line) in annotation.lines().enumerate() {
                    let y_pos = log_lerp(y_low, y_high, 0.93 - 0.075 * line_index as f64);
                    p.text(
                        text_x,
                        y_pos,
                        line.to_string(),
                        TextStyle::new().fontsize(16.0),
                    );
                }
                p.axes(
                    AxesStyle::new()
                        .x_label(xlabel)
                        .y_label(ylabel)
                        .x_scale(Scale::Log)
                        .y_scale(Scale::Log)
                        .x_range(x_low, x_high)
                        .y_range(y_low, y_high),
                );
            }
        })
        .panel(gs.span(3, 4, 7, 1), move |p| {
            for (index, count) in y_counts.iter().enumerate() {
                if *count <= 0.0 {
                    continue;
                }
                let bottom = y_edges[index];
                let top = y_edges[index + 1];
                let height = top - bottom;
                if height <= 0.0 {
                    continue;
                }
                p.barh(
                    &[bottom + height / 2.0],
                    &[*count],
                    hist_barh_style(color, height),
                );
            }
            p.axes(
                AxesStyle::new()
                    .y_scale(Scale::Log)
                    .y_range(y_low, y_high)
                    .x_range(0.0, y_count_max)
                    .x_tick_format(TickFormat::Integer)
                    .x_tick_labels(&right_x_ticks, &right_x_labels)
                    // Shared with the scatter: no y labels or marks.
                    .y_tick_labels(&[y_low], &[""])
                    .hide_y_ticks(true),
            );
        })
        .build()
        .map_err(|error| error.to_string())?;
    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

fn write_fitted_trace_plots(
    fit_rows: &[FitPlotRow],
    trace_csvs: &[PathBuf],
    output_plot: &Path,
    interval: f64,
    mapping: &SampleMapping,
    shared_ylim: Option<(f64, f64)>,
) -> Result<(), String> {
    let fit_lookup: BTreeMap<(i64, i64), &FitPlotRow> = fit_rows
        .iter()
        .filter(|row| row.success)
        .map(|row| ((row.pos, row.roi), row))
        .collect();
    if fit_lookup.is_empty() {
        write_fit_placeholder(output_plot, NO_SUCCESSFUL_FITS)?;
        return write_fit_placeholder(
            &companion_plot_path(output_plot, "shared_y"),
            NO_SUCCESSFUL_FITS,
        );
    }

    let mut series: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut corrected_values = Vec::new();
    let mut max_t = 0.0f64;
    let mut matched_traces = 0usize;
    let mut sample = fit_rows.first().map(|row| row.sample).unwrap_or(0);

    for csv_path in trace_csvs {
        let (headers, data_rows) = read_csv(csv_path)?;
        if let Ok(index) = resolve_sample(csv_path, mapping) {
            sample = index;
        }
        let (position, _channel) = parse_trace_path(csv_path)?;
        let groups = group_trace_rows(&headers, &data_rows, "corrected")?;

        for (roi, mut trace) in groups {
            corrected_values.extend(trace.iter().map(|(_, value)| *value));
            let Some(fit_row) = fit_lookup.get(&(position as i64, roi)) else {
                continue;
            };
            trace.sort_by(|left, right| {
                left.0
                    .partial_cmp(&right.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let labels: Vec<f64> = trace.iter().map(|(t, _)| *t).collect();
            let x = frame_minutes(&labels, interval);
            if let Some(last) = x.last().copied() {
                max_t = max_t.max(last);
            }
            let coeffs = fit_row.kinetic_coeffs();
            let y: Vec<f64> = x.iter().map(|t| fitted_trace_value(*t, &coeffs)).collect();
            series.push((x, y));
            matched_traces += 1;
        }
    }

    if matched_traces == 0 {
        return Err("No successful fit rows matched the inferred trace CSVs".to_string());
    }

    let local_ylim = full_range_ylim(&corrected_values);
    let color = sample_color(sample);
    let title = sample_subplot_title(sample, matched_traces, mapping);
    save_fitted_trace_figure(
        &series,
        output_plot,
        title.clone(),
        color,
        local_ylim,
        max_t,
    )?;
    if let Some(shared) = shared_ylim {
        save_fitted_trace_figure(
            &series,
            &companion_plot_path(output_plot, "shared_y"),
            title,
            color,
            shared,
            max_t,
        )?;
    }
    Ok(())
}

fn save_fitted_trace_figure(
    series: &[(Vec<f64>, Vec<f64>)],
    output_plot: &Path,
    title: String,
    color: Color,
    ylim: (f64, f64),
    max_t: f64,
) -> Result<(), String> {
    let (y_low, y_high) = ylim;
    let series = series.to_vec();
    let figure = figure_builder_single()
        .panel(GridPos::new(1, 1, 1), move |p| {
            for (x, y) in &series {
                p.line(x, y, trace_line_style(color, TRACE_ALPHA));
            }
            p.axes(
                AxesStyle::new()
                    .despine()
                    .title(title)
                    .x_label("time (min)")
                    .y_label("intensity")
                    .y_range(y_low, y_high)
                    .x_range(0.0, max_t.max(1.0))
                    .y_tick_format(TickFormat::Scientific),
            );
        })
        .build()
        .map_err(|error| error.to_string())?;
    save_figure(&figure, output_plot, SAVE_PAD_SINGLE_INCHES)
}

impl FitPlotRow {
    fn kinetic_coeffs(&self) -> KineticFitCoeffs {
        KineticFitCoeffs {
            baseline_intensity: self.baseline_intensity.unwrap_or(0.0),
            protein_degradation_rate: self.protein_degradation_rate.unwrap_or(0.0),
            mrna_degradation_rate: self.mrna_degradation_rate.unwrap_or(0.0),
            onset_time: self.onset_time.unwrap_or(0.0),
            expression_amplitude: self.expression_amplitude.unwrap_or(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{fitted_trace_value, load_fit_from_headers, parameter_value, pearson_r};

    #[test]
    fn plot_rows_reconstruct_unmeasured_and_legacy_protein_lifetimes() {
        let headers = [
            "roi",
            "success",
            "baseline_intensity",
            "onset_time",
            "expression_rate",
            "mrna_lifetime",
            "protein_lifetime",
        ]
        .map(str::to_owned);
        let rows = [
            ["1", "true", "3", "7", "2", "10", "0"],
            ["2", "true", "3", "7", "2", "10", "20"],
        ]
        .map(|row| row.into_iter().map(str::to_owned).collect());
        let parsed = load_fit_from_headers(&headers, &rows, 0).expect("fit rows");
        let unmeasured = parsed[0].kinetic_coeffs();
        let legacy = parsed[1].kinetic_coeffs();
        assert_eq!(parameter_value(&parsed[0], "protein_lifetime"), None);
        assert_eq!(parameter_value(&parsed[1], "protein_lifetime"), Some(20.0));
        assert_eq!(unmeasured.protein_degradation_rate, 0.0);
        assert_eq!(
            legacy.protein_degradation_rate,
            std::f64::consts::LN_2 / 20.0
        );
        assert_eq!(fitted_trace_value(7.0, &unmeasured), 3.0);
        assert!(
            (fitted_trace_value(17.0, &unmeasured) - (3.0 + 10.0 / std::f64::consts::LN_2)).abs()
                < 1e-12
        );
        assert!(
            (fitted_trace_value(27.0, &legacy) - (3.0 + 10.0 / std::f64::consts::LN_2)).abs()
                < 1e-12
        );
    }

    #[test]
    fn pearson_r_perfect_positive() {
        let x = [1.0, 2.0, 3.0];
        let y = [1.0, 2.0, 3.0];
        let r = pearson_r(&x, &y).expect("r");
        assert!((r - 1.0).abs() < 1e-12);
    }

    #[test]
    fn pearson_r_perfect_negative() {
        let x = [1.0, 2.0, 3.0];
        let y = [3.0, 2.0, 1.0];
        let r = pearson_r(&x, &y).expect("r");
        assert!((r + 1.0).abs() < 1e-12);
    }

    #[test]
    fn pearson_r_none_when_degenerate() {
        assert_eq!(pearson_r(&[1.0], &[2.0]), None);
        assert_eq!(pearson_r(&[1.0, 1.0], &[2.0, 3.0]), None);
    }
}
