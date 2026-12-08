use std::collections::BTreeMap;

use crate::array::percentile;
use crate::sample::SampleMapping;

/// Historical CLI default when callers pass an explicit `--columns` (unused).
pub const DEFAULT_PLOT_COLUMNS: usize = 3;

/// Sample names keyed by Sample index (assay order).
pub fn sample_labels(mapping: &SampleMapping) -> BTreeMap<usize, String> {
    mapping
        .iter()
        .enumerate()
        .map(|(index, sample)| (index, sample.name.clone()))
        .collect()
}

fn sample_label(sample: usize, mapping: &SampleMapping) -> String {
    mapping
        .get(sample)
        .map(|entry| entry.name.clone())
        .unwrap_or_else(|| format!("sample {sample}"))
}

/// Y-limits: ``low_margin * p_lo`` … ``p_hi / high_margin``.
///
/// Default matches transfection Python: ``0.1 * p1`` … ``p99 / 0.9``.
pub fn percentile_ylim(values: &[f64]) -> (f64, f64) {
    percentile_ylim_with(values, 1.0, 99.0, 0.1, 0.9)
}

pub fn percentile_ylim_with(
    values: &[f64],
    low_percentile: f64,
    high_percentile: f64,
    low_margin: f64,
    high_margin: f64,
) -> (f64, f64) {
    let finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    if !(0.0 < low_margin && low_margin <= 1.0) || !(0.0 < high_margin && high_margin <= 1.0) {
        return (0.0, 1.0);
    }
    if !(0.0 <= low_percentile && low_percentile < high_percentile && high_percentile <= 100.0) {
        return (0.0, 1.0);
    }
    let low = percentile(&finite, low_percentile) * low_margin;
    let high = percentile(&finite, high_percentile) / high_margin;
    expand_degenerate_ylim(low, high)
}

/// Log-axis limits: 5th–95th percentile of finite positive values, then pad
/// 0.4 decades on each side so the bulk sits in the center of the frame.
pub const JOINT_PERCENTILE_LO: f64 = 5.0;
pub const JOINT_PERCENTILE_HI: f64 = 95.0;
pub const JOINT_LOG10_PAD: f64 = 0.4;
pub const JOINT_HIST_BINS: usize = 18;

pub fn log_joint_limits(values: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect();
    if finite.is_empty() {
        return (1.0, 10.0);
    }
    if finite.len() == 1 {
        let center = finite[0];
        return (
            center / 10.0_f64.powf(JOINT_LOG10_PAD),
            center * 10.0_f64.powf(JOINT_LOG10_PAD),
        );
    }
    let low = percentile(&finite, JOINT_PERCENTILE_LO);
    let high = percentile(&finite, JOINT_PERCENTILE_HI);
    if low <= 0.0 || high <= low {
        let log_mean = finite.iter().map(|value| value.ln()).sum::<f64>() / finite.len() as f64;
        let center = log_mean.exp();
        return (
            center / 10.0_f64.powf(JOINT_LOG10_PAD),
            center * 10.0_f64.powf(JOINT_LOG10_PAD),
        );
    }
    (
        10.0_f64.powf(low.log10() - JOINT_LOG10_PAD),
        10.0_f64.powf(high.log10() + JOINT_LOG10_PAD),
    )
}

pub fn expand_degenerate_ylim(low: f64, high: f64) -> (f64, f64) {
    if !low.is_finite() || !high.is_finite() {
        return (0.0, 1.0);
    }
    if low < high {
        return (low, high);
    }
    let pad = if low == 0.0 { 1.0 } else { low.abs() * 0.05 };
    (low - pad, high + pad)
}

pub fn sample_subplot_title(sample: usize, trace_count: usize, mapping: &SampleMapping) -> String {
    let label = sample_label(sample, mapping);
    format!("{label} ({trace_count} traces)")
}

pub fn boxplot_tick_label(sample: usize, count: usize, labels: &BTreeMap<usize, String>) -> String {
    let name = labels
        .get(&sample)
        .cloned()
        .unwrap_or_else(|| format!("sample {sample}"));
    // Single line so vertical tick labels stay readable when rotated.
    format!("{name} (n={count})")
}

pub fn boxplot_x_axis_label() -> &'static str {
    "sample"
}

/// Full finite data range with vertical headroom (for per-sample trace plots
/// and boxplots so whiskers, outliers, and peak traces stay inside the frame).
pub fn full_range_ylim(values: &[f64]) -> (f64, f64) {
    let finite: Vec<f64> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min >= max {
        return expand_degenerate_ylim(min, max);
    }
    let span = max - min;
    let low = if min >= 0.0 && min <= span * 0.05 {
        0.0
    } else {
        min - span * 0.05
    };
    let high = max + span * 0.08;
    expand_degenerate_ylim(low, high)
}

/// Boxplot y-limits covering every group's full finite range (boxes, whiskers,
/// and outliers) with clearance on both top and bottom so outlier markers are
/// never clipped by the axes spines.
pub fn boxplot_ylim(grouped_values: &[Vec<f64>]) -> (f64, f64) {
    let finite: Vec<f64> = grouped_values
        .iter()
        .flatten()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    let min = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min >= max {
        let pad = if min == 0.0 { 1.0 } else { min.abs() * 0.1 };
        let low = if min > 0.0 {
            (min - pad).max(0.0)
        } else {
            min - pad
        };
        return (low, max + pad);
    }
    let span = max - min;
    let low = min - span * 0.05;
    let high = max + span * 0.08;
    (low, high)
}

/// Compact integer tick positions and labels for narrow marginal histograms,
/// capped at `max_ticks` (at least 2) so count labels never collide.
pub fn marginal_count_ticks(peak: f64, max_ticks: usize) -> (f64, Vec<f64>, Vec<String>) {
    let peak_int = if peak.is_finite() && peak > 0.0 {
        peak.ceil() as u64
    } else {
        1
    };
    let max_ticks = max_ticks.max(2);
    let intervals = (max_ticks - 1) as u64;
    let raw_step = peak_int.div_ceil(intervals).max(1);
    let step = nice_integer_step(raw_step);
    let mut ticks_u64 = vec![0_u64];
    let mut current = step;
    while current < peak_int && ticks_u64.len() + 1 < max_ticks {
        ticks_u64.push(current);
        current += step;
    }
    let top = if *ticks_u64.last().unwrap_or(&0) < peak_int {
        let rounded_top = peak_int.div_ceil(step) * step;
        ticks_u64.push(rounded_top);
        rounded_top
    } else {
        *ticks_u64.last().unwrap_or(&peak_int)
    };
    let upper = (top as f64).max(peak * 1.08).max(1.0);
    let positions: Vec<f64> = ticks_u64.iter().map(|&value| value as f64).collect();
    let labels: Vec<String> = ticks_u64.iter().map(u64::to_string).collect();
    (upper, positions, labels)
}

fn nice_integer_step(raw: u64) -> u64 {
    if raw <= 2 {
        return raw.max(1);
    }
    let mut mag = 1_u64;
    while mag * 10 <= raw {
        mag *= 10;
    }
    for mult in [1_u64, 2, 5, 10] {
        let candidate = mult * mag;
        if candidate >= raw {
            return candidate;
        }
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_ylim_uses_p1_p99_with_margins() {
        let values: Vec<f64> = (0..=100).map(|v| v as f64).collect();
        let (low, high) = percentile_ylim(&values);
        assert!((low - 0.1).abs() < 1e-9);
        assert!((high - 110.0).abs() < 1e-9);
    }

    #[test]
    fn log_joint_limits_center_bulk_and_ignore_outliers() {
        let mut values = vec![10.0; 100];
        values.push(1_000_000.0);
        let (low, high) = log_joint_limits(&values);
        assert!(low > 0.0);
        let center = 10.0_f64.powf(0.5 * (low.log10() + high.log10()));
        assert!((center - 10.0).abs() / 10.0 < 0.2);
        assert!(high < 100_000.0);
    }

    #[test]
    fn log_joint_limits_drop_non_positive() {
        let (low, high) = log_joint_limits(&[0.0, -1.0, 10.0]);
        assert!(low > 0.0 && high > low);
        let center = 10.0_f64.powf(0.5 * (low.log10() + high.log10()));
        assert!((center - 10.0).abs() / 10.0 < 0.05);
    }

    #[test]
    fn boxplot_ylim_encompasses_outliers_with_clearance() {
        let groups = vec![vec![0.0, 1.0, 2.0, 3.0, 25.0], vec![1.0, 2.0, 4.0]];
        let (low, high) = boxplot_ylim(&groups);
        assert!(low < 0.0, "zero outliers need clearance below 0, got {low}");
        assert!(high > 25.0, "max outlier must fit inside frame, got {high}");
    }

    #[test]
    fn full_range_ylim_keeps_all_trace_peaks_visible() {
        let mut values = vec![10.0; 200];
        values.push(500.0);
        let (low, high) = full_range_ylim(&values);
        assert!(low <= 10.0);
        assert!(high > 500.0);
    }

    #[test]
    fn marginal_count_ticks_caps_label_count_and_uses_integers() {
        let (upper, pos, labels) = marginal_count_ticks(57.0, 3);
        assert!(upper >= 57.0);
        assert!(pos.len() <= 3 && pos.len() >= 2);
        assert_eq!(labels.first().map(String::as_str), Some("0"));
        assert!(labels.iter().all(|l| l.chars().all(|c| c.is_ascii_digit())));

        let (upper2, pos2, labels2) = marginal_count_ticks(20.0, 2);
        assert!(upper2 >= 20.0);
        assert_eq!(pos2.len(), 2);
        assert_eq!(labels2, vec!["0", "20"]);
    }
}
