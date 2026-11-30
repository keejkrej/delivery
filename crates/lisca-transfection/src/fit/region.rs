use crate::array::{quantile_linear, KineticFitCoeffs};

use super::profile;

const WINDOW: usize = 5;
const PERSISTENCE: usize = 3;
const MIN_FRAMES: usize = 6;

/// Detect on the original (deduplicated) observations, then fit without isolated spikes.
/// Times are already sorted by the CSV task builder.
pub(super) fn fit_trace_points(times: &[f64], values: &[f64]) -> Option<KineticFitCoeffs> {
    if times.len() != values.len() || !times.iter().chain(values).all(|v| v.is_finite()) {
        return None;
    }
    let (times, values) = collapse_duplicates(times, values);
    if times.len() < WINDOW + PERSISTENCE - 1 {
        return None;
    }

    let residuals = interpolation_residuals(&times, &values);
    let residual_median = quantile_linear(&residuals, 0.5);
    let deviations: Vec<_> = residuals
        .iter()
        .map(|r| (r - residual_median).abs())
        .collect();
    let noise = 1.4826 * quantile_linear(&deviations, 0.5);
    let (first, last) = detect_region(&times, &values, noise)?;

    let cutoff = (6.0 * noise).max(f64::EPSILON);
    let (fit_times, fit_values): (Vec<_>, Vec<_>) = (first..=last)
        .filter(|&j| {
            // A region boundary can still be an interior point of the trace.
            j == 0 || j == times.len() - 1 || !isolated_spike(&values, j, residuals[j - 1], cutoff)
        })
        .map(|j| (times[j], values[j]))
        .unzip();
    if fit_times.len() < MIN_FRAMES {
        return None;
    }
    let lower = fit_times[0].max(0.0);
    let upper = times[(first + WINDOW / 2 + 1).min(last)];
    profile::fit_bounded(&fit_times, &fit_values, &fit_times, lower, upper)
}

fn collapse_duplicates(times: &[f64], values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut unique_times = Vec::with_capacity(times.len());
    let mut medians = Vec::with_capacity(values.len());
    let mut start = 0;
    while start < times.len() {
        let time = times[start];
        let end = start + times[start..].partition_point(|&t| t == time);
        unique_times.push(time);
        medians.push(quantile_linear(&values[start..end], 0.5));
        start = end;
    }
    (unique_times, medians)
}

fn interpolation_residuals(times: &[f64], values: &[f64]) -> Vec<f64> {
    times
        .windows(3)
        .zip(values.windows(3))
        .map(|(t, y)| {
            let fraction = (t[1] - t[0]) / (t[2] - t[0]);
            let left = 1.0 - fraction;
            (y[1] - (left * y[0] + fraction * y[2]))
                / (1.0 + left.powi(2) + fraction.powi(2)).sqrt()
        })
        .collect()
}

fn detect_region(times: &[f64], values: &[f64], noise: f64) -> Option<(usize, usize)> {
    let steps: Vec<_> = times.windows(2).map(|t| t[1] - t[0]).collect();
    let threshold = (0.55 * noise / quantile_linear(&steps, 0.5)).max(f64::EPSILON);
    let slopes: Vec<_> = times
        .windows(WINDOW)
        .zip(values.windows(WINDOW))
        .map(|(t, y)| {
            let mut pairs = [0.0; WINDOW * (WINDOW - 1) / 2];
            let mut pair = 0;
            for j in 1..WINDOW {
                for i in 0..j {
                    pairs[pair] = (y[j] - y[i]) / (t[j] - t[i]);
                    pair += 1;
                }
            }
            pairs.sort_unstable_by(f64::total_cmp);
            pairs[pairs.len() / 2 - 1].midpoint(pairs[pairs.len() / 2])
        })
        .collect();

    let first = slopes
        .windows(PERSISTENCE)
        .enumerate()
        .find_map(|(i, run)| {
            if !run.iter().all(|&s| s > threshold) {
                return None;
            }
            // Overlapping windows share outliers; confirm against disjoint groups.
            let before = &values[i..i + WINDOW / 2 + 1];
            let after = &values[i + WINDOW..(i + 2 * WINDOW).min(values.len())];
            (after.len() >= 3
                && quantile_linear(after, 0.5) - quantile_linear(before, 0.5) > 4.0 * noise)
                .then_some(i)
        })?;
    let last = slopes
        .windows(PERSISTENCE)
        .enumerate()
        .skip(first + PERSISTENCE)
        .find(|(_, run)| run.iter().all(|&s| s < -threshold))
        .map_or(times.len() - 1, |(i, _)| i + WINDOW / 2);

    // The detector measures the region from window center to window center.
    // Start the actual fit two frames earlier to include baseline samples.
    Some((first, last))
}

fn isolated_spike(values: &[f64], j: usize, residual: f64, cutoff: f64) -> bool {
    let left = values[j] - values[j - 1];
    let right = values[j] - values[j + 1];
    residual.abs() > cutoff
        && ((left > cutoff && right > cutoff) || (left < -cutoff && right < -cutoff))
}

#[cfg(test)]
mod tests {
    use super::{detect_region, fit_trace_points, isolated_spike};

    #[test]
    fn first_persistent_fall_sets_an_inclusive_end() {
        let times: Vec<_> = (0..19).map(f64::from).collect();
        let values = [
            9., 8., 7., 6., 5., 6., 7., 8., 9., 10., 11., 12., 13., 12., 11., 10., 9., 8., 7.,
        ];
        assert_eq!(detect_region(&times, &values, 0.0), Some((3, 13)));
    }

    #[test]
    fn retains_a_monotonic_jump_even_with_a_large_interpolation_residual() {
        assert!(!isolated_spike(&[0.0, 20.0, 21.0], 1, 9.0, 6.0));
    }

    #[test]
    fn isolated_spikes_do_not_bias_the_fit() {
        let times: Vec<_> = (0..18).map(|i| 10.0 * f64::from(i)).collect();
        let clean: Vec<_> = times
            .iter()
            .map(|&t| 8.0 - 100.0 * (-0.04 * (t - 25.0).max(0.0)).exp_m1())
            .collect();
        for spike in [-500.0, 500.0] {
            let mut values = clean.clone();
            values[9] += spike;
            let fit = fit_trace_points(&times, &values).expect("fit");
            assert!((fit.onset_time - 25.0).abs() < 1e-5, "{fit:?}");
            assert!((fit.baseline_intensity - 8.0).abs() < 1e-5, "{fit:?}");
            assert!((fit.mrna_degradation_rate - 0.04).abs() < 1e-7, "{fit:?}");
        }
    }

    #[test]
    fn spike_at_region_start_is_removed_before_fitting() {
        let times: Vec<_> = (0..20).map(|i| 10.0 * f64::from(i)).collect();
        let mut values: Vec<_> = times
            .iter()
            .map(|&t| 8.0 - 100.0 * (-0.04 * (t - 60.0).max(0.0)).exp_m1())
            .collect();
        // Detection starts at 30 min; the first retained point is at 40 min.
        values[3] -= 500.0;
        let fit = fit_trace_points(&times, &values).expect("fit");
        assert!((fit.onset_time - 60.0).abs() < 1e-5, "{fit:?}");
        assert!((fit.baseline_intensity - 8.0).abs() < 1e-5, "{fit:?}");
    }

    #[test]
    fn onset_stays_within_the_detected_window_when_the_trace_starts_late() {
        let times: Vec<_> = (1..=12).map(|i| 10.0 * f64::from(i)).collect();
        let values: Vec<_> = times.iter().map(|&t| 4.0 - (-0.03 * t).exp()).collect();
        let fit = fit_trace_points(&times, &values).expect("fit");
        assert!((10.0..=40.0).contains(&fit.onset_time), "{fit:?}");
    }

    #[test]
    fn rejects_flat_traces() {
        let times: Vec<_> = (1..=12).map(|i| 10.0 * f64::from(i)).collect();
        assert!(fit_trace_points(&times, &[1.0; 12]).is_none());
    }
}
