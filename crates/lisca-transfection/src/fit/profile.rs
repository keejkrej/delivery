use crate::array::{kinetic_basis_value, KineticFitCoeffs};

const RATE_COARSE_CANDIDATE_COUNT: usize = 24;
const RATE_REFINE_ITERATIONS: usize = 32;

type Candidate = (f64, KineticFitCoeffs);

/// Profile over explicit, inclusive onset bounds (a single point fixes onset).
/// `distinct` contains the sorted unique times of the observations.
pub(super) fn fit_bounded(
    times: &[f64],
    values: &[f64],
    distinct: &[f64],
    lower_onset: f64,
    upper_onset: f64,
) -> Option<KineticFitCoeffs> {
    let knots = if lower_onset > upper_onset {
        return None;
    } else if lower_onset == upper_onset {
        vec![lower_onset]
    } else {
        if distinct.len() < 4 {
            return None;
        }
        std::iter::once(lower_onset)
            .chain(
                distinct
                    .iter()
                    .copied()
                    .filter(|&time| lower_onset < time && time < upper_onset),
            )
            .chain(std::iter::once(upper_onset))
            .collect()
    };

    let min_dt = distinct
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(f64::INFINITY, f64::min);
    let max_time = distinct[distinct.len() - 1].max(min_dt).max(1.0);
    let min_rate = (1e-4 / max_time).max(1e-6);
    let max_rate = (min_rate * 10.0).max(10.0 / min_dt);
    if !max_rate.is_finite() {
        return None;
    }
    let log_rates: Vec<_> =
        ndarray::linspace(min_rate.ln(), max_rate.ln(), RATE_COARSE_CANDIDATE_COUNT).collect();

    let mut basis = Vec::with_capacity(times.len());
    let mut best = None;
    let mut best_grid_index = 0;
    for (index, &log_rate) in log_rates.iter().enumerate() {
        let candidate = profile_at_rate(times, values, &knots, log_rate.exp(), &mut basis);
        if keep_better(&mut best, candidate) {
            best_grid_index = index;
        }
    }
    best?;

    let mut left = log_rates[best_grid_index.saturating_sub(1)];
    let mut right = log_rates[(best_grid_index + 1).min(log_rates.len() - 1)];
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut evaluate = |log_rate: f64| {
        let candidate = profile_at_rate(times, values, &knots, log_rate.exp(), &mut basis);
        keep_better(&mut best, candidate);
        candidate.map_or(f64::INFINITY, |(sse, _)| sse)
    };
    let mut c = right - phi * (right - left);
    let mut d = left + phi * (right - left);
    let mut sse_c = evaluate(c);
    let mut sse_d = evaluate(d);
    for _ in 0..RATE_REFINE_ITERATIONS {
        if sse_c <= sse_d {
            right = d;
            (d, sse_d) = (c, sse_c);
            c = right - phi * (right - left);
            sse_c = evaluate(c);
        } else {
            left = c;
            (c, sse_c) = (d, sse_d);
            d = left + phi * (right - left);
            sse_d = evaluate(d);
        }
    }
    best.map(|(_, coeffs)| coeffs)
}

fn keep_better(best: &mut Option<Candidate>, candidate: Option<Candidate>) -> bool {
    if let Some(candidate) = candidate {
        if best.is_none_or(|current| candidate.0 < current.0) {
            *best = Some(candidate);
            return true;
        }
    }
    false
}

fn profile_at_rate(
    times: &[f64],
    values: &[f64],
    knots: &[f64],
    rate: f64,
    basis: &mut Vec<f64>,
) -> Option<Candidate> {
    let mut best = None;
    for &knot in knots {
        keep_better(&mut best, evaluate_onset(times, values, rate, knot, basis));
    }
    for interval in knots.windows(2) {
        let (left, right) = (interval[0], interval[1]);
        let split = times.partition_point(|&time| time <= left);
        let post = &times[split..];
        if split == 0 || post.first() == post.last() {
            continue;
        }
        let baseline = mean(&values[..split]);
        fill_basis(basis, post, rate, left);
        let Some((intercept, slope)) = positive_affine_fit(basis, &values[split..]) else {
            continue;
        };
        // Moving onset inside this interval changes the post-onset intercept and
        // slope, but not the pre/post split. Invert that change to recover onset.
        let ratio = (intercept - baseline) / slope;
        if (-rate * (right - left)).exp_m1() < ratio && ratio < 0.0 {
            let onset = left - ratio.ln_1p() / rate;
            keep_better(&mut best, evaluate_onset(times, values, rate, onset, basis));
        }
    }
    best
}

fn evaluate_onset(
    times: &[f64],
    values: &[f64],
    rate: f64,
    onset: f64,
    basis: &mut Vec<f64>,
) -> Option<Candidate> {
    fill_basis(basis, times, rate, onset);
    // At a bound the sample at onset has zero basis, but it does not fix the
    // baseline. Profile the affine coefficients over all retained samples.
    let (baseline_intensity, expression_amplitude) = positive_affine_fit(basis, values)?;
    let sse: f64 = basis
        .iter()
        .zip(values)
        .map(|(&x, &y)| ((y - baseline_intensity) - expression_amplitude * x).powi(2))
        .sum();
    sse.is_finite().then_some((
        sse,
        KineticFitCoeffs {
            baseline_intensity,
            expression_amplitude,
            protein_degradation_rate: 0.0,
            mrna_degradation_rate: rate,
            onset_time: onset,
        },
    ))
}

fn fill_basis(basis: &mut Vec<f64>, times: &[f64], rate: f64, onset: f64) {
    basis.clear();
    basis.extend(
        times
            .iter()
            .map(|&time| kinetic_basis_value(time, 0.0, rate, onset)),
    );
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn positive_affine_fit(basis: &[f64], values: &[f64]) -> Option<(f64, f64)> {
    let x_mean = mean(basis);
    let y_mean = mean(values);
    let mut variance = 0.0;
    let mut covariance = 0.0;
    for (&x, &y) in basis.iter().zip(values) {
        variance += (x - x_mean).powi(2);
        covariance += (x - x_mean) * (y - y_mean);
    }
    let slope = covariance / variance;
    let intercept = y_mean - slope * x_mean;
    (slope > 0.0 && slope.is_finite() && intercept.is_finite()).then_some((intercept, slope))
}

#[cfg(test)]
mod tests {
    use super::fit_bounded;

    #[test]
    fn equal_bounds_fix_onset_even_if_first_frame_is_later() {
        let times = [10.0, 20.0, 40.0];
        let values = [2.0, 3.0, 4.0];
        for onset in [0.0, 5.0] {
            let result =
                fit_bounded(&times, &values, &times, onset, onset).expect("fixed-onset fit");
            assert_eq!(result.onset_time, onset);
        }
    }

    #[test]
    fn free_onset_requires_four_distinct_times() {
        let times = [0.0, 10.0, 10.0, 20.0];
        let values = [2.0, 3.0, 3.0, 4.0];
        let distinct = [0.0, 10.0, 20.0];
        assert!(fit_bounded(&times, &values, &distinct, 0.0, 0.0).is_some());
        assert!(fit_bounded(&times, &values, &distinct, 0.0, 10.0).is_none());
    }

    #[test]
    fn rejects_nonfinite_flat_and_decreasing_traces() {
        let times = [0.0, 10.0, 20.0, 30.0];
        for values in [
            [2.0, 2.0, 2.0, 2.0],
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, f64::NAN, 4.0],
        ] {
            assert!(
                fit_bounded(&times, &values, &times, 0.0, 20.0).is_none(),
                "{values:?}"
            );
        }
    }
}
