//! Historical two-pass pooled-protein fitter for comparisons with the default fit.

use std::path::{Path, PathBuf};

use ndarray::linspace;

use super::{load_fit_tasks, run_fit_tasks, write_fit_results};
use crate::array::{evaluate_kinetic_candidate, KineticFitCoeffs};

const RATE_COARSE_CANDIDATE_COUNT: usize = 24;
const RATE_REFINE_CANDIDATE_COUNT: usize = 12;
const RATE_REFINE_PASSES: usize = 2;

/// Run the historical fitter with an onset cap in minutes.
///
/// Like the default fitter, this writes (and replaces) the workspace's `fit.csv` tables.
pub fn run_fit(
    workspace: &Path,
    interval: f64,
    max_onset_minutes: f64,
    jobs: usize,
) -> Result<Vec<PathBuf>, String> {
    if interval <= 0.0 {
        return Err(format!("interval must be > 0, got {interval}"));
    }
    if max_onset_minutes < 0.0 {
        return Err(format!(
            "max_onset_minutes must be >= 0, got {max_onset_minutes}"
        ));
    }
    let (csvs, tasks) = load_fit_tasks(workspace)?;
    let first_pass = run_fit_tasks(&tasks, interval, jobs, |times, values| {
        fit_trace_points(times, values, None, max_onset_minutes)
    });
    let results = if let Some(rate) = pooled_protein_degradation_rate(&first_pass) {
        run_fit_tasks(&tasks, interval, jobs, |times, values| {
            fit_trace_points(times, values, Some(rate), max_onset_minutes)
        })
    } else {
        vec![None; tasks.len()]
    };
    write_fit_results(workspace, &csvs, &tasks, results)
}

fn fit_trace_points(
    times: &[f64],
    values: &[f64],
    fixed_protein_degradation_rate: Option<f64>,
    max_onset_minutes: f64,
) -> Option<KineticFitCoeffs> {
    if times.len() < 3 || values.len() < 3 {
        return None;
    }
    if !times.iter().all(|value| value.is_finite()) || !values.iter().all(|value| value.is_finite())
    {
        return None;
    }
    if times
        .windows(2)
        .all(|pair| (pair[0] - pair[1]).abs() <= 1e-12)
    {
        return None;
    }
    let min_value = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (max_value - min_value).abs() <= 1e-12 {
        return None;
    }

    let positive_diffs: Vec<f64> = times
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|value| *value > 0.0)
        .collect();
    if positive_diffs.is_empty() {
        return None;
    }
    let max_time = times
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(positive_diffs.iter().copied().fold(f64::INFINITY, f64::min))
        .max(1.0);
    let min_positive_dt = positive_diffs.iter().copied().fold(f64::INFINITY, f64::min);
    let min_rate = (1e-4 / max_time).max(1e-6);
    let max_rate = (min_rate * 10.0).max(10.0 / min_positive_dt);

    if let Some(fixed) = fixed_protein_degradation_rate {
        return fit_trace_points_with_fixed_protein(
            times,
            values,
            fixed,
            min_rate,
            max_rate,
            max_onset_minutes,
        );
    }

    let mut protein_lower = min_rate.ln();
    let mut protein_upper = max_rate.ln();
    let mut mrna_lower = min_rate.ln();
    let mut mrna_upper = max_rate.ln();
    let mut best_result: Option<KineticFitCoeffs> = None;
    let mut best_sse: Option<f64> = None;

    for candidate_count in std::iter::once(RATE_COARSE_CANDIDATE_COUNT).chain(std::iter::repeat_n(
        RATE_REFINE_CANDIDATE_COUNT,
        RATE_REFINE_PASSES,
    )) {
        let protein_logs = linspace_values(protein_lower, protein_upper, candidate_count);
        let mrna_logs = linspace_values(mrna_lower, mrna_upper, candidate_count);
        let mut stage_best: Option<(f64, KineticFitCoeffs)> = None;
        let mut best_indices: Option<(usize, usize)> = None;

        for (protein_index, protein_log) in protein_logs.iter().enumerate() {
            let protein_degradation_rate = protein_log.exp();
            for (mrna_index, mrna_log) in mrna_logs.iter().enumerate() {
                let mrna_degradation_rate = mrna_log.exp();
                if mrna_degradation_rate <= protein_degradation_rate {
                    continue;
                }
                if let Some((sse, candidate)) = evaluate_kinetic_candidate(
                    times,
                    values,
                    protein_degradation_rate,
                    mrna_degradation_rate,
                    0.0,
                ) {
                    if stage_best
                        .as_ref()
                        .map(|(best, _)| sse < *best)
                        .unwrap_or(true)
                    {
                        stage_best = Some((sse, candidate));
                        best_indices = Some((protein_index, mrna_index));
                    }
                }
            }
        }

        let Some((stage_sse, stage_result)) = stage_best else {
            break;
        };
        if best_sse.map(|best| stage_sse < best).unwrap_or(true) {
            best_sse = Some(stage_sse);
            best_result = Some(stage_result);
        }
        let Some((protein_index, mrna_index)) = best_indices else {
            break;
        };
        if candidate_count <= 1 {
            break;
        }
        // Neighbors of the stage best (matches transfection: [i-1, i+1] clamped).
        protein_lower = protein_logs[protein_index.saturating_sub(1)];
        protein_upper = protein_logs[(protein_index + 1).min(protein_logs.len() - 1)];
        mrna_lower = mrna_logs[mrna_index.saturating_sub(1)];
        mrna_upper = mrna_logs[(mrna_index + 1).min(mrna_logs.len() - 1)];
        if !(protein_upper > protein_lower && mrna_upper > mrna_lower) {
            break;
        }
    }

    best_result
}

fn fit_trace_points_with_fixed_protein(
    times: &[f64],
    values: &[f64],
    fixed_protein_degradation_rate: f64,
    min_rate: f64,
    max_rate: f64,
    max_onset_minutes: f64,
) -> Option<KineticFitCoeffs> {
    if !fixed_protein_degradation_rate.is_finite() || fixed_protein_degradation_rate <= 0.0 {
        return None;
    }
    let mrna_min_rate = (min_rate).max(fixed_protein_degradation_rate * 1.001);
    if mrna_min_rate >= max_rate {
        return None;
    }

    let mut best_result: Option<KineticFitCoeffs> = None;
    let mut best_sse: Option<f64> = None;
    for onset_index in candidate_onset_indices(times, max_onset_minutes) {
        let t_onset = times[onset_index];
        if times.iter().filter(|time| **time >= t_onset).count() < 2 {
            continue;
        }
        let mut mrna_lower = mrna_min_rate.ln();
        let mut mrna_upper = max_rate.ln();
        let mut onset_best: Option<(f64, KineticFitCoeffs)> = None;

        for candidate_count in std::iter::once(RATE_COARSE_CANDIDATE_COUNT).chain(
            std::iter::repeat_n(RATE_REFINE_CANDIDATE_COUNT, RATE_REFINE_PASSES),
        ) {
            let mrna_logs = linspace_values(mrna_lower, mrna_upper, candidate_count);
            let mut stage_best: Option<(f64, KineticFitCoeffs)> = None;
            let mut best_index: Option<usize> = None;
            for (index, mrna_log) in mrna_logs.iter().enumerate() {
                if let Some((sse, candidate)) = evaluate_kinetic_candidate(
                    times,
                    values,
                    fixed_protein_degradation_rate,
                    mrna_log.exp(),
                    t_onset,
                ) {
                    if stage_best
                        .as_ref()
                        .map(|(best, _)| sse < *best)
                        .unwrap_or(true)
                    {
                        stage_best = Some((sse, candidate));
                        best_index = Some(index);
                    }
                }
            }
            let Some((stage_sse, stage_result)) = stage_best else {
                break;
            };
            if onset_best
                .as_ref()
                .map(|(best, _)| stage_sse < *best)
                .unwrap_or(true)
            {
                onset_best = Some((stage_sse, stage_result));
            }
            let Some(best_index) = best_index else {
                break;
            };
            if candidate_count <= 1 {
                break;
            }
            mrna_lower = mrna_logs[best_index.saturating_sub(1)];
            mrna_upper = mrna_logs[(best_index + 1).min(mrna_logs.len() - 1)];
            if mrna_upper <= mrna_lower {
                break;
            }
        }

        let Some((onset_sse, onset_result)) = onset_best else {
            continue;
        };
        if best_sse.map(|best| onset_sse < best).unwrap_or(true) {
            best_sse = Some(onset_sse);
            best_result = Some(onset_result);
        }
    }
    best_result
}

fn candidate_onset_indices(times: &[f64], max_onset_minutes: f64) -> Vec<usize> {
    if max_onset_minutes <= 0.0 {
        return vec![0];
    }
    let last_candidate_index = times.len().saturating_sub(2);
    let matching: Vec<usize> = times
        .iter()
        .enumerate()
        .filter_map(|(index, time)| (*time <= max_onset_minutes).then_some(index))
        .collect();
    if matching.is_empty() {
        return vec![0];
    }
    let end = last_candidate_index.min(*matching.last().unwrap());
    (0..=end).collect()
}

fn linspace_values(start: f64, end: f64, count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![start];
    }
    linspace(start, end, count).collect()
}

fn pooled_protein_degradation_rate(results: &[Option<KineticFitCoeffs>]) -> Option<f64> {
    let mut rates: Vec<_> = results
        .iter()
        .flatten()
        .map(|result| result.protein_degradation_rate)
        .collect();
    if rates.is_empty() {
        return None;
    }
    rates.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    Some(rates[rates.len() / 2])
}
