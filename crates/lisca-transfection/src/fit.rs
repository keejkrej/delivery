use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::array::{half_life_minutes, KineticFitCoeffs};
use crate::csv_io::write_csv_only;
use crate::frame_time::frame_minutes;

use super::segment::default_jobs;
use super::traces::{build_fit_tasks, FitTraceTask};
use crate::traces::discover_trace_csvs;
use crate::workspace_layout::{analysis_dir, analysis_pos_dir};

#[cfg(feature = "legacy")]
pub mod legacy;
mod profile;
mod region;

/// Fit each trace with onset constrained to its detected rise window.
pub fn run_fit(workspace: &Path, interval: f64, jobs: usize) -> Result<Vec<PathBuf>, String> {
    if !interval.is_finite() || interval <= 0.0 {
        return Err(format!("interval must be > 0, got {interval}"));
    }
    let (csvs, tasks) = load_fit_tasks(workspace)?;
    let results = run_fit_tasks(&tasks, interval, jobs, region::fit_trace_points);
    write_fit_results(workspace, &csvs, &tasks, results)
}

fn load_fit_tasks(workspace: &Path) -> Result<(Vec<PathBuf>, Vec<FitTraceTask>), String> {
    let csvs = discover_trace_csvs(&analysis_dir(workspace))?;
    let tasks = build_fit_tasks(&csvs)?;
    Ok((csvs, tasks))
}

fn run_fit_tasks(
    tasks: &[FitTraceTask],
    interval: f64,
    jobs: usize,
    fit_points: impl Fn(&[f64], &[f64]) -> Option<KineticFitCoeffs> + Sync,
) -> Vec<Option<KineticFitCoeffs>> {
    let fit = |task: &FitTraceTask| {
        let times = frame_minutes(&task.times, interval);
        fit_points(&times, &task.values)
    };
    if jobs <= 1 || tasks.len() <= 1 {
        return tasks.iter().map(fit).collect();
    }
    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.max(1))
        .build()
    {
        Ok(pool) => pool,
        Err(_) => return tasks.iter().map(fit).collect(),
    };
    pool.install(|| tasks.par_iter().map(fit).collect())
}

fn write_fit_results(
    workspace: &Path,
    csvs: &[PathBuf],
    tasks: &[FitTraceTask],
    results: Vec<Option<KineticFitCoeffs>>,
) -> Result<Vec<PathBuf>, String> {
    let rows: Vec<_> = tasks
        .iter()
        .zip(results)
        .map(|(task, result)| match result {
            Some(result) => successful_fit_row(task.pos, task.channel, task.roi, result),
            None => failed_fit_row(task.pos, task.channel, task.roi),
        })
        .collect();
    write_position_fit_tables(workspace, csvs, &rows)
}

#[derive(Debug, Clone)]
struct FitCsvRow {
    pos: i64,
    channel: u32,
    roi: i64,
    baseline_intensity: Option<f64>,
    protein_lifetime: Option<f64>,
    mrna_lifetime: Option<f64>,
    onset_time: Option<f64>,
    expression_rate: Option<f64>,
    success: bool,
}

fn successful_fit_row(pos: i64, channel: u32, roi: i64, result: KineticFitCoeffs) -> FitCsvRow {
    FitCsvRow {
        pos,
        channel,
        roi,
        baseline_intensity: Some(result.baseline_intensity),
        // A fixed β of zero means the protein half-life was not measured.
        protein_lifetime: Some(if result.protein_degradation_rate == 0.0 {
            0.0
        } else {
            half_life_minutes(result.protein_degradation_rate)
        }),
        mrna_lifetime: Some(half_life_minutes(result.mrna_degradation_rate)),
        onset_time: Some(result.onset_time),
        expression_rate: Some(
            result.expression_amplitude
                * (result.mrna_degradation_rate - result.protein_degradation_rate),
        ),
        success: true,
    }
}

fn failed_fit_row(pos: i64, channel: u32, roi: i64) -> FitCsvRow {
    FitCsvRow {
        pos,
        channel,
        roi,
        baseline_intensity: None,
        protein_lifetime: None,
        mrna_lifetime: None,
        onset_time: None,
        expression_rate: None,
        success: false,
    }
}

fn write_position_fit_tables(
    workspace: &Path,
    csvs: &[PathBuf],
    rows: &[FitCsvRow],
) -> Result<Vec<PathBuf>, String> {
    let mut grouped: BTreeMap<i64, Vec<&FitCsvRow>> = BTreeMap::new();
    for path in csvs {
        let (position, _) = crate::traces::parse_trace_path(path)?;
        grouped.entry(i64::from(position)).or_default();
    }
    for row in rows {
        grouped.entry(row.pos).or_default().push(row);
    }
    let mut written = Vec::new();
    for (pos, part) in grouped {
        let multi = {
            let mut channels = part.iter().map(|row| row.channel).collect::<Vec<_>>();
            channels.sort_unstable();
            channels.dedup();
            channels.len() > 1
        };
        let output = analysis_pos_dir(workspace, pos as u32).join("fit.csv");
        let (headers, csv_rows) = fit_csv_records(&part, multi);
        let header_refs: Vec<&str> = headers.iter().map(String::as_str).collect();
        write_csv_only(&output, &header_refs, &csv_rows)?;
        written.push(output);
    }
    if written.is_empty() {
        return Err("No fit rows produced".to_string());
    }
    Ok(written)
}

fn fit_csv_records(rows: &[&FitCsvRow], include_channel: bool) -> (Vec<String>, Vec<Vec<String>>) {
    let mut headers = Vec::new();
    if include_channel {
        headers.push("channel".to_string());
    }
    headers.extend(
        [
            "roi",
            "baseline_intensity",
            "onset_time",
            "expression_rate",
            "mrna_lifetime",
            "protein_lifetime",
            "success",
        ]
        .into_iter()
        .map(str::to_string),
    );
    let csv_rows = rows
        .iter()
        .map(|row| {
            let mut values = Vec::new();
            if include_channel {
                values.push(row.channel.to_string());
            }
            values.extend([
                row.roi.to_string(),
                format_optional(row.baseline_intensity),
                format_optional(row.onset_time),
                format_optional(row.expression_rate),
                format_optional(row.mrna_lifetime),
                format_optional(row.protein_lifetime),
                if row.success { "true" } else { "false" }.to_string(),
            ]);
            values
        })
        .collect::<Vec<_>>();
    (headers, csv_rows)
}

fn format_optional(value: Option<f64>) -> String {
    value
        .filter(|value| value.is_finite())
        .map(|value| value.to_string())
        .unwrap_or_default()
}

pub fn default_fit_jobs() -> usize {
    default_jobs()
}

#[cfg(test)]
mod tests {
    use crate::array::lstsq_affine;

    #[test]
    fn lstsq_recovers_affine_coefficients() {
        let basis = vec![0.0, 1.0, 2.0, 3.0];
        let values = vec![1.0, 3.0, 5.0, 7.0];
        let (offset, amplitude) = lstsq_affine(&basis, &values).unwrap();
        assert!((offset - 1.0).abs() < 1e-9);
        assert!((amplitude - 2.0).abs() < 1e-9);
    }
}
