//! Transfection analysis CLI for parity with the Python `transfection` package.
//!
//! Stage commands mirror `transfection segment|traces|auc|fit|plot-*|pipeline`
//! so the same workspace can be driven from either tool and outputs compared.
//!
//! ```text
//! cargo run -p lisca-transfection --bin lisca-analyze -- --help
//! cargo run -p lisca-transfection --release --bin lisca-analyze -- auc ~/data/TF84
//! cargo run -p lisca-transfection --release --bin lisca-analyze -- pipeline ~/data/TF84
//! ```
//!
//! Config is `assay.json` only.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use lisca_transfection::assay::AssayJsonFile;
use lisca_transfection::sample::{load_mapping_for_workspace, resolve_assay_path};
use lisca_transfection::{
    build_sample_mapping, default_fit_jobs, default_jobs, default_traces_jobs, interval_minutes,
    load_assay_for_workspace, publish_sample_tables_xlsx, publish_sample_traces_xlsx,
    require_samples, run_auc, run_fit, run_plot_auc, run_plot_fit, run_plot_traces, run_segment,
    run_sync_with_mode, run_traces_with_assay, skip_segment, SegmentBackend, SegmentOptions,
    ANALYSIS_DIRNAME,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(());
    }

    let command = args[0].as_str();
    let rest = &args[1..];
    match command {
        "segment" => cmd_segment(rest),
        "traces" => cmd_traces(rest),
        "auc" => cmd_auc(rest),
        "fit" => cmd_fit(rest),
        "plot-traces" => cmd_plot_traces(rest),
        "plot-auc" => cmd_plot_auc(rest),
        "plot-fit" => cmd_plot_fit(rest),
        "pipeline" | "analyze" | "all" => cmd_pipeline(rest),
        other => Err(format!(
            "unknown command {other:?}\n\nRun `lisca-analyze --help` for usage."
        )),
    }
}

fn print_help() {
    eprintln!(
        "\
lisca-analyze — transfection stages (Rust, from lisca-transfection)

Usage:
  lisca-analyze <command> [options] <workspace>

Commands (same stage names as `transfection`):
  segment           Masks → mask/PosN/ (Otsu default; --backend onnx with --features onnx)
  traces            Intensity traces → analysis/Pos{{n}}/ch{{n}}.csv (CSV only; samples not required)
  auc               Trapezoidal AUC → analysis/PosN/auc.csv (CSV only; samples not required)
  fit               Kinetic fit within the detected rise window → analysis/PosN/fit.csv (CSV only; samples not required)
  plot-traces       Read analysis/ traces; write results/<sample>/traces.xlsx + traces.png /
                    traces_shared_y.png / traces_summary.png / traces_summary_shared_y.png /
                    area.png / area_shared_y.png
  plot-auc          Read analysis/ auc.csv; write results/<sample>/auc.xlsx + results/auc.png
  plot-fit          Read analysis/ fit.csv; write results/<sample>/fit.xlsx, traces_fit.png,
                    traces_fit_shared_y.png, expression_rate_vs_onset_time.png,
                    expression_rate_vs_mrna_lifetime.png, and
                    cross-sample boxplots at results/
  pipeline          Analysis stages then plot stages (plot requires samples[])
                    (aliases: analyze, all)

Common options:
  --assay PATH            assay.json (default: <workspace>/assay.json)
  --interval MINUTES      frame interval (default: assay.json interval.value/unit)
  (traces/pipeline whole-ROI mode is controlled by assay.json
   analysis.skipSegment, not a CLI flag)
  --variation-radius N    segment local-variation radius (default: 2)
  --gaussian-sigma F      segment Gaussian sigma (default: 1.0)
  --backend otsu|onnx     segment backend (default: otsu; onnx needs --features onnx +
                          LISCA_PATTERN_SEG_MODEL / --model-dir)
  --model-dir PATH        ONNX model dir (or LISCA_PATTERN_SEG_MODEL)
  --image-size N          ONNX input size (default: 128)
  --threshold F           ONNX sigmoid threshold (default: 0.5)
  --batch-size N          ONNX frame batch size (default: 32)
  --force, -f             segment: overwrite existing masks
  --columns N             unused (per-sample plots are one axes; kept for CLI compatibility)

Parallel stages always use available CPU cores (no --jobs).

Examples:
  transfection auc ~/data/TF84
  lisca-analyze auc ~/data/TF84

  lisca-analyze pipeline ~/data/TF84
"
    );
}

fn cmd_segment(args: &[String]) -> Result<(), String> {
    reject_removed_jobs_flag(args)?;
    let workspace = require_workspace(args)?;
    let assay = flag_path(args, "--assay");
    let mapping = load_mapping_for_workspace(&workspace, assay.as_deref())?;
    let backend = match flag_value(args, "--backend") {
        Some(value) => SegmentBackend::parse(value)?,
        None => SegmentBackend::Otsu,
    };
    let options = SegmentOptions {
        variation_radius: flag_u32(args, "--variation-radius")?.unwrap_or(2),
        gaussian_sigma: flag_f64(args, "--gaussian-sigma")?.unwrap_or(1.0),
        force: has_flag(args, "--force") || has_flag(args, "-f"),
        jobs: default_jobs(),
        backend,
        model_dir: flag_path(args, "--model-dir"),
        image_size: flag_u32(args, "--image-size")?.unwrap_or(128),
        threshold: flag_f64(args, "--threshold")?.unwrap_or(0.5) as f32,
        batch_size: flag_usize(args, "--batch-size")?.unwrap_or(32),
    };
    if options.gaussian_sigma < 0.0 {
        return Err("--gaussian-sigma must be >= 0".to_string());
    }
    if options.image_size == 0 {
        return Err("--image-size must be > 0".to_string());
    }
    eprintln!(
        "segment workspace={} assay={} backend={:?} jobs={} force={}",
        workspace.display(),
        resolve_assay_path(&workspace, assay.as_deref()).display(),
        options.backend,
        options.jobs,
        options.force
    );
    timed("segment", || run_segment(&workspace, &mapping, &options))
}

fn cmd_traces(args: &[String]) -> Result<(), String> {
    reject_removed_jobs_flag(args)?;
    let workspace = require_workspace(args)?;
    let assay = flag_path(args, "--assay");
    let config = load_assay_for_workspace(&workspace, assay.as_deref())?;
    let mapping = build_sample_mapping(&config)?;
    let jobs = default_traces_jobs();
    let full_frame = skip_segment(&config);
    eprintln!(
        "traces workspace={} assay={} jobs={} full_frame={full_frame}",
        workspace.display(),
        resolve_assay_path(&workspace, assay.as_deref()).display(),
        jobs
    );
    timed("traces", || {
        run_traces_with_assay(&workspace, &mapping, jobs, full_frame, Some(&config))
    })
}

fn cmd_auc(args: &[String]) -> Result<(), String> {
    let workspace = require_workspace(args)?;
    let interval = resolve_interval(&workspace, args)?;
    eprintln!("auc workspace={} interval={interval}", workspace.display());
    timed("auc", || {
        run_auc(&workspace, interval)?;
        Ok(())
    })
}

fn cmd_fit(args: &[String]) -> Result<(), String> {
    reject_removed_jobs_flag(args)?;
    reject_removed_onset_flag(args)?;
    let workspace = require_workspace(args)?;
    let interval = resolve_interval(&workspace, args)?;
    let jobs = default_fit_jobs();
    eprintln!(
        "fit workspace={} interval={interval} jobs={jobs}",
        workspace.display()
    );
    timed("fit", || {
        run_fit(&workspace, interval, jobs)?;
        Ok(())
    })
}

fn cmd_plot_traces(args: &[String]) -> Result<(), String> {
    let workspace = require_workspace_or_analysis_dir(args)?;
    let assay = flag_path(args, "--assay");
    let mapping = load_mapping_for_workspace(&workspace, assay.as_deref())?;
    let interval = resolve_interval(&workspace, args)?;
    let columns = flag_usize(args, "--columns")?;
    if columns == Some(0) {
        return Err("--columns must be >= 1".to_string());
    }
    eprintln!(
        "plot-traces workspace={} interval={interval} columns={}",
        workspace.display(),
        columns
            .map(|value| value.to_string())
            .unwrap_or_else(|| "auto".to_string())
    );
    timed("plot-traces", || {
        let samples = require_samples(&mapping)?;
        publish_sample_traces_xlsx(&workspace, samples)?;
        run_plot_traces(&workspace, &mapping, interval, columns)
    })
}

fn cmd_plot_auc(args: &[String]) -> Result<(), String> {
    let workspace = require_workspace_or_results_parent(args, "auc.csv")?;
    let assay = flag_path(args, "--assay");
    let mapping = load_mapping_for_workspace(&workspace, assay.as_deref())?;
    eprintln!("plot-auc workspace={}", workspace.display());
    timed("plot-auc", || {
        let samples = require_samples(&mapping)?;
        publish_sample_tables_xlsx(&workspace, samples, "auc")?;
        run_plot_auc(&workspace, &mapping)
    })
}

fn cmd_plot_fit(args: &[String]) -> Result<(), String> {
    let workspace = require_workspace_or_results_parent(args, "fit.csv")?;
    let assay = flag_path(args, "--assay");
    let mapping = load_mapping_for_workspace(&workspace, assay.as_deref())?;
    let interval = resolve_interval(&workspace, args)?;
    let columns = flag_usize(args, "--columns")?;
    if columns == Some(0) {
        return Err("--columns must be >= 1".to_string());
    }
    eprintln!(
        "plot-fit workspace={} interval={interval} columns={}",
        workspace.display(),
        columns
            .map(|value| value.to_string())
            .unwrap_or_else(|| "auto".to_string())
    );
    timed("plot-fit", || {
        let samples = require_samples(&mapping)?;
        publish_sample_tables_xlsx(&workspace, samples, "fit")?;
        run_plot_fit(&workspace, &mapping, interval, columns)
    })
}

fn cmd_pipeline(args: &[String]) -> Result<(), String> {
    reject_removed_jobs_flag(args)?;
    reject_removed_onset_flag(args)?;
    let workspace = require_workspace(args)?;
    let assay = load_assay_for_workspace(&workspace, flag_path(args, "--assay").as_deref())?;
    let interval = interval_minutes(&assay)?;
    let full_frame = skip_segment(&assay);
    eprintln!(
        "pipeline workspace={} assayType={:?} interval={interval} full_frame={full_frame}",
        workspace.display(),
        assay.type_
    );
    timed("pipeline", || {
        run_sync_with_mode(&workspace, &assay, full_frame)
    })
}

fn timed(label: &str, work: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    let started = Instant::now();
    work()?;
    eprintln!("{label} done in {:.2}s", started.elapsed().as_secs_f64());
    Ok(())
}

fn reject_removed_jobs_flag(args: &[String]) -> Result<(), String> {
    if has_flag(args, "--jobs") || args.iter().any(|arg| arg.starts_with("--jobs=")) {
        return Err(
            "--jobs was removed; parallel stages always use available CPU cores".to_string(),
        );
    }
    Ok(())
}

fn reject_removed_onset_flag(args: &[String]) -> Result<(), String> {
    if args
        .iter()
        .take_while(|arg| *arg != "--")
        .any(|arg| arg == "--max-onset-minutes" || arg.starts_with("--max-onset-minutes="))
    {
        return Err(
            "--max-onset-minutes was removed; onset is constrained to the detected rise window"
                .to_string(),
        );
    }
    Ok(())
}

fn require_workspace(args: &[String]) -> Result<PathBuf, String> {
    let path = first_positional(args).ok_or_else(|| {
        "missing WORKSPACE path (directory with assay.json / roi/ / analysis/)".to_string()
    })?;
    let path = PathBuf::from(path);
    if !path.is_dir() {
        return Err(format!("workspace is not a directory: {}", path.display()));
    }
    Ok(path)
}

/// Accept either `<workspace>` or `<workspace>/analysis` (transfection plot-traces shape).
fn require_workspace_or_analysis_dir(args: &[String]) -> Result<PathBuf, String> {
    let path = require_workspace(args)?;
    if matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some(name) if name == ANALYSIS_DIRNAME
    ) {
        return path
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| "analysis path has no parent workspace".to_string());
    }
    if path.join(ANALYSIS_DIRNAME).is_dir() || path.join("assay.json").is_file() {
        return Ok(path);
    }
    Ok(path)
}

/// Accept either `<workspace>` or `<workspace>/results/auc.csv` / `fit.csv`.
fn require_workspace_or_results_parent(
    args: &[String],
    file_name: &str,
) -> Result<PathBuf, String> {
    let raw = first_positional(args)
        .ok_or_else(|| format!("missing WORKSPACE or results/{file_name} path"))?;
    let path = PathBuf::from(raw);
    if path.is_file() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name != file_name {
            return Err(format!("expected {file_name}, got {}", path.display()));
        }
        let results = path
            .parent()
            .ok_or_else(|| format!("{} has no parent", path.display()))?;
        let workspace = results
            .parent()
            .ok_or_else(|| format!("{} has no workspace parent", path.display()))?;
        return Ok(workspace.to_path_buf());
    }
    if !path.is_dir() {
        return Err(format!(
            "path is not a directory or file: {}",
            path.display()
        ));
    }
    Ok(path)
}

fn resolve_interval(workspace: &Path, args: &[String]) -> Result<f64, String> {
    if let Some(value) = flag_f64(args, "--interval")? {
        if value <= 0.0 {
            return Err("--interval must be > 0".to_string());
        }
        return Ok(value);
    }
    let assay = load_assay_json(workspace)?;
    // Transfection assay defaults to 10 min when interval.value is missing.
    interval_minutes(&assay)
}

fn load_assay_json(workspace: &Path) -> Result<AssayJsonFile, String> {
    let path = workspace.join("assay.json");
    let contents = fs::read_to_string(&path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    serde_json::from_str(&contents)
        .map_err(|error| format!("invalid assay.json {}: {error}", path.display()))
}

fn first_positional(args: &[String]) -> Option<&str> {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            return args.get(i + 1).map(String::as_str);
        }
        if arg.starts_with('-') {
            if arg.contains('=') {
                i += 1;
                continue;
            }
            // boolean flags without values
            if matches!(arg, "-f" | "--force" | "-h" | "--help") {
                i += 1;
                continue;
            }
            i += 2;
            continue;
        }
        return Some(arg);
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn flag_path(args: &[String], name: &str) -> Option<PathBuf> {
    flag_value(args, name).map(PathBuf::from)
}

fn flag_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(rest) = arg.strip_prefix(&format!("{name}=")) {
            return Some(rest);
        }
        if arg == name {
            return args.get(i + 1).map(String::as_str);
        }
        i += 1;
    }
    None
}

fn flag_f64(args: &[String], name: &str) -> Result<Option<f64>, String> {
    match flag_value(args, name) {
        None => Ok(None),
        Some(raw) => raw
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("invalid {name} value: {raw}")),
    }
}

fn flag_u32(args: &[String], name: &str) -> Result<Option<u32>, String> {
    match flag_value(args, name) {
        None => Ok(None),
        Some(raw) => raw
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("invalid {name} value: {raw}")),
    }
}

fn flag_usize(args: &[String], name: &str) -> Result<Option<usize>, String> {
    match flag_value(args, name) {
        None => Ok(None),
        Some(raw) => raw
            .parse::<usize>()
            .map(Some)
            .map_err(|_| format!("invalid {name} value: {raw}")),
    }
}
