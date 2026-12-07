# Python / Rust transfection analysis

This repo is the **home of transfection analysis** for LiSCA: the Python
`transfection` package **and** the Rust `lisca-transfection` crate, plus
parity tests that compare them on the same workspace.

Config is **`assay.json`** only (Studio-compatible). Agents or Studio write
it; this package does not generate it. CLI and `assay.json` fields:
**`AGENTS.md`**. On-disk CSV/XLSX columns: **`docs/schema.md`**.

**ROI crop is not here.** Crop is shared across assays and stays in the lisca
monorepo (`lisca-crop`, ND2/CZI readers, bbox → `roi/`). Typical flow:
**Aligner** (bbox) → crop with **pyama-v2** or **`lisca-crop`** → analysis
with **this repo**. This package assumes `roi/` already exists. Python
`transfection` imports **lisca base** (no extras) to read `roi/` paths and
indexes; the Rust crate does not depend on `lisca` (that would cycle). Table
columns for `analysis/` and `results/` stay in **`docs/schema.md`**.

The lisca product monorepo will depend on **this** git URL for both languages
(it must not be the other way around — that would cycle):

```toml
# Cargo (Otsu default; add features = ["onnx"] for pattern U-Net)
lisca-transfection = { git = "https://github.com/keejkrej/lisca-transfection-assay" }
```

```toml
# pyproject / uv
transfection = { git = "https://github.com/keejkrej/lisca-transfection-assay" }
```

Studio wire id: `transfection`.

## Install (Python)

```bash
bash install.sh
# Windows: .\install.ps1
```

Uses a local `.uv` and `uv sync`.

## Run (Python)

```bash
.uv/uv run transfection --help

.uv/uv run transfection segment WORKSPACE
.uv/uv run transfection traces WORKSPACE   # analysis/PosN/chC.csv; samples[] not required
.uv/uv run transfection auc WORKSPACE
.uv/uv run transfection fit WORKSPACE
.uv/uv run transfection plot-traces WORKSPACE   # results/<sample>/; requires samples[]
.uv/uv run transfection plot-auc WORKSPACE
.uv/uv run transfection plot-fit WORKSPACE
.uv/uv run transfection pipeline WORKSPACE
```

Typical flow is **analysis stages then plot stages**. Re-run plot after style changes without re-fitting. If `samples[]` is missing, traces/auc/fit still write `analysis/`; plot/results fail with a clear error.

Fit selects the rise and plateau before any sustained decline, estimates
onset time between frames, and does not estimate protein lifetime.
See [kinetic fitting](docs/fitting.md) for the model assumptions and synthetic benchmark.

### Filter oversized masks

Set `analysis.maxMaskArea` in `assay.json` to a positive number of foreground
pixels, for example `"maxMaskArea": 250.5`. For each ROI, Traces takes the
median mask area across all frames, including empty masks, and omits the
entire ROI when its median exceeds the cutoff. The same mask is measured for
every signal channel. Omit the field to keep every ROI.

`analysis.skipSegment: true` bypasses the cutoff because whole-ROI area
measures the crop size. The saved cutoff takes effect again with segmentation.
After changing the cutoff, rerun Traces, AUC, fit, and plots, or run the
pipeline. Positions with no remaining ROIs produce header-only CSVs. Samples
with no remaining ROIs produce empty workbooks and are omitted from plots.

Samples take a technical ink from the zero-based `assay.json` sample order.
The cycle wraps after eight samples. In order, the inks are `#007C9A`,
`#A86400`, `#BA3F2B`, `#007A64`, `#4056A6`, `#64751D`, `#9B426B`,
and `#4D687C`. Individual traces use 35% opacity. The summary uses a 24%
IQR band in the sample ink, an opaque solid median in a darker shade, and
an opaque dashed mean in the ink two positions ahead in the cycle.


## Run (Rust)

Requires **Rust 1.85+** (crate `rust-version`). Plotting via `mplot` needs
fontconfig/freetype (`libfontconfig1-dev` and `libfreetype6-dev` on Debian).

```bash
cargo run -p lisca-transfection --bin lisca-analyze -- --help
cargo run -p lisca-transfection --release --bin lisca-analyze -- pipeline WORKSPACE
```

The crate’s public API is the same stages, given a workspace path (and
optional `assay.json`): `run_segment`, `run_traces`, `run_auc`,
`run_fit`, `run_pipeline`, and the `run_plot_*` functions.

Otsu is the Python-parity default. Optional **ONNX** fg/bg masks use the
assay-owned [single-cell-pattern-unet](https://huggingface.co/keejkrej/single-cell-pattern-unet)
(`SegmentBackend::Onnx`, Cargo feature `onnx`). lisca / Studio resolve it via
`LISCA_PATTERN_SEG_MODEL` or Hugging Face — cloning lisca is not required.
See **`models/README.md`**.

## Tests / parity

```bash
.uv/uv run pytest
cargo test -p lisca-transfection
# optional ONNX backend (downloads ~7.4 MB weights, gitignored)
bash scripts/fetch-pattern-seg-model.sh
cargo test -p lisca-transfection --features onnx
```

`cargo test` includes a synthetic-workspace comparison of Python vs Rust
`analysis/` CSVs plus `results/<sample>/` XLSX tables and PNG existence
(needs `uv`, from `.uv/uv` after `install.sh` or on `PATH`). GitHub Actions
runs the same commands on PRs and `main`. Details: **`docs/parity.md`**.

Full stage list and `assay.json` fields: `AGENTS.md`. Locked table columns:
`docs/schema.md`.

## Workspace layout

```
analysis/PosN/{chC.csv,auc.csv,fit.csv}     # csv only; chC.csv are the Traces
results/
  auc.png expression_rate.png onset_time.png
  baseline_intensity.png protein_lifetime.png mrna_lifetime.png
  <sample>/
    traces.xlsx auc.xlsx fit.xlsx
    traces.png traces_shared_y.png
    traces_summary.png traces_summary_shared_y.png
    area.png area_shared_y.png
    traces_fit.png traces_fit_shared_y.png
    expression_rate_vs_onset_time.png
    expression_rate_vs_mrna_lifetime.png
```

There is no `traces/` folder, no combined results tables, and no csv under
`results/`. Plot stages never recompute analysis. Shared-y ylim is pooled
across samples. Joint scatters use `onset_time` / `mrna_lifetime` vs
`expression_rate` (log-log). Onset/lifetime PNG axes are hours (stored
columns stay minutes). Table columns: **`docs/schema.md`**.
