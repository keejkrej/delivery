from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from transfection.main import app
from transfection.core.fit_region import select_fit_region
from transfection.core.kinetics import LN2, half_life_minutes
from transfection.services.fit import (
    OUTPUT_COLUMNS,
    FitResult,
    auc_from_fit_half_lives,
    derive_parameters,
    fit_trace,
    run_fit,
)
from transfection.services.plot_fit import fitted_trace_values, load_fit_csv, write_fit_boxplot


def test_output_columns_are_paper_observables() -> None:
    assert OUTPUT_COLUMNS == (
        "roi",
        "baseline_intensity",
        "onset_time",
        "expression_rate",
        "mrna_lifetime",
        "protein_lifetime",
        "success",
    )
    assert "protein_degradation_rate" not in OUTPUT_COLUMNS
    assert "mrna_degradation_rate" not in OUTPUT_COLUMNS
    assert "expression_amplitude" not in OUTPUT_COLUMNS
    assert "protein_decay_rate" not in OUTPUT_COLUMNS
    assert "mrna_decay_rate" not in OUTPUT_COLUMNS
    assert not any("decay_rate" in name for name in OUTPUT_COLUMNS)


def test_half_life_is_ln2_over_rate_not_reciprocal() -> None:
    rate = 0.1
    tau = half_life_minutes(rate)
    assert tau == pytest.approx(LN2 / rate)
    assert tau != pytest.approx(1.0 / rate)


def test_derive_parameters_uses_half_life_lifetimes() -> None:
    result = FitResult(
        baseline_intensity=10.0,
        protein_degradation_rate=0.1,
        mrna_degradation_rate=0.5,
        onset_time=20.0,
        expression_amplitude=100.0,
    )
    derived = derive_parameters(result)
    assert derived["protein_lifetime"] == pytest.approx(LN2 / 0.1)
    assert derived["mrna_lifetime"] == pytest.approx(LN2 / 0.5)
    assert derived["expression_rate"] == pytest.approx(100.0 * (0.5 - 0.1))
    assert derived["baseline_intensity"] == 10.0
    assert derived["onset_time"] == 20.0
    assert "protein_decay_rate" not in derived
    assert "mrna_decay_rate" not in derived


def test_auc_from_fit_half_lives_matches_paper_eq4() -> None:
    expression_rate = 2.0
    mrna_lifetime = 30.0
    protein_lifetime = 120.0
    expected = (math.log(2) ** 2) * expression_rate * mrna_lifetime * protein_lifetime
    assert auc_from_fit_half_lives(
        expression_rate, mrna_lifetime, protein_lifetime
    ) == pytest.approx(expected)


def test_unmeasured_protein_lifetime_does_not_imply_zero_fit_auc() -> None:
    assert math.isnan(auc_from_fit_half_lives(2.0, 30.0, 0.0))


def test_fit_table_columns_exclude_dropped_names() -> None:
    df = pd.DataFrame(columns=OUTPUT_COLUMNS)
    assert list(df.columns) == list(OUTPUT_COLUMNS)
    assert "protein_degradation_rate" not in df.columns
    assert "mrna_degradation_rate" not in df.columns
    assert "expression_amplitude" not in df.columns
    assert "protein_decay_rate" not in df.columns
    assert "mrna_decay_rate" not in df.columns


def synthetic_trace(frames: list[int], onset: float) -> pd.DataFrame:
    delays = np.maximum(10.0 * np.asarray(frames) - onset, 0.0)
    return pd.DataFrame({"t": frames, "corrected": 12 - 90 * np.expm1(-0.025 * delays)})


@pytest.mark.parametrize("onset", [0, 23.75, 24.5])
def test_recovers_continuous_onset_on_sparse_frames(onset: float) -> None:
    trace = synthetic_trace([12, 0, 1, 2, 4, 5, 7, 8, 9, 11, 15, 18], onset)
    fit = fit_trace(trace, interval=10)
    assert fit is not None
    assert fit.onset_time == pytest.approx(onset, abs=1e-4)
    assert fit.mrna_degradation_rate == pytest.approx(0.025, rel=1e-5)
    assert derive_parameters(fit)["protein_lifetime"] == 0


def test_fit_rejects_nonfinite_flat_and_insufficient_distinct_samples() -> None:
    for trace in (
        pd.DataFrame({"t": [0, 1, 2, 3], "corrected": [1, 1, 1, 1]}),
        pd.DataFrame({"t": [0, 1, 2, 3], "corrected": [1, 2, 3, np.nan]}),
        synthetic_trace([0, 1, 2, 2], 3.25),
    ):
        assert fit_trace(trace, interval=10) is None


def test_default_fit_csv_preserves_schema_and_plot_reconstructs_it(tmp_path: Path) -> None:
    trace = synthetic_trace([0, 1, 2, 4, 5, 7, 8, 9, 11, 12, 15, 18], 23.75)
    good = trace.assign(roi=1, area=1, background=0, sum=trace["corrected"])
    flat = good.assign(roi=2, corrected=1)
    path = tmp_path / "analysis" / "Pos1" / "ch0.csv"
    path.parent.mkdir(parents=True)
    pd.concat([good, flat]).to_csv(path, index=False)

    [fit_path] = run_fit(workspace=tmp_path, interval=10)
    saved = pd.read_csv(fit_path)
    assert tuple(saved.columns) == OUTPUT_COLUMNS
    assert saved["success"].tolist() == [True, False]
    assert saved.loc[0, "protein_lifetime"] == 0
    assert pd.isna(saved.loc[1, "protein_lifetime"])
    rows = load_fit_csv(fit_path)
    prediction = fitted_trace_values(trace["t"].to_numpy() * 10.0, rows.iloc[0])
    np.testing.assert_allclose(prediction, trace["corrected"], atol=1e-5)
    plot = tmp_path / "results" / "protein_lifetime.png"
    write_fit_boxplot(
        rows.assign(sample="synthetic"),
        parameter="protein_lifetime",
        ylabel="protein lifetime",
        output_plot=plot,
        log_scale=False,
    )
    assert plot.is_file()


def test_fit_region_excludes_bleaching_tail_and_isolated_spike() -> None:
    times = np.arange(46) * 8.0
    onset, decline = 90.0, 232.0
    expression = -80 * np.expm1(-np.maximum(np.minimum(times, decline) - onset, 0) / 32)
    values = 17 + 20 * np.exp(-times / 20)
    values += expression * np.exp(-np.maximum(times - decline, 0) / 85)
    values[17] += 40

    region = select_fit_region(times, values)
    assert region is not None
    assert 0 < region.start <= onset <= region.onset_upper
    assert abs(region.end - decline) <= 16
    assert times[17] not in region.times
    fit = fit_trace(
        pd.DataFrame({"t": times, "corrected": values}), interval=1
    )
    assert fit is not None
    assert fit.onset_time == pytest.approx(onset, abs=4)


def test_default_fit_rejects_bleaching_without_a_sustained_rise() -> None:
    times = np.arange(46) * 8.0
    values = 17 + 20 * np.exp(-times / 20)
    values[[12, 17, 27]] += [28, -35, 44]
    trace = pd.DataFrame({"t": times, "corrected": values})
    assert fit_trace(trace, interval=1) is None


def test_default_fit_recovers_a_late_rise() -> None:
    trace = synthetic_trace(list(range(100)), 742.5)
    fit = fit_trace(trace, interval=10)
    assert fit is not None
    assert fit.onset_time == pytest.approx(742.5, abs=1e-4)


def test_fit_cli_ignores_legacy_onset_cap(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "real_transfection"
    shutil.copytree(fixture, tmp_path, dirs_exist_ok=True)
    assay = tmp_path / "assay.json"
    config = json.loads(assay.read_text())
    config["analysis"]["maxOnsetMinutes"] = 0
    assay.write_text(json.dumps(config))

    runner = CliRunner()
    result = runner.invoke(app, ["fit", str(tmp_path)])
    assert result.exit_code == 0, result.output
    saved = pd.read_csv(tmp_path / "analysis" / "Pos1" / "fit.csv").set_index("roi")
    assert bool(saved.loc[64, "success"])
    assert saved.loc[64, "onset_time"] > 240
    assert not bool(saved.loc[51, "success"])

    legacy_flag = runner.invoke(app, ["fit", str(tmp_path), "--max-onset-minutes", "0"])
    assert legacy_flag.exit_code == 2
    assert "No such option" in legacy_flag.output
