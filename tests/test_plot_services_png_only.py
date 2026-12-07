"""Plot services write PNG only; XLSX is left to publish_sample_*_xlsx."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from transfection.services.fit import run_fit
from transfection.services.plot_auc import run_plot_auc
from transfection.services.plot_fit import run_plot_fit
from transfection.services import plot_traces
from transfection.services.plot_traces import run_plot_traces


def _write_plot_workspace(tmp_path: Path) -> Path:
    (tmp_path / "assay.json").write_text(
        json.dumps(
            {
                "type": "transfection",
                "name": "fixture",
                "interval": {"value": 10, "unit": "minute"},
                "samples": [
                    {
                        "name": "condA",
                        "positions": "1",
                    }
                ],
                "analysis": {
                    "channels": {"segmentation": 0, "signal": [1]},
                },
            }
        ),
        encoding="utf-8",
    )
    analysis = tmp_path / "analysis" / "Pos1"
    analysis.mkdir(parents=True)
    pd.DataFrame(
        {
            "roi": [1, 1],
            "t": [0, 1],
            "area": [10.0, 10.0],
            "background": [1.0, 1.0],
            "sum": [20.0, 30.0],
            "corrected": [10.0, 20.0],
        }
    ).to_csv(analysis / "ch1.csv", index=False)
    pd.DataFrame({"roi": [1], "auc": [150.0]}).to_csv(analysis / "auc.csv", index=False)
    pd.DataFrame(
        {
            "roi": [1],
            "success": [True],
            "baseline_intensity": [1.0],
            "protein_lifetime": [math.log(2) / 0.01],
            "mrna_lifetime": [math.log(2) / 0.05],
            "onset_time": [10.0],
            "expression_rate": [2.0 * (0.05 - 0.01)],
        }
    ).to_csv(analysis / "fit.csv", index=False)
    return tmp_path


def _assert_no_xlsx(workspace: Path) -> None:
    results = workspace / "results"
    if not results.is_dir():
        return
    xlsx = list(results.rglob("*.xlsx"))
    assert xlsx == [], f"plot service wrote xlsx: {xlsx}"


def test_plot_traces_service_writes_png_not_xlsx(tmp_path: Path) -> None:
    workspace = _write_plot_workspace(tmp_path)
    written = run_plot_traces(metrics_dir=workspace, interval=10.0)
    assert written
    assert all(path.suffix == ".png" for path in written)
    assert (workspace / "results" / "condA" / "traces.png").is_file()
    _assert_no_xlsx(workspace)


def test_plot_auc_service_writes_png_not_xlsx(tmp_path: Path) -> None:
    workspace = _write_plot_workspace(tmp_path)
    written = run_plot_auc(auc_csv=workspace)
    assert written
    assert all(path.suffix == ".png" for path in written)
    assert (workspace / "results" / "auc.png").is_file()
    _assert_no_xlsx(workspace)


def test_plot_fit_service_writes_png_not_xlsx(tmp_path: Path) -> None:
    workspace = _write_plot_workspace(tmp_path)
    written = run_plot_fit(workspace, output=None, interval=10.0, columns=None)
    assert written
    assert all(path.suffix == ".png" for path in written)
    sample = workspace / "results" / "condA"
    assert (sample / "traces_fit.png").is_file()
    assert (sample / "expression_rate_vs_onset_time.png").is_file()
    assert (sample / "expression_rate_vs_mrna_lifetime.png").is_file()
    assert not (sample / "fit.xlsx").exists()
    _assert_no_xlsx(workspace)

def test_plot_fit_service_handles_all_rejected_traces(tmp_path: Path) -> None:
    workspace = _write_plot_workspace(tmp_path)
    [fit_csv] = run_fit(workspace=workspace, interval=10.0)
    assert pd.read_csv(fit_csv)["success"].tolist() == [False]
    written = run_plot_fit(workspace, output=None, interval=10.0, columns=None)
    assert workspace / "results" / "condA" / "traces_fit.png" in written
    assert workspace / "results" / "onset_time.png" in written
    assert all(path.stat().st_size > 0 for path in written)


def test_workspace_traces_use_assay_order_for_every_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _write_plot_workspace(tmp_path)
    assay_path = workspace / "assay.json"
    assay = json.loads(assay_path.read_text(encoding="utf-8"))
    assay["samples"].insert(0, {"name": "no analysis yet", "positions": "2"})
    assay_path.write_text(json.dumps(assay), encoding="utf-8")

    saved = set()
    save = plot_traces.save_sample_figure

    def inspect_figure(fig, path: Path) -> None:
        ax = fig.axes[0]
        if "summary" in path.stem:
            assert {line.get_label(): line.get_color().upper() for line in ax.lines} == {
                "median": "#7E4B00",
                "mean": "#007A64",
            }
            band = ax.collections[0]
            assert band.get_facecolor()[0] == pytest.approx(to_rgba("#A86400", 0.24))
        else:
            assert ax.lines[0].get_color() == "#A86400"
            assert ax.lines[0].get_alpha() == 0.35
        saved.add(path.name)
        save(fig, path)

    monkeypatch.setattr(plot_traces, "save_sample_figure", inspect_figure)
    written = run_plot_traces(metrics_dir=workspace, interval=10.0)
    assert saved == {path.name for path in written}
    assert "traces_summary_shared_y.png" in saved
