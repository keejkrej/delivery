import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from transfection.core.segment import write_mask_tif
from transfection.services import auc, fit, pipeline, plot_auc, plot_traces, traces


def _write_position(workspace: Path, position: int, masks: list[list[int]]) -> None:
    roi_dir = workspace / "roi" / f"Pos{position}"
    mask_dir = workspace / "mask" / f"Pos{position}"
    roi_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    shape = (4, 1, 1, 4, 4)
    rois = []
    for roi, areas in enumerate(masks):
        name = f"Roi{roi}.tif"
        image = np.full(shape, 10, dtype=np.uint16)
        image[..., :2, :2] = 100
        tifffile.imwrite(roi_dir / name, image, photometric="minisblack")
        mask = np.arange(16)[None, :] < np.asarray(areas)[:, None]
        write_mask_tif(mask.astype(np.uint8).reshape(4, 4, 4), mask_dir / name)
        rois.append(
            {
                "roi": roi,
                "fileName": name,
                "shape": shape,
                "bbox": {"roi": roi, "x": 0, "y": 0, "w": 4, "h": 4},
            }
        )
    index = {
        "position": position,
        "axisOrder": "TCZYX",
        "timeCount": 4,
        "channelCount": 1,
        "zCount": 1,
        "rois": rois,
    }
    (roi_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")


def test_mask_cutoff_filters_before_auc_fit_and_plots(tmp_path: Path) -> None:
    _write_position(tmp_path, 1, [[0, 4, 5, 16], [0, 10, 10, 10]])
    _write_position(tmp_path, 2, [[8, 8, 8, 8]])
    config = {
        "type": "transfection",
        "samples": [{"name": "retained", "positions": "1"}, {"name": "large", "positions": "2"}],
        "analysis": {"maxMaskArea": 4.5, "channels": {"segmentation": 0, "signal": [0]}},
    }
    assay_json = tmp_path / "assay.json"
    assay_json.write_text(json.dumps(config), encoding="utf-8")
    kept = tmp_path / "analysis" / "Pos1"
    excluded = tmp_path / "analysis" / "Pos2"
    stale = tmp_path / "results" / "large" / "traces_summary.png"
    stale.parent.mkdir(parents=True)
    stale.touch()

    traces.run_traces(workspace=tmp_path)
    df = pd.read_csv(kept / "ch0.csv")
    assert df["roi"].tolist() == [0] * 4
    assert df["area"].tolist() == [0, 4, 5, 16]
    auc.run_auc(workspace=tmp_path, interval=10)
    fit.run_fit(workspace=tmp_path, interval=10)
    for name in ("ch0.csv", "auc.csv", "fit.csv"):
        assert pd.read_csv(kept / name)["roi"].unique().tolist() == [0]
        assert pd.read_csv(excluded / name).empty
    assert plot_traces.run_plot_traces(metrics_dir=tmp_path, interval=10)
    assert plot_auc.run_plot_auc(auc_csv=tmp_path)
    assert not stale.exists()

    config["analysis"]["maxMaskArea"] = 0.5
    alternate_assay = tmp_path / "strict.json"
    alternate_assay.write_text(json.dumps(config), encoding="utf-8")
    pipeline.run_pipeline(workspace=tmp_path, assay=alternate_assay)
    for name in ("ch0.csv", "auc.csv", "fit.csv"):
        assert pd.read_csv(kept / name).empty
    for name in ("traces.xlsx", "auc.xlsx", "fit.xlsx"):
        assert pd.read_excel(tmp_path / "results" / "retained" / name).empty
    assert list((tmp_path / "results").rglob("*.png")) == []

    config["analysis"]["skipSegment"] = True
    assay_json.write_text(json.dumps(config), encoding="utf-8")
    traces.run_traces(workspace=tmp_path)
    assert pd.read_csv(kept / "ch0.csv")["area"].tolist() == [16] * 8
    assert pd.read_csv(excluded / "ch0.csv")["area"].tolist() == [16] * 4
