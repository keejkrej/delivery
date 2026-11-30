# Real transfection trace fixture

`analysis/Pos1/ch1.csv` contains 31 real observations each for five ROIs
from one transfection acquisition. The position directory is relabeled
`Pos1` for the fixture; the original ROI IDs are unchanged.

Source: position 90, signal channel 1, z plane 0 of the transfection TIFF
folder. The source had no trace CSVs. For each original bounding box and
frame, the trace was extracted using the assay's `skipSegment` convention:
sum all ROI pixels and subtract area times the linear 10th-percentile
background. No smoothing or spike removal was applied. The source frame
indices `0, 6, …, 180` and the source assay's 10-minute frame interval and
240-minute onset cap are preserved. The fixture includes no images,
coordinates, or machine-specific paths.

The ROIs were selected to include a clear rise (59), traces that rise and
then turn down (2, 36), a case without a detected region (51), and a
detected rise that starts after the configured cap (64). These are
descriptions for exploration, not hand-labeled onset ground truth.

Run against a temporary copy so test inputs stay unchanged:

```sh
workspace="$(mktemp -d)"
cp -R tests/fixtures/real_transfection/. "$workspace/"
uv run transfection fit "$workspace"
uv run transfection plot-fit "$workspace"
```

For Python/Rust parity, save `analysis/Pos1/fit.csv` from the Python run
before running the Rust `lisca-analyze fit` on the same copy.
The region-based fitter reaches the original onset cap on the three
accepted ROIs. Run `transfection fit "$workspace" --max-onset-minutes 720`
to explore later onsets; do not treat either run as ground truth.
