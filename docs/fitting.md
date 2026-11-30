# Kinetic fitting

The default fit estimates baseline intensity, onset time, expression rate,
and mRNA lifetime independently for each fluorescence trace. It does not
estimate reporter protein lifetime or share a fitted degradation rate across
traces. Protein lifetime requires an independent measurement.

## Select the fit region first

The default fitter looks for the first sustained rise using median pairwise
slopes in five-frame windows on the original acquisition timestamps. Three
consecutive windows must clear a noise-adaptive threshold, and two
non-overlapping groups of frames must show a net rise. It keeps a short
lead-in and any plateau, and ends near the first sustained fall after
the rise. Isolated large up/down reversals inside the region are excluded
from the fit; original traces and trace AUC are unchanged.

The fit is rejected (`success=false` with blank parameters) if no rise is
detected or there aren't enough usable frames. Early PVA photobleaching is not estimated
or subtracted. A rise masked by it can be missed or detected late.

## Model and onset search

The fitted model assumes no protein degradation over the selected interval
($\beta=0$). Written `fit.csv` and `fit.xlsx` tables keep the same columns:
`protein_lifetime = 0` means **not measured**. It does not mean a physical
half-life of zero, which would collapse the model to baseline. Old fit tables
with positive lifetimes still reconstruct with their original rates.
Trace-integrated AUC is unchanged.

At each candidate mRNA degradation rate $\delta$, the fitter solves for the
baseline and positive amplitude by least squares. Between two adjacent
observations, the set of pre-onset points is constant. Regressing the
post-onset points on an exponential basis gives an interior onset candidate
directly. The fitter compares these candidates with the observation timestamps
and the search bounds. It then refines the best region of log $\delta$ with
a bounded golden-section search. It does not round onset to a frame.

Onset is bounded only by the local bracket, from the beginning of the
usable fit region to the frame after the center of the first rising
window (with at least two retained samples at or after onset).
There is no assay-wide onset cap. The old `analysis.maxOnsetMinutes`
field is ignored in saved assays, and `--max-onset-minutes` is no
longer a CLI option. A sub-frame point estimate is not a confidence
interval.

## Synthetic benchmark

Run `uv run python scripts/benchmark_fit_region.py fit-regions.png` to
exercise the production detector and fitter on 480 seeded synthetic traces
and plot the selected regions, excluded spikes, and fitted curves.

| Scenario | Successful fits | Median onset error on successful fits |
| --- | ---: | ---: |
| Rise + late decline | 80/80 | 1.3 min |
| Rise + plateau to end | 80/80 | 2.1 min |
| Missing frames + spikes | 78/80 | 2.9 min |
| Weak rise + heavy spikes | 6/80 | 20.3 min |
| Bleaching only + spikes | 2/80 false calls | — |
| Flat control + spikes | 2/80 false calls | — |

The few accepted weak traces can have badly wrong boundaries. This benchmark
does not validate the thresholds on real assay data.

### Full-trace onset comparison

`uv run python scripts/benchmark_fit.py` compares the **untrimmed** models
and does not run default region selection. The legacy pooled fitter is
available via an explicit `transfection.legacy` import or the non-default
Rust `legacy` Cargo feature (`lisca_transfection::legacy::run_fit`).
Its onset cap is a legacy argument only; neither default CLI nor
pipeline calls the pooled fitter. The seeded benchmark generates
24 traces per scenario with 10-minute nominal acquisition, off-frame onsets,
and varying mRNA lifetimes. The frame-grid control uses the new model and
rate search but allows onset only at observed frames or the search bounds.
This isolates the effect of a continuous onset search from the model change.

Mean absolute onset error in minutes (all methods returned 24 fits per row):

| Scenario | Legacy pooled | Frame grid | Continuous |
| --- | ---: | ---: | ---: |
| No noise | 9.737 | 2.207 | <0.001 |
| 2% noise | 9.321 | 2.665 | 1.546 |
| 5% noise, missing frames | 13.537 | 9.146 | 6.445 |
| 2% noise, real protein decay in the simulation | 4.537 | 8.423 | 8.085 |
| 2% noise, residual PVA photobleaching | 9.968 | 13.661 | 13.804 |

The new model helps when protein degradation is negligible, not when the
trace has substantial decay or a nonconstant background. The PVA case adds
an exponential background from acquisition start, with an illustrative
25-minute half-life and initial intensity equal to 25% of the expression
amplitude. That early drop is separate from reporter protein degradation.
Continuous onset did not recover accuracy under the flat-baseline
assumption. These synthetic parameters are not measurements of real PVA.
