"""Explore fit-window selection on traces with bleaching and random spikes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from transfection.core.fit_region import select_fit_region
from transfection.services.fit import fit_trace

SCENARIOS = (
    ("Rise + late decline", True, True, False, 2.0, 4),
    ("Rise + plateau to end", True, False, False, 2.0, 5),
    ("Missing frames + spikes", True, True, True, 2.5, 4),
    ("Weak rise + heavy spikes", True, True, False, 4.0, 7),
    ("Bleaching only + spikes", False, False, False, 2.0, 5),
    ("Flat control + spikes", False, False, False, 2.0, 5),
)


@dataclass
class Trace:
    t: np.ndarray
    y: np.ndarray
    spike: np.ndarray
    onset: float | None
    decline: float | None


def simulate(scenario: int, seed: int) -> Trace:
    rng = np.random.default_rng(seed)
    _, expresses, declines, missing, noise, spike_count = SCENARIOS[scenario]
    t = np.arange(0.0, 361.0, 8.0)
    if missing:
        keep = rng.random(t.size) > 0.23
        keep[[0, -1]] = True
        t = t[keep]
    onset = float(rng.uniform(55, 105)) if expresses else None
    decline = onset + rng.uniform(125, 170) if declines and onset is not None else None
    baseline = rng.uniform(12, 24)
    y = np.full_like(t, baseline)
    if scenario != 5:
        y += rng.uniform(12, 25) * np.exp(-np.log(2) * t / rng.uniform(16, 30))
    if onset is not None:
        amplitude = rng.uniform(12, 30) if scenario == 3 else rng.uniform(55, 95)
        rise_time = rng.uniform(22, 43)
        rise_at = np.minimum(t, decline) if decline is not None else t
        signal = -amplitude * np.expm1(-np.maximum(rise_at - onset, 0) / rise_time)
        if decline is not None:
            signal *= np.exp(-np.maximum(t - decline, 0) / rng.uniform(75, 140))
        y += signal
    y += rng.normal(0, noise, t.size)
    idx = rng.choice(np.arange(1, t.size - 1), spike_count, replace=False)
    spike = np.zeros(t.size, dtype=bool)
    spike[idx] = True
    y[idx] += rng.uniform(13, 48, spike_count) * rng.choice([-1, 1], spike_count)
    return Trace(t, y, spike, onset, decline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9.2), layout="constrained", sharex=True)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    for scenario, (ax, (title, *_)) in enumerate(zip(axes.flat, SCENARIOS, strict=True)):
        trials = [simulate(scenario, seed + 3100) for seed in range(80)]
        regions = [select_fit_region(tr.t, tr.y) for tr in trials]
        fits = [
            fit_trace(
                pd.DataFrame({"t": tr.t, "corrected": tr.y}),
                interval=1.0,
            )
            for tr in trials
        ]
        print(f"{title}: {sum(f is not None for f in fits)}/{len(trials)} fitted", end="")
        if trials[0].onset is not None:
            errors = [
                abs(f.onset_time - tr.onset)
                for tr, f in zip(trials, fits, strict=True)
                if f is not None and tr.onset is not None
            ]
            if errors:
                print(f", median onset error {np.median(errors):.1f} min", end="")
            end_errors = [
                abs(w.end - tr.decline)
                for tr, w in zip(trials, regions)
                if w is not None and tr.decline is not None
            ]
            if end_errors:
                print(f", median end error {np.median(end_errors):.1f} min", end="")
        print()

        # Fixed example per scenario; ground-truth spike labels are plot-only.
        trace, region, fit = trials[0], regions[0], fits[0]
        if region is not None:
            ax.axvspan(region.start, region.end, color="#00836d", alpha=0.16)
            dropped = (trace.t >= region.start) & (trace.t <= region.end)
            dropped &= ~np.isin(trace.t, region.times)
            ax.scatter(trace.t[dropped], trace.y[dropped], s=100, facecolors="none", edgecolors="#24354b", zorder=5)
            subtitle = f"Selected {region.start:.0f}–{region.end:.0f} min"
            if fit is not None:
                x = np.linspace(region.start, region.end, 300)
                delay = np.maximum(x - fit.onset_time, 0)
                y_fit = fit.baseline_intensity - fit.expression_amplitude * np.expm1(
                    -fit.mrna_degradation_rate * delay
                )
                ax.plot(x, y_fit, color="#00836d", lw=2)
                subtitle += f" · fit onset {fit.onset_time:.1f} min"
            else:
                subtitle += " · rejected fit"
        else:
            subtitle = "No usable region detected"
        for boundary in (trace.onset, trace.decline):
            if boundary is not None:
                ax.axvline(boundary, color="#596579", ls="--", lw=1.2)
        ax.plot(trace.t, trace.y, color="#8794a4", lw=1)
        ax.scatter(trace.t[~trace.spike], trace.y[~trace.spike], s=17, color="#24354b", zorder=3)
        ax.scatter(trace.t[trace.spike], trace.y[trace.spike], s=36, color="#c25925", marker="x", zorder=4)
        ax.set_title(f"{title}\n{subtitle}", loc="left", fontsize=10.5)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Corrected intensity (a.u.)", fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes after acquisition start")
    fig.legend(
        handles=[
            Line2D([], [], color="#24354b", marker="o", ls="", label="Observation"),
            Line2D([], [], color="#c25925", marker="x", ls="", label="Injected spike"),
            Line2D([], [], color="#24354b", marker="o", markerfacecolor="none", ls="", label="Excluded by fitter"),
            Line2D([], [], color="#596579", ls="--", label="Simulated onset / decline"),
            Patch(color="#00836d", alpha=0.16, label="Selected region (green line: fit)"),
        ],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Fit-region detection on synthetic fluorescence traces", weight="bold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
