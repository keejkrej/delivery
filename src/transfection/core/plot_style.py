"""Technical inks used by the workspace plot services."""

from matplotlib.axes import Axes
from matplotlib.colors import to_hex

# Matches the Rust plot services and mplot's Color::TECHNICAL.
TECHNICAL_INKS = (
    "#007C9A",
    "#A86400",
    "#BA3F2B",
    "#007A64",
    "#4056A6",
    "#64751D",
    "#9B426B",
    "#4D687C",
)
TRACE_ALPHA = 0.35
IQR_ALPHA = 0.24


def sample_color(sample_index: int) -> str:
    return TECHNICAL_INKS[sample_index % len(TECHNICAL_INKS)]


def median_color(ink: str) -> str:
    channels = [int(ink[start : start + 2], 16) for start in (1, 3, 5)]
    return to_hex([(channel * 3 // 4) / 255 for channel in channels])


def style_technical_axes(ax: Axes) -> None:
    ax.set_facecolor("#FBFDFF")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#1B2A41")
    ax.set_axisbelow(True)
    ax.grid(color="#56718D", alpha=0.20, linewidth=0.6)
