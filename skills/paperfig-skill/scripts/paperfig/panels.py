"""Shared layout and data checks for figure-specific paper recipes."""

from __future__ import annotations

import math
from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require
from .style import LINES, MARKERS, Look


def ordered(frame: pd.DataFrame, column: str) -> list:
    """Use explicit CSV order for panel and legend order, never rank by outcome."""
    return frame[column].unique().tolist()


def complete(data: pd.DataFrame, keys: str) -> None:
    """Require each cell of a fully crossed design exactly once."""
    columns = keys.split()
    require(not data.duplicated(columns).any(), f"Duplicate cell ({keys})")
    require(
        len(data) == math.prod(data[c].nunique() for c in columns), f"Incomplete design ({keys})"
    )


def constant(data: pd.DataFrame, keys: str, col: str) -> None:
    """Guard class order, algorithm family and other design constants."""
    require(data.groupby(keys.split())[col].nunique().eq(1).all(), f"{col} varies within {keys}")


def integers(values: pd.Series, minimum: int = 0) -> None:
    """Reject fractional sample counts and invalid category indices."""
    require(((values >= minimum) & (values % 1 == 0)).all(), f"Invalid {values.name} count")


def frame_axes(ax: plt.Axes, look: Look, grid: bool = False) -> None:
    """Restore the enclosing frame used in the paper panels."""
    for side in ax.spines.values():
        side.set_visible(True)
    if grid and look.spec["grid"]:
        ax.grid(True, linestyle=":", linewidth=0.52)


def panels(n: int, cols: int, size: tuple[float, float], look: Look, grid: bool = False) -> tuple:
    """Return only populated subplots, preserving reading order."""
    require(1 <= n <= 36, "Use 1–36 panels; split larger collections")
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(size[0] * cols, size[1] * rows), layout="constrained", squeeze=False
    )
    for ax in axes.flat[n:]:
        ax.remove()
    for ax in axes.flat[:n]:
        frame_axes(ax, look, grid)
    return fig, axes.flat[:n]


def stroke(
    look: Look, index: int, label: str, *, marker: str | None = None, line: str = "-"
) -> dict:
    """Respect explicit series overrides before falling back to source order."""
    style = {
        "color": look.color(index),
        "marker": MARKERS[index % len(MARKERS)] if marker is None else marker,
        "linestyle": LINES[index % len(LINES)] if look.spec["palette"] == "mono" else line,
    }
    return {**style, **look.spec["series"].get(label, {})}


def legend(ax: plt.Axes, **options) -> None:
    """Draw a thin, compact printed key inside a panel."""
    params = dict(
        frameon=True,
        fancybox=False,
        framealpha=0.9,
        borderpad=0.24,
        labelspacing=0.19,
        handlelength=1.55,
        handletextpad=0.35,
        fontsize="small",
    )
    handle = ax.legend(**{**params, **options})
    handle.get_frame().set_linewidth(0.48)


def limits(values: Iterable[float]) -> tuple[float, float]:
    """Compute the shared plotting extent with a lower bound on padding."""
    a, b = float(np.min(values)), float(np.max(values))
    pad = max(0.2, (b - a) * 0.08)
    return a - pad, b + pad


def point_blocks(frame: pd.DataFrame) -> list:
    """Check roles separately per method; cleaning may change original counts."""
    require(
        frame.role.isin(["majority", "minority", "synthetic"]).all(),
        "Expected majority, minority and optionally synthetic",
    )
    groups = list(frame.groupby("method", sort=False))
    for label, block in groups:
        require({"majority", "minority"} <= set(block.role), f"Missing original class in {label}")
    return groups
