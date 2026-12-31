"""Panel layout and shared typography, independent of the data model."""

from __future__ import annotations

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

from .data import require
from .style import Look


def panel(ax: plt.Axes, i: int, label: str) -> None:
    """Add a direct panel identifier without a figure title."""
    ax.set_title(f"({chr(97 + i)})  {label}", loc="left", pad=5)


def log_ticks(axis: mpl.axis.Axis, dense: bool = False) -> None:
    """Keep log tick labels numeric when mathematical text is disabled."""
    axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if dense else (1,)))
    axis.set_major_formatter(lambda x, _pos: f"{x:g}")
    axis.set_minor_formatter(NullFormatter())


def panels(n: int, cols: int = 3, h: float = 2.15) -> tuple[plt.Figure, list]:
    """Use shared scale limits in the caller when methods are compared."""
    require(1 <= n <= 12, "Choose 1 to 12 panels per page")
    cols = min(n, cols)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        squeeze=False,
        layout="constrained",
        figsize=(7.15 if cols > 1 else 4.1, h * rows + 0.28),
    )
    for ax in axes.flat[n:]:
        ax.remove()
    return fig, list(axes.flat[:n])


def legend(fig: plt.Figure, look: Look, *args, **kwargs) -> None:
    """Place the legend outside panels so that no observations are hidden."""
    edge = "upper" if look.spec["legend"] == "top" else "lower"
    fig.legend(*args, loc=f"outside {edge} center", **kwargs)
