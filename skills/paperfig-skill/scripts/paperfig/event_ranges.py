"""Point and range-based scoring on a single, uninterrupted sequence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, validate
from .panels import integers, panels
from .style import Look

BIASES = ("Flat", "Front", "Back", "Middle")


def intervals(mask: np.ndarray) -> np.ndarray:
    """Find maximal positive runs as [start, stop), including both series boundaries."""
    values = np.asarray(mask)
    require(values.ndim == 1 and np.isin(values, [0, 1]).all(), "Expected one binary track")
    return np.flatnonzero(np.diff(np.r_[0, values.astype(int), 0])).reshape(-1, 2)


def continuous(block: pd.DataFrame, *flags: str) -> pd.DataFrame:
    """Validate integer sample positions; never silently bridge missing intervals."""
    if "series" in block:
        require(block.series.nunique(dropna=False) == 1, "Do not concatenate separate series")
    integers(block.step)
    d = block.sort_values("step")
    require(
        len(d) >= 2 and np.all(np.diff(d.step.to_numpy()) == 1),
        "Use consecutive time steps from a single series, without gaps or duplicates",
    )
    for name in flags:
        require(d[name].isin([0, 1]).all(), f"Use binary values for {name}")
    require(d.truth.nunique() == 2, "Need normal and anomalous time steps")
    return d


def _weighted_hits(start: int, stop: int, other: np.ndarray, run_start: np.ndarray) -> tuple:
    """Score one event under four positional preferences, with inverse fragmentation."""
    mask = other[start:stop]
    length = stop - start
    # A run already active when this event begins must count as an overlap too.
    overlaps = int(mask[0]) + int(np.count_nonzero(run_start[start + 1 : stop]))
    if not overlaps:
        return 0, np.zeros(4)
    position = np.arange(1, length + 1, dtype=float)
    weights = np.stack(
        (np.ones(length), position[::-1], position, np.minimum(position, position[::-1]))
    )
    rewards = (weights * mask).sum(axis=1) / weights.sum(axis=1)
    return overlaps, rewards / overlaps


def range_rewards(reference: np.ndarray, other: np.ndarray) -> dict:
    """Average equally over reference ranges, not over their lengths."""
    runs = intervals(reference)
    intervals(other)
    require(
        len(reference) == len(other) and len(runs) > 0, "No reference events or unaligned tracks"
    )
    other = np.asarray(other, dtype=bool)
    starts = other & ~np.r_[False, other[:-1]]
    result = [_weighted_hits(int(a), int(b), other, starts) for a, b in runs]
    rewards = np.array([row[1] for row in result])
    return {
        "events": len(runs),
        "overlap_counts": [row[0] for row in result],
        "mean": dict(zip(BIASES, rewards.mean(axis=0).tolist())),
    }


def f_one(precision: float, recall: float) -> float:
    """Evaluate an F1 with positive denominators but potentially zero hits."""
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def range_scores(frame: pd.DataFrame) -> dict:
    """Recalculate the three panels of Tatbul et al. Figure 3."""
    d = validate(frame, "dataset method step# truth# prediction#", "dataset step")
    require(
        d.method.nunique() == 1 and 1 <= d.dataset.nunique() <= 9,
        "Use one detector and one series per dataset, up to nine datasets",
    )
    result = {}
    for name, block in d.groupby("dataset", sort=False):
        sample = continuous(block, "truth", "prediction")
        actual = sample.truth.to_numpy(bool)
        predicted = sample.prediction.to_numpy(bool)
        require(predicted.any(), "Precision is undefined: the detector made no predictions")
        hit_count = int(np.count_nonzero(actual & predicted))
        point_r, point_p = hit_count / int(actual.sum()), hit_count / int(predicted.sum())
        # With singleton ranges, alpha=0 and unit cardinality, both are hit fractions.
        unit_r = float(predicted[actual].mean())
        unit_p = float(actual[predicted].mean())
        recall = range_rewards(actual, predicted)
        precision = range_rewards(predicted, actual)
        p = precision["mean"]["Flat"]
        result[name] = {
            "n": len(sample),
            "positives": int(actual.sum()),
            "predicted": int(predicted.sum()),
            "tp": hit_count,
            "true_ranges": recall["events"],
            "predicted_ranges": precision["events"],
            "true_overlap_counts": recall["overlap_counts"],
            "predicted_overlap_counts": precision["overlap_counts"],
            "Recall": {"Point": point_r, "Singleton": unit_r, **recall["mean"]},
            "Precision": {"Point": point_p, "Singleton": unit_p, "Flat": p},
            "F1": {
                "Point": f_one(point_p, point_r),
                "Singleton": f_one(unit_p, unit_r),
                **{k: f_one(p, r) for k, r in recall["mean"].items()},
            },
        }
    return {
        "method": d.method.iloc[0],
        "existence_weight": 0,
        "cardinality": "reciprocal",
        "datasets": result,
    }


def plot_range_scores(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use the source's patterned comparison of three non-interchangeable metrics."""
    stats = range_scores(frame)
    result = stats["datasets"]
    names = list(result)
    width = max(3.1, 0.59 * len(names))
    fig, axes = panels(3, 3, (width, 3.0), look)
    for ax, key in zip(axes, ("Recall", "Precision", "F1")):
        labels = list(result[names[0]][key])
        step = 0.88 / len(labels)
        x = np.arange(len(names))
        for i, label in enumerate(labels):
            ax.bar(
                x + (i - 0.5 * (len(labels) - 1)) * step,
                [row[key][label] for row in result.values()],
                width=step * 0.96,
                facecolor=look.color(i),
                edgecolor=look.spec["ink"],
                lw=0.45,
                hatch=("", "", "", "///", "\\\\", "xx")[i],
                label=label,
            )
        ax.set(ylim=(0, 1.04), ylabel=key, yticks=np.linspace(0, 1, 6))
        rotate = len(names) > 4 or max(map(len, names)) > 8
        ax.set_xticks(x, names, rotation=40 if rotate else 0, ha="right" if rotate else "center")
        ax.grid(look.spec["grid"], axis="y")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncols=3,
            fontsize="x-small",
            handlelength=1.1,
            handletextpad=0.32,
            columnspacing=0.8,
        )
    note = (
        f"{stats['method']} 在 {len(names)} 条独立序列上的召回率、精确率及 F1。"
        "逐点评价与单点事件的退化形式等价。连续正例合并为事件；存在性权重为零，"
        "重叠奖励除以相交事件数。召回依次采用均匀、前置、后置及居中权重，精确率统一为均匀权重。"
        "F1 由各自的召回率与精确率计算，非逐事件 F1 的均值。"
    )
    return fig, note, stats
