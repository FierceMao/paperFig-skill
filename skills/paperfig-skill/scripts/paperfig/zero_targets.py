"""Bin-wise regression comparisons where some targets have no training support."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from .data import require, validate
from .panels import frame_axes, integers
from .style import Look, lighten

COMPARISONS = {
    "dir_zero_gain": ("Vanilla", "LDS + FDS"),
    "rank_zero_gain": ("LDS + FDS", "RankSim"),
}
REGIONS = ("many", "medium", "few", "zero")


def target_gains(frame: pd.DataFrame) -> dict:
    """Estimate MAE from sums on matched test items, preserving empty test bins."""
    d = validate(frame, "target# train_n# test_n#", "target").sort_values("target")
    integers(d.train_n)
    integers(d.test_n)
    dx = np.diff(d.target)
    require(
        len(dx) >= 2 and np.allclose(dx, dx[0], rtol=1e-8, atol=0),
        "Explicit equal-width bins required",
    )
    require(
        d.train_n.gt(0).any() and d.train_n.eq(0).any(),
        "Include observed and absent training targets",
    )
    require(d.test_n.gt(0).any(), "All test bins are empty")
    has_test = d.test_n > 0
    for field in ("baseline_abs", "proposed_abs"):
        require(field in d, "Need both sums of absolute errors")
        values = pd.to_numeric(d[field].mask(d[field].eq("")), errors="raise").astype(float)
        require(values[~has_test].isna().all(), "Leave error sums blank for missing test bins")
        require(
            np.isfinite(values[has_test]).all() and (values[has_test] >= 0).all(),
            "Supply nonnegative sums of absolute errors for tested bins",
        )
        d[field] = values
    first, last = d.loc[d.train_n > 0, "target"].iloc[[0, -1]]
    d["region"] = np.select(
        [d.train_n > 100, d.train_n >= 20, d.train_n > 0], ["many", "medium", "few"], default="zero"
    )
    d["scope"] = np.where(
        d.train_n > 0,
        "observed",
        np.where(d.target.between(first, last), "interpolation", "extrapolation"),
    )
    d["gain"] = (d.baseline_abs - d.proposed_abs) / d.test_n.where(has_test)
    groups = {}
    for name in ("observed", "interpolation", "extrapolation", "all"):
        sub = d[has_test] if name == "all" else d[has_test & d.scope.eq(name)]
        n = int(sub.test_n.sum())
        groups[name] = {
            "test_n": n,
            "bins": len(sub),
            "baseline_mae": float(sub.baseline_abs.sum() / n) if n else None,
            "proposed_mae": float(sub.proposed_abs.sum() / n) if n else None,
            "gain": (float(sub.baseline_abs.sum()) - float(sub.proposed_abs.sum())) / n
            if n
            else None,
        }
    return {
        "target": d.target.tolist(),
        "train_n": d.train_n.tolist(),
        "test_n": d.test_n.tolist(),
        "region": d.region.tolist(),
        "scope": d.scope.tolist(),
        "gain": [float(x) if np.isfinite(x) else None for x in d.gain],
        "missing_targets": d.loc[~has_test, "target"].tolist(),
        "negative_bins": int((d.gain < 0).sum()),
        "test_n_constant": bool(d.test_n[has_test].nunique() == 1),
        "step": float(dx[0]),
        "by_scope": groups,
    }


def _runs(labels: list[str]) -> list[tuple[int, int]]:
    """Group adjacent bins for display, without merging their observations."""
    breaks = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]] + [len(labels)]
    return list(zip(breaks, breaks[1:]))


def plot_target_gains(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Preserve the two papers' different contrasts, background regions and colors."""
    stats = target_gains(frame)
    baseline, proposed = COMPARISONS[kind]
    stats.update(baseline=baseline, proposed=proposed)
    rank = kind == "rank_zero_gain"
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(6.36, 4.45 if rank else 3.96),
        sharex=True,
        gridspec_kw={"hspace": 0.02},
        layout="constrained",
    )
    top, bottom = axes
    x = np.asarray(stats["target"], float)
    width = stats["step"]
    gains = np.asarray(stats["gain"], float)
    valid = np.isfinite(gains)
    swatches = {
        name: (look.color(i + 2) if look.source_colors(kind) else lighten(look.color(i + 2), 0.76))
        for i, name in enumerate(REGIONS)
    }
    patterns = {"many": "/", "medium": "\\", "few": ".", "zero": ""}
    for ax in axes:
        frame_axes(ax, look)
        ax.set_xlim(x[0] - width * 0.6, x[-1] + width * 0.6)
        ax.tick_params(labelsize=8)
        for a, b in _runs(stats["region"]):
            key = stats["region"][a]
            ax.axvspan(
                x[a] - width / 2,
                x[b - 1] + width / 2,
                facecolor=swatches[key],
                lw=0,
                hatch=patterns[key] if look.spec["palette"] == "mono" else None,
                edgecolor=look.spec["grid_color"],
                zorder=0,
            )
    top.bar(x, stats["train_n"], width=width * 0.82, color=look.color(0), lw=0)
    top.set_ylabel("Number of samples" if rank else "# of samples")
    top.margins(y=0.12)
    bottom.bar(x[valid], gains[valid], width=width * 0.82, color=look.color(1), lw=0)
    bottom.axhline(0, color=look.spec["ink"], lw=0.55)
    if not valid.all():
        bottom.scatter(
            x[~valid],
            np.zeros(np.sum(~valid)),
            color=look.spec["ink"],
            marker="x",
            s=10,
            lw=0.7,
            zorder=4,
        )
    bottom.set(xlabel="Target value", ylabel="MAE difference" if rank else "Absolute MAE gains")
    if not rank:
        for a, b in _runs(stats["scope"]):
            scope = stats["scope"][a]
            if scope == "observed" or (b - a) / len(x) < 0.15:
                continue
            middle = (x[a] + x[b - 1]) / 2
            top.text(
                middle,
                0.87,
                "Interpolate" if scope == "interpolation" else "Extrapolate",
                ha="center",
                va="center",
                fontsize=7.4,
                transform=top.get_xaxis_transform(),
            )
            top.annotate(
                "",
                xy=(x[b - 1] + width * 0.22, 0.73),
                xytext=(x[a] - width * 0.22, 0.73),
                xycoords=top.get_xaxis_transform(),
                arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": look.spec["ink"]},
            )
    keys = list(reversed(REGIONS)) if rank else list(REGIONS)
    handles = [
        Patch(
            facecolor=swatches[k],
            label=k.capitalize() + "-shot",
            hatch=patterns[k] if look.spec["palette"] == "mono" else None,
            edgecolor=look.spec["grid_color"],
        )
        for k in keys
    ]
    if not rank:
        handles = [
            Patch(color=look.color(0), label="Label distribution"),
            Patch(color=look.color(1), label="MAE gains"),
        ] + handles
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=4 if rank else 3,
        frameon=False,
        fontsize=8,
        handlelength=1.55,
        columnspacing=1.35,
    )
    note = "叉号为测试缺测，未填零。" if stats["missing_targets"] else ""
    note += (
        "有观测的目标箱测试数不等，汇总按真实样本数加权。" if not stats["test_n_constant"] else ""
    )
    return (
        fig,
        (
            f"上为训练频数，下为同批测试样本中 {baseline} 的 MAE 减 {proposed} 的 MAE，"
            f"使用目标原单位，正值代表 {proposed} 更好，负值保留。训练数超过 100 为多样本，"
            "20 至 100 为中等，1 至 19 为少样本。训练数为零时，训练支持范围内部为插值，外部为外推。"
            + note
        ),
        stats,
    )
