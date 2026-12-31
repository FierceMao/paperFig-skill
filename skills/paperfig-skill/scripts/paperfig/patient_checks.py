"""Counts, calibration and evaluation units in medical imaging validation."""

from __future__ import annotations

from math import sqrt

from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .diagnostics import confidence_bins
from .panels import integers, ordered, panels
from .style import Look, cell_text, lighten


def binary_scores(tp: int, fn: int, fp: int, tn: int) -> dict:
    """Use actual classes as rows; do not impute zero for undefined ratios."""
    a, b, c, d = map(int, (tp, fn, fp, tn))
    require(
        (a, b, c, d) == (tp, fn, fp, tn) and min(a, b, c, d) >= 0, "Need four nonnegative integers"
    )
    require(a + b and c + d, "Both true classes must occur")
    denominator = sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return {
        "accuracy": (a + d) / (a + b + c + d),
        "balanced_accuracy": (a / (a + b) + d / (c + d)) / 2,
        "mcc": (a * d - b * c) / denominator if denominator else None,
        "recall": a / (a + b),
        "precision": a / (a + c) if a + c else None,
        "specificity": d / (c + d),
        "prevalence": (a + b) / (a + b + c + d),
        "f1": 2 * a / (2 * a + b + c),
    }


def plot_rare(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Expose a high true-negative count alongside all four confusion cells."""
    d = validate(frame, "tp# fn# fp# tn#")
    require(len(d) == 1, "One threshold and one confusion matrix only")
    names = ["tp", "fn", "fp", "tn"]
    for key in names:
        integers(d[key])
    values = [int(d[k].iloc[0]) for k in names]
    require(max(values) < 1_000_000_000_000, "Use at most twelve digits per cell")
    stats = binary_scores(*values)
    fig, axes = panels(1, 1, (3.54, 3.62), look)
    ax = axes[0]
    ax.set(xlim=(-0.82, 2.15), ylim=(-0.94, 2.69))
    ax.set_axis_off()
    for i, (label, v) in enumerate(zip(names, values)):
        x, y = i % 2, 1 - i // 2
        c = look.color(i)
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=c, edgecolor="white", lw=2))
        color = cell_text(to_rgb(c))
        ax.text(
            x + 0.09, y + 0.84, label.upper(), ha="left", va="center", weight="bold", color=color
        )
        ax.text(
            x + 0.5,
            y + 0.43,
            f"{v:,}",
            ha="center",
            va="center",
            color=color,
            fontsize="small" if v < 1e9 else "x-small",
        )
    ax.add_patch(Rectangle((0, 0), 2, 2, fill=False, ec=look.spec["ink"], lw=0.64))
    for i, name in enumerate(["Positive", "Negative"]):
        ax.text(0.5 + i, 2.13, name, ha="center", va="center", fontsize="small")
        ax.text(-0.07, 1.5 - i, name, ha="right", va="center", fontsize="small")
    ax.text(1, 2.43, "Predicted", ha="center", va="center", weight="bold")
    ax.text(-0.72, 1, "Actual", ha="center", va="center", rotation=90, weight="bold")
    for i, (name, key) in enumerate(
        [("Accuracy", "accuracy"), ("BA", "balanced_accuracy"), ("MCC", "mcc")]
    ):
        value = stats[key]
        ax.text(0.08, -0.18 - 0.285 * i, name, ha="left", va="center")
        ax.text(
            1.93,
            -0.18 - 0.285 * i,
            "NA" if value is None else f"{value:.2f}",
            ha="right",
            va="center",
            weight="bold",
        )
    return (
        fig,
        (
            "行是真值，列是预测。BA 为两类召回率的平均；MCC 分母为零时记为 NA。"
            "正类精度、召回率和基率另存；只有一个阈值时不能还原 PR 曲线。"
        ),
        stats,
    )


def plot_ece(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display observed ECE for three sample sizes without assuming monotonicity."""
    d = validate(frame, "n# id confidence# correct#", "n id")
    integers(d.n, 1)
    require(d.correct.isin([0, 1]).all(), "Correct must be binary")
    sizes = sorted(d.n.unique())
    require(len(sizes) == 3, "Supply three sample sizes")
    stats = {}
    fig, axes = panels(1, 1, (4.36, 3.53), look)
    ax = axes[0]
    ax.set(xlim=(-0.25, 15.6), ylim=(0, 15.75))
    ax.set_axis_off()
    # In the paper one dot stands for 100 observations. Keep dot weights
    # identical across panels even if the user chooses a different grid.
    per_dot = max(1, (int(sizes[-1]) + 99) // 100)
    for j, n in enumerate(sizes):
        g = d[d.n == n]
        require(len(g) == n, "n must equal the number of evaluation records")
        info = confidence_bins(g.confidence.to_numpy(float), g.correct.to_numpy(float), 10)
        stats[str(int(n))] = info
        y = [13.48, 9.46, 3.61][j]
        height = 3.31 if j < 2 else 6.87
        ax.add_patch(
            Rectangle((0, y - height / 2), 10.8, height, fill=False, ec=look.spec["muted"], lw=0.68)
        )
        ax.text(5.4, y + height / 2 - 0.85, f"n = {int(n):,}", ha="center", va="center")
        ndots = (int(n) + per_dot - 1) // per_dot
        rows = (ndots + 19) // 20
        dx = min(1.02, 9.68 / max(1, min(ndots, 20) - 1))
        dy = min(1.0, (height - 1.94) / max(1, rows - 1))
        indices = np.arange(ndots)
        xx = 5.4 + (indices % 20 - (min(ndots, 20) - 1) / 2) * dx
        yy = y - 0.69 + ((rows - 1) / 2 - indices // 20) * dy
        sizes_pt = np.full(ndots, 10.0)
        sizes_pt[-1] *= (n - (ndots - 1) * per_dot) / per_dot
        ax.scatter(xx, yy, s=sizes_pt, c=look.color(0), linewidths=0)
        ax.text(11.28, y, f"ECE = {info['ece']:.3f}", ha="left", va="center", fontsize="small")
    return (
        fig,
        (
            "三个样本量逐一计算预测类别置信度的 ECE。使用 10 个等宽右闭箱，按样本数加权。"
            f"每点代表 {per_dot} 条，余数按面积缩小。单次差异不能证明校准随样本量改善。"
        ),
        {"bins": 10, "per_dot": per_dot, "summaries": stats},
    )


def patient_estimates(frame: pd.DataFrame) -> dict:
    """Contrast image-weighted and subject-weighted means from one common input."""
    d = validate(frame, "patient image count# dice#", "patient image")
    integers(d["count"], 1)
    require((d["count"] <= 999_999_999).all(), "Use at most nine digits per count")
    unit(d.dice)
    aggregated = d.image.eq("aggregate")
    require(
        aggregated.all() or not aggregated.any(),
        "Do not mix subject summaries with individual images",
    )
    require(aggregated.all() or d["count"].eq(1).all(), "One row per image requires count=1")
    names = ordered(d, "patient")
    require(2 <= len(names) <= 8, "Use two to eight subjects per panel")
    points = []
    for name in names:
        block = d[d.patient == name]
        points.append((str(name), int(block["count"].sum()), float(block.dice.mean())))
    values = [row[2] for row in points]
    counts = [row[1] for row in points]
    require(max(counts) <= 999_999_999, "Use at most nine digits per patient")
    return {
        "grouped": bool(aggregated.all()),
        "patients": points,
        "images": sum(counts),
        "image_mean": float(np.average(values, weights=counts)),
        "patient_mean": float(np.mean(values)),
    }


def plot_patients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Aggregate per-image Dice values within subjects before cross-subject averaging."""
    stats = patient_estimates(frame)
    points = stats["patients"]
    count = len(points)
    fig, axes = panels(1, 1, (max(6.4, 1.45 * count + 2.1), 3.27), look)
    ax = axes[0]
    ax.set(xlim=(-0.54, count + 1.14), ylim=(-0.28, 3.73))
    ax.set_axis_off()

    def tag(x: float, y: float, label: str, c: str) -> None:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color=cell_text(to_rgb(c)),
            fontsize="small",
            bbox={"facecolor": c, "edgecolor": "none", "pad": 3.3},
        )

    mid = (count - 1) / 2

    def line(x: list, y: list) -> None:
        ax.plot(x, y, color=look.spec["muted"], lw=0.8, zorder=0)

    line([mid, mid], [3.44, 3.05])
    line([0, count - 1], [3.05] * 2)
    tag(mid, 3.44, "Evaluation set", look.color(0))
    largest = max(p[1] for p in points)
    scale = max(1, (largest + 99) // 100)
    for i, (_, n, dsc) in enumerate(points):
        line([i, i], [3.05, 1.82])
        tag(i, 2.66, f"Patient {i + 1}", look.color(1))
        tag(i, 2.13, f"{n:,} image" + ("s" if n > 1 else ""), look.color(2))
        block = np.arange((n + scale - 1) // scale)
        ax.scatter(
            i + (block % 10 - 4.5) * 0.052,
            1.85 - (block // 10) * 0.096,
            s=6,
            marker="s",
            c=look.color(3),
            linewidths=0,
        )
        ax.text(i, 0.61, f"DSC = {dsc:.3f}", ha="center", va="center", fontsize="small")
        line([i, i], [0.42, 0.26])
    line([0, count - 1], [0.26, 0.26])
    ax.text(
        mid,
        -0.02,
        f"Patient mean = {stats['patient_mean']:.3f}",
        ha="center",
        va="center",
        weight="bold",
    )
    ax.text(
        count + 0.27,
        1.44,
        f"Image mean\n{stats['image_mean']:.3f}",
        ha="center",
        va="center",
        weight="bold",
    )
    return (
        fig,
        (
            f"先算每幅图像的 DSC。左下是病例等权平均，右侧是全部图像等权平均。"
            f"每个小方块最多代表 {scale} 幅图像，精确计数见标签。"
            + (
                "输入为病例均值和图像数，未还原单图分数。"
                if stats["grouped"]
                else "每幅图像只计一次。"
            )
        ),
        stats,
    )


def plot_patient_dots(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use exactly the same pooled observations for both boxplots and all plotted dots."""
    d = validate(frame, "patient image value#", "patient image")
    unit(d.value)
    names = ordered(d, "patient")
    require(2 <= len(names) <= 8, "Expected 2-8 subjects")
    require(not d.image.eq("aggregate").any(), "Raw image scores required")
    fig, axes = panels(2, 2, (3.05, 2.58), look)
    for ax, title in zip(axes, ["Box plot", "Dot and box plot"]):
        ax.boxplot(
            d.value.to_numpy(),
            positions=[0],
            widths=0.88,
            showfliers=False,
            whis=1.5,
            patch_artist=True,
            boxprops=dict(facecolor=lighten(look.spec["ink"], 0.91), edgecolor="#93999E", lw=0.7),
            medianprops=dict(color="#666E73", lw=0.9),
            whiskerprops=dict(color="#949DA4"),
            capprops=dict(color="#949DA4"),
        )
        ax.set(xlim=(-0.49, 0.49), ylim=(-0.02, 1.02), xticks=[], yticks=[0, 0.5, 1])
        ax.set_title(title, fontsize="medium")
    axes[0].set_ylabel("Metric score")
    rng = np.random.default_rng(173)
    counts = []
    for i, name in enumerate(names):
        g = d[d.patient == name].sort_values("image")
        counts.append(len(g))
        axes[1].scatter(
            rng.uniform(-0.2, 0.2, len(g)),
            g.value,
            s=7,
            alpha=0.82,
            zorder=3,
            color=look.color(i),
            marker="os^DvxP+"[i] if look.spec["palette"] == "mono" else "o",
            linewidths=0.55,
            label=f"Patient {i + 1}",
        )
    axes[1].legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        fontsize="small",
        handletextpad=0.3,
        handlelength=1,
    )
    return (
        fig,
        (
            "两图均以全部图像计算四分位数，箱须延伸至 1.5 倍四分位距内的最远观测；"
            "右图包含全部值，横向抖动仅用于辨认重叠。病例内多幅图像不能当成独立病例。"
        ),
        {
            "counts": counts,
            "quartiles": np.quantile(d.value, [0.25, 0.5, 0.75]).tolist(),
            "ids": names,
            "jitter_seed": 173,
        },
    )
