"""Training and held-out logit clouds with explicitly defined mean shifts."""

from __future__ import annotations

from itertools import combinations
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import legend as figure_legend
from .panels import complete, constant, ordered, stroke
from .style import Look
from .voxel_metrics import subsample_axis

DRAW_LIMIT = 2500


def logit_blocks(frame: pd.DataFrame, classes: int, method: bool) -> tuple:
    """Check paired test support, phase isolation and fixed three- or two-logit inputs."""
    logits = [f"z{i}" for i in range(classes)]
    group = "method" if method else "fraction"
    fields = "subject voxel phase fraction# label# class_name " + " ".join(s + "#" for s in logits)
    d = validate(frame, fields + (" method" if method else ""), group + " subject voxel")
    require(
        not any(
            str(c).startswith("z") and str(c)[1:].isdigit() and c not in logits for c in d.columns
        ),
        "Do not discard other classes' logits",
    )
    require(
        set(d.label) == set(range(classes)),
        "Use class 0 for background and consecutive foreground IDs",
    )
    constant(d, "label", "class_name")
    require(
        d.class_name.nunique() == classes and d.class_name.str.len().le(18).all(),
        "Supply a unique short name per class",
    )
    require(set(d.phase) == {"train", "test"}, "Expected separate train and test phases")
    unit(d.fraction)
    require((d.fraction > 0).all(), "Nonpositive training fraction")
    require(d.groupby("subject").phase.nunique().eq(1).all(), "Subject crosses train/test boundary")
    require(
        d.groupby(["subject", "voxel"]).label.nunique().eq(1).all(), "Inconsistent reference label"
    )
    require((np.abs(d[logits]) < 1e8).all().all(), "Check logit units")
    groups = ordered(d, group) if method else sorted(d.fraction.unique(), reverse=True)
    if method:
        require(
            d.fraction.nunique() == 1 and 2 <= len(groups) <= 13,
            "Use 2-13 methods and one fixed training fraction",
        )
    else:
        require(2 <= len(groups) <= 5, "Use two to five training fractions")
    check = d if method else d[d.phase == "test"]
    require(
        check.groupby(["subject", "voxel"])[group].nunique().eq(len(groups)).all(),
        "Every test voxel must be shared; method comparisons must share training voxels too",
    )
    complete(d[[group, "phase", "label"]].drop_duplicates(), group + " phase label")
    return d, logits, group, groups


def cloud_stats(data: pd.DataFrame, columns: list, label: int) -> tuple:
    """Compute full-source means and compare signed versus absolute shifts."""
    result = {}
    shown = {}
    candidates = [j for j in range(len(columns)) if j != label]
    for phase in ("train", "test"):
        block = data[data.phase == phase].sort_values(["subject", "voxel"])
        values = block[columns].to_numpy(float)
        margin = values[:, label] - np.max(values[:, candidates], axis=1)
        mean = values.mean(axis=0)
        if len(values) > DRAW_LIMIT:
            indices = np.random.default_rng(1621).choice(len(values), DRAW_LIMIT, replace=False)
            dots = values[indices]
        else:
            dots = values
        shown[phase] = dots
        result[phase] = {
            "n": len(block),
            "subjects": int(block.subject.nunique()),
            "shown": len(dots),
            "means": mean.tolist(),
            "mean_margin": float(margin.mean()),
            "strict_errors": int((margin < 0).sum()),
            "ties": int((margin == 0).sum()),
        }
    a, b = [result[k]["means"][label] for k in ("train", "test")]
    result.update(
        shift=b - a,
        absolute_shift=abs(b) - abs(a),
        margin_shift=result["test"]["mean_margin"] - result["train"]["mean_margin"],
    )
    return result, shown


def _decision_planes(ax: plt.Axes, bound: float, color: str) -> None:
    """Trace the edges of max-tie triangles, not full pairwise equality planes."""
    for a, b in combinations(range(3), 2):
        start = np.full(3, -bound)
        end = start.copy()
        end[[a, b]] = bound
        edge = np.full(3, bound)
        ax.plot(*np.stack([start, end, edge], axis=1), color=color, lw=0.52, alpha=0.64)
    ax.plot([-bound, bound], [-bound, bound], [-bound, bound], color=color, lw=0.65)


def _cloud(
    ax: plt.Axes, label: int, dots: dict, stats: dict, bound: float, look: Look, *, matrix: bool
) -> None:
    """Compare both samples on fixed axes without recentering logits."""
    dim = dots["train"].shape[1]
    mono = look.spec["palette"] == "mono"
    if dim == 2:
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
        ax.plot([-bound, bound], [-bound, bound], c=look.spec["ink"], lw=0.7, zorder=1)
        if look.spec["grid"] and not matrix:
            ax.grid(True, lw=0.4)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(labelsize="x-small", length=1.8, pad=1.4)
        if not matrix:
            ax.set_xlabel("z0", labelpad=0.1, fontsize="small")
            ax.set_ylabel("z1", labelpad=0.1, fontsize="small")
        else:
            ax.set(xticks=[], yticks=[])
        u, v = [stats[k]["means"][label] for k in ("train", "test")]
        if label == 1:
            ax.plot([-bound * 0.7] * 2, [u, v], color=look.spec["ink"], lw=1.1)
        else:
            ax.plot([u, v], [-bound * 0.74] * 2, color=look.spec["ink"], lw=1.1)
    else:
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=25, azim=45)
        ax.set_proj_type("ortho")
        ax.grid(look.spec["grid"])
        for j, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis)):
            axis.set_ticks([] if matrix else [-bound * 0.6, 0, bound * 0.6])
            axis.pane.fill = False
            if not matrix:
                axis.labelpad = -9
                axis.set_label_text(f"z{j}", fontsize="x-small")
        ax.tick_params(labelsize="xx-small", pad=-5)
        _decision_planes(ax, bound, look.spec["ink"])
    for i, phase in enumerate(["test", "train"]):
        color = look.color(1 - i)
        marker = "s" if mono and i else "o"
        arr = dots[phase]
        options = {"depthshade": False} if dim == 3 else {}
        ax.scatter(
            *arr.T,
            s=4 if matrix else 6,
            marker=marker,
            alpha=0.17,
            linewidths=0,
            color=color,
            rasterized=len(arr) > 450,
            **options,
        )
        mean = stats[phase]["means"]
        ax.scatter(
            *mean,
            color=color,
            edgecolor=look.spec["ink"],
            s=50 if matrix else 87,
            marker="*",
            lw=0.74,
            zorder=5,
            **options,
        )
        if dim == 2:
            start = (-bound * 0.7, mean[1]) if label else (mean[0], -bound * 0.74)
            ax.plot(*start, marker="_" if label else "|", ms=5.6, mew=1.4, color=color, zorder=6)


def _displacement(
    ax: plt.Axes, series: dict, fractions: np.ndarray, names: list, look: Look
) -> None:
    """Plot signed differences of means for the logit of the true class."""
    for j in reversed(range(len(series))):
        idx = {0: 3, 1: 2, 2: 4}[j] if len(series) == 2 else {0: 3, 1: 4, 2: 2}[j]
        kw = stroke(look, idx, names[j], marker="os^"[j] if look.spec["palette"] == "mono" else "o")
        ax.plot(fractions, series[j], label=names[j], **kw)
    subsample_axis(ax, fractions)
    ax.set(xlabel="Training fraction", ylabel="Mean test minus train")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.tick_params(axis="y", labelsize="small")
    ax.yaxis.label.set_size("small")
    ax.xaxis.label.set_size("small")
    if look.spec["grid"]:
        ax.grid(True, ls=":")
    ax.legend(fontsize="x-small", loc="best", frameon=True, fancybox=False)


def plot_voxel_logits(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render a two- or three-logit grid with a shared range and fixed test voxels."""
    matrix = kind in {"voxel_methods", "organ_methods"}
    classes = 3 if kind in {"organ_shift", "organ_methods"} else 2
    focus = kind == "lesion_shift"
    d, cols, key, groups = logit_blocks(frame, classes, matrix)
    names = d.drop_duplicates("label").sort_values("label").class_name.tolist()
    if focus:
        require(len(groups) == 4, "Supply four ATLAS-style training fractions")
    if matrix:
        cols_per_row = len(groups)
        rows = classes
        size = (1.44 if classes == 3 else 1.18) * cols_per_row
        if cols_per_row < 5:
            size = max(5.65, size)
        width = [1] * cols_per_row
    else:
        cols_per_row = 2 if focus else len(groups)
        rows = 2 if focus else classes
        size = (1.75 if classes == 3 else 1.71) * cols_per_row + 2.63
        width = [1] * cols_per_row + [1.53]
    fig = plt.figure(
        figsize=(size, rows * ((1.44 if classes == 3 else 1.27) if matrix else 1.87) + 0.68),
        layout="constrained",
    )
    grid = fig.add_gridspec(rows, len(width), width_ratios=width)
    bound = float(max(1, 5 * np.ceil(d[cols].abs().to_numpy().max() * 1.06 / 5)))
    shifts = {label: [] for label in range(classes)}
    info = []
    for j, group in enumerate(groups):
        g = d[d[key] == group]
        title = fill(str(group), 15) if matrix else f"{100 * group:g}%"
        for label in reversed(range(classes)):
            part = g[g.label == label]
            stats, dots = cloud_stats(part, cols, label)
            shifts[label].append(stats["shift"])
            info.append(
                {
                    "class": names[label],
                    "label": label,
                    "fraction": float(g.fraction.iloc[0]),
                    "method": group if matrix else None,
                    **stats,
                }
            )
            if focus and not label:
                continue
            row, col = divmod(j, 2) if focus else (classes - 1 - label, j)
            ax = fig.add_subplot(grid[row, col], projection="3d" if classes == 3 else None)
            _cloud(ax, label, dots, stats, bound, look, matrix=matrix)
            if matrix:
                if row == 0:
                    ax.set_title(title, fontsize="small", pad=3)
                if col == 0:
                    text = ax.text2D if classes == 3 else ax.text
                    text(
                        -0.04,
                        0.5,
                        fill(names[label], 12),
                        ha="right",
                        va="center",
                        transform=ax.transAxes,
                        fontsize="small",
                    )
            else:
                ax.set_title(f"{names[label]} · {title}", fontsize="small", pad=3)
    if not matrix:
        _displacement(fig.add_subplot(grid[:, -1]), shifts, np.asarray(groups), names, look)
    handles = [
        Line2D(
            [],
            [],
            marker=("s" if look.spec["palette"] == "mono" and i == 0 else "o"),
            color=look.color(i),
            linestyle="",
            label=name,
        )
        for i, name in enumerate(["Train", "Test"])
    ]
    handles.extend(
        [
            Line2D([], [], marker="*", color=look.spec["ink"], ms=8, linestyle="", label="Mean"),
            Line2D([], [], color=look.spec["ink"], lw=0.77, label="Decision boundary"),
        ]
    )
    figure_legend(fig, look, handles=handles, ncol=4, fontsize="small")
    return (
        fig,
        (
            "按真实类别分组，使用未经 softmax 的分数。星号及统计量基于当组全部输入，"
            f"每个点云最多显示 {DRAW_LIMIT} 个点。"
            + ("三维线段标出最高分相等的三角面边缘。" if classes == 3 else "对角线为等分边界。")
            + (
                "各列为固定训练量下的预定方法，使用相同训练和测试体素。"
                if matrix
                else "右侧为真类 logit 的测试均值减训练均值。与原文图 3 图注另记的绝对值差严格分开。"
            )
            + "另存相对最强竞争类的平均分差变化；体素不是独立病例。"
        ),
        {
            "dimension": classes,
            "bound": bound,
            "draw_limit": DRAW_LIMIT,
            "draw_seed": 1621,
            "blocks": info,
        },
    )


def plot_read_shift(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Accept only observed aggregate differences, never reconstruct raw scatter from them."""
    d = validate(frame, "dataset fraction# label# class_name shift#", "dataset fraction label")
    tasks = ordered(d, "dataset")
    require(1 <= len(tasks) <= 3, "Use 1-3 datasets")
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(3.11 * len(tasks), 3.06), layout="constrained", squeeze=False
    )
    records = []
    for name, ax in zip(tasks, axes.flat):
        data = d[d.dataset == name]
        unit(data.fraction)
        require((data.fraction > 0).all(), "Training fractions must be positive")
        complete(data, "fraction label")
        constant(data, "label", "class_name")
        labels = sorted(data.label.unique())
        require(
            labels in [[0, 1], [0, 1, 2]] and data.class_name.nunique() == len(labels),
            "Expected classes 0 and 1, plus optional 2",
        )
        names = data.drop_duplicates("label").sort_values("label").class_name.tolist()
        x = np.sort(data.fraction.unique().astype(float))[::-1]
        require(2 <= len(x) <= 8, "Use two to eight training fractions")
        values = {
            int(k): data[data.label == k].sort_values("fraction", ascending=False)["shift"].tolist()
            for k in labels
        }
        _displacement(ax, values, x, names, look)
        ax.set_title(name, fontsize="small")
        records.append(
            {
                "dataset": name,
                "fractions": x.tolist(),
                "class_names": names,
                "shifts": [values[k] for k in range(len(labels))],
            }
        )
    return (
        fig,
        (
            "各面板仅显示来源给出的真类 logit 有符号均值变化，横轴为训练比例，纵轴独立。"
            "不能从汇总值推断每个阶段的点云、样本数量、错误率或变化的不确定性。"
        ),
        {"series": records},
    )
