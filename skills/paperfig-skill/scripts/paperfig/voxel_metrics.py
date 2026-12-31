"""Foreground scarcity, per-class metrics and intensity overlap after Li et al."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from .data import require, unit, validate
from .layout import legend as figure_legend
from .panels import constant, integers, legend, ordered, panels, stroke
from .style import Look


def subsample_axis(ax: plt.Axes, amounts: np.ndarray, *, compact: bool = False) -> None:
    """Keep fractions on a continuous decreasing scale; drop only colliding labels."""
    span = float(np.ptp(amounts))
    distinct = [float(amounts[0])]
    for a in amounts[1:-1]:
        if min(abs(distinct[-1] - a), abs(amounts[-1] - a)) >= span * (0.22 if compact else 0.15):
            distinct.append(float(a))
    distinct.append(float(amounts[-1]))
    ax.set_xlim(float(amounts[0] + span * 0.055), float(amounts[-1] - span * 0.055))
    ax.set_xticks(distinct)
    ax.xaxis.set_major_formatter(
        PercentFormatter(
            xmax=1,
            decimals=1 if any(abs(100 * v - round(100 * v)) > 0.0001 for v in distinct) else 0,
        )
    )
    ax.tick_params(axis="x", labelsize="x-small")


def plot_voxel_budget(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare published or measured summaries, not a harmonic mean of class averages."""
    keys = ["test_dsc", "sensitivity", "precision", "train_dsc"]
    d = validate(
        frame,
        "dataset model target protocol fraction# n_train# " + " ".join(keys),
        "dataset model target fraction",
    ).reset_index(drop=True)
    unit(d.fraction)
    hidden = d[keys].eq("occluded")
    require(
        d.loc[hidden.any(axis=1), "protocol"].eq("digitized").all(),
        "Only digitized series can flag occluded markers",
    )
    for col in keys:
        values = pd.to_numeric(d.loc[~hidden[col], col], errors="raise")
        unit(values)
        d[col] = values.reindex(d.index).astype(float)
    require(d[keys].notna().any(axis=1).all(), "No visible scores for one setting")
    require((d.fraction > 0).all(), "Positive data fractions required")
    integers(d.n_train, 1)
    d.n_train = d.n_train.astype(int)
    constant(d, "dataset model fraction", "n_train")
    constant(d, "dataset model", "protocol")
    for _, block in d.groupby(["dataset", "model"], sort=False):
        require(
            len(block) == block.fraction.nunique() * block.target.nunique(),
            "Use the same training fractions for all targets of a model on one dataset",
        )
    tasks = d[["dataset", "model", "target"]].drop_duplicates()
    require(1 <= len(tasks) <= 10, "Use 1-10 tasks")
    cols = (len(tasks) + 1) // 2 if len(tasks) > 5 else len(tasks)
    fig, axes = panels(len(tasks), cols, (max(2.16, 5.6 / cols), 2.56), look)
    details = []
    for i, (ax, task) in enumerate(zip(axes, tasks.itertuples(index=False))):
        dataset, model, target = task
        part = d[(d.dataset == dataset) & (d.model == model) & (d.target == target)].sort_values(
            "fraction", ascending=False
        )
        a = part.fraction.to_numpy(float)
        require(part[keys].notna().any().all(), "One metric has no visible measurements")
        require(
            2 <= len(a) <= 12 and (np.diff(part.n_train) < 0).all(),
            "Counts must strictly increase with the training fraction",
        )
        for j, (key, name) in enumerate(
            zip(keys, ["Test DSC", "Test sensitivity", "Test precision", "Train DSC"])
        ):
            kw = stroke(
                look, j, name, marker="os^D"[j] if look.spec["palette"] == "mono" else "ooos"[j]
            )
            ax.plot(a, part[key], label=name if i == 0 else None, markerfacecolor="none", **kw)
        subsample_axis(ax, a, compact=True)
        low = float(part[keys].min().min())
        bottom = max(0, np.floor((low - 0.035) * 10) / 10)
        ax.set(ylim=(bottom, 1.016))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(axis="y", labelsize="small")
        ax.set_title(f"{model}\n{target}", fontsize="small")
        ax.set_xlabel(dataset, fontsize="small")
        if look.spec["grid"]:
            ax.grid(True, ls=":", lw=0.44)
        den = part.sensitivity + part.precision
        harmonic = 2 * part.sensitivity * part.precision / den.where(den > 0, 1)
        details.append(
            {
                "dataset": dataset,
                "model": model,
                "target": target,
                "protocol": part.protocol.iloc[0],
                "fractions": a.tolist(),
                "n_train": part.n_train.to_list(),
                "occluded": {k: part.loc[part[k].isna(), "fraction"].tolist() for k in keys},
                "gap": [
                    float(v) if np.isfinite(v) else None for v in part.train_dsc - part.test_dsc
                ],
                "dsc_minus_harmonic_of_means": [
                    float(v) if n > 0 and np.isfinite(v) else None
                    for v, n in zip(part.test_dsc - harmonic, den)
                ],
            }
        )
    figure_legend(fig, look, ncol=4 if cols >= 4 else 2, fontsize="small")
    return (
        fig,
        (
            "横轴按训练量从多到少连续排列，纵轴范围随任务而异。每格对照训练 DSC、测试 DSC、测试敏感度和精确率。"
            "各项取自同一协议的汇总；逐病例平均 DSC 一般不等于平均敏感度与平均精确率的调和均值。"
            + (
                f"共 {int(hidden.sum().sum())} 个标记被遮挡，断开对应折线，不填零。"
                if hidden.any().any()
                else ""
            )
        ),
        {"tasks": details},
    )


def focal_shapes(p: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the positive-class summands in equations 10 and 12; no smoothing."""
    require(p.ndim == 1 and p.size > 0 and ((p > 0) & (p <= 1)).all(), "Use 0 < p <= 1")
    require(np.isfinite(gamma) and gamma >= 0, "Nonnegative focusing exponent required")
    atten = (1.0 - p) ** gamma
    return -atten * np.log(p), atten * (1 - p) / (1 + p)


def plot_voxel_focal(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Contrast focal CE with the separate false-negative attenuation on Dice."""
    d = validate(frame, "probability#", "probability").sort_values("probability")
    p = d.probability.to_numpy(float)
    require(len(p) >= 10 and p[0] <= 0.1 and p[-1] == 1, "Span a near-zero value through 1")
    fig, axes = panels(2, 2, (3.05, 2.73), look)
    results = []
    for i, g in enumerate([0, 1, 2, 4]):
        values = focal_shapes(p, g)
        for j, ax in enumerate(axes):
            name = f"γ = {g}" if g else ["Cross Entropy", "DSC"][j]
            ax.plot(p, values[j], label=name, **stroke(look, i, name, marker=""))
        results.append(
            {"gamma": g, "max_ce": float(values[0].max()), "max_dsc": float(values[1].max())}
        )
    for j, ax in enumerate(axes):
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1 if j else max(10, np.ceil(-np.log(p[0])))),
            xlabel="Probability",
            ylabel="Loss",
            xticks=[0, 0.5, 1],
        )
        if look.spec["grid"]:
            ax.grid(True, lw=0.52)
        legend(ax, loc="upper right", fontsize="small")
    return (
        fig,
        (
            "取单个真类分量，左为交叉熵，右为 DSC 假阴性项。两边分别乘以相同的焦点因子，"
            "γ 为 0、1、2、4。零概率处交叉熵发散，不作有限替换。图示不是整批多类目标或非对称训练结果。"
        ),
        {"range": [float(p[0]), float(p[-1])], "curves": results},
    )


def plot_voxel_counts(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Mark a broken bar only when background overwhelms all foreground bars."""
    d = validate(frame, "index# label count# rare#", "index").sort_values("index")
    require(
        4 <= len(d) <= 20 and list(d["index"]) == list(range(len(d))),
        "Index classes from background 0",
    )
    require(d.label.is_unique and (d.label.str.len() <= 12).all(), "Use distinct short class codes")
    integers(d["count"], 1)
    require(
        set(d.rare) == {0, 1} and d.rare.iloc[0] == 0 and d.rare.sum() < len(d) - 1,
        "Identify rare and common foreground explicitly; background is not rare",
    )
    counts = d["count"].to_numpy(float)
    require((counts <= 1e15).all(), "Expected pixel totals no higher than 1e15")
    unit_size = 10000
    y = counts / unit_size
    fg_max = float(max(y[1:]))
    broken = y[0] > 2.2 * fg_max
    cap = 1.37 * fg_max if broken else float(y[0])
    plotted = y.copy()
    plotted[0] = cap
    top = max(plotted) * 1.14
    fig, (ax,) = panels(1, 1, (max(4.5, 0.493 * len(y)), 3.54), look)
    x = np.arange(len(y))
    ax.bar(x, plotted, width=0.78, color=look.color(0), edgecolor=look.spec["ink"], lw=0.57)
    if broken:
        ax.plot(
            [-0.43, 0.43], [0.71 * cap, 0.64 * cap], color="white", lw=5.3, solid_capstyle="butt"
        )
    decimals = 1 if np.allclose(np.round(y, 1), y, atol=1e-8, rtol=0) else 4
    labels = [f"{v:.{decimals}f}" for v in y]
    angle = 90 if any(len(label) > 5 for label in labels[1:]) else 0
    for i, (value, name) in enumerate(zip(plotted, labels)):
        ax.text(
            i,
            value + 0.012 * top,
            name,
            ha="center",
            va="bottom",
            fontsize="x-small",
            rotation=angle if i else 0,
        )
    ax.set(
        xticks=x,
        xticklabels=d.label,
        ylim=(0, top * (1.22 if angle else 1)),
        ylabel="Pixel count (×10⁴)",
        xlim=(-0.83, len(y) - 0.48),
    )
    ax.tick_params(
        axis="x", labelsize="small", labelrotation=35 if d.label.str.len().max() > 4 else 0
    )
    for label, rare in zip(ax.get_xticklabels(), d.rare):
        if rare:
            label.set_weight("bold")
    return (
        fig,
        (
            "以一万像素为单位，粗体标签是预先声明的稀有前景。"
            + (
                "背景柱有断口，标签给出实际值；其高度不可用于比例计算。"
                if broken
                else "柱高按同一尺度绘制。"
            )
            + "总数之比不是逐图失衡比的均值。输入若来自印刷值，计数精度受原图舍入限制。"
        ),
        {
            "background_break": bool(broken),
            "labels": d.label.tolist(),
            "counts": d["count"].astype(int).tolist(),
            "rare_ids": d.loc[d.rare == 1, "index"].astype(int).tolist(),
            "scale": unit_size,
        },
    )


def histogram_mass(frame: pd.DataFrame) -> tuple:
    """Compare conditional frequency mass under fixed, identical bin edges."""
    d = validate(frame, "dataset channel label left# right# count#", "dataset channel label left")
    integers(d["count"])
    require((d.left < d.right).all(), "Empty or reversed intensity bin")
    tasks = d[["dataset", "channel"]].drop_duplicates()
    require(1 <= len(tasks) <= 6, "Use one to six acquisition channels")
    results = []
    for dataset, channel in tasks.itertuples(index=False, name=None):
        part = d[(d.dataset == dataset) & (d.channel == channel)]
        names = ordered(part, "label")
        require(2 <= len(names) <= 3, "Use two or three pixel classes")
        hist = {}
        edges = None
        totals = {}
        for label in names:
            rows = part[part.label == label].sort_values("left")
            left, right = rows.left.to_numpy(float), rows.right.to_numpy(float)
            require(
                4 <= len(rows) <= 1024 and np.allclose(left[1:], right[:-1], rtol=0, atol=1e-10),
                "Use contiguous bins and include all zero-count bins",
            )
            widths = right - left
            require(
                np.allclose(widths, widths[0], atol=1e-10, rtol=1e-7), "Equal-width bins required"
            )
            current = np.r_[left, right[-1]]
            if edges is not None:
                require(np.array_equal(edges, current), "Different label bin edges")
            edges = current
            counts = rows["count"].to_numpy(float)
            total = float(counts.sum())
            require(total > 0, "No observations for a label")
            totals[label] = int(total)
            hist[label] = counts / total
        results.append((dataset, channel, edges, hist, totals))
    return results


def plot_intensity(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Layer class-conditional probabilities, not densities or pooled counts."""
    blocks = histogram_mass(frame)
    fig, axes = panels(len(blocks), 2, (2.98, 2.31), look)
    details = []
    for ax, (name, channel, edges, hist, totals) in zip(axes, blocks):
        overlaps = []
        # Fig. 10 keeps tumor orange in both the binary and three-class panels.
        order = [0, 2, 1] if len(hist) == 3 else [0, 1]
        for i, (label, mass) in enumerate(hist.items()):
            c = stroke(look, order[i], label)["color"]
            ax.stairs(
                mass,
                edges,
                fill=True,
                color=c,
                alpha=0.59,
                label=label,
                lw=0.46,
                hatch=["/", "\\", "x"][i] if look.spec["palette"] == "mono" else None,
            )
            for other in list(hist)[:i]:
                overlaps.append(
                    {"a": other, "b": label, "sum_min": float(np.minimum(mass, hist[other]).sum())}
                )
        ax.set(
            xlim=(float(edges[0]), float(edges[-1])),
            ylim=(0, max(float(m.max()) for m in hist.values()) * 1.34),
        )
        ax.tick_params(labelsize="small")
        ax.set_title(f"{name} · {channel}", fontsize="small")
        ax.set_ylabel("Probability per bin", fontsize="small")
        ax.set_xlabel("Intensity", fontsize="small")
        legend(ax, loc="upper right", fontsize="x-small", labelspacing=0.06)
        details.append(
            {
                "dataset": name,
                "channel": channel,
                "totals": totals,
                "bins": len(edges) - 1,
                "bin_width": float(edges[1] - edges[0]),
                "overlap": overlaps,
            }
        )
    return (
        fig,
        (
            "每个通道内使用统一等宽分箱，分别按各真实类别的像素总数归一化。纵轴是每箱概率，"
            "不是概率密度或类先验。另存成对概率交集总量，不能凭边缘重叠判断多通道可分性。"
        ),
        {"panels": details},
    )
