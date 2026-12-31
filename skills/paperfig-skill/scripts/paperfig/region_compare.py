"""Per-spoke DSC scales, ablation curves, and paired score distributions."""

from __future__ import annotations

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .data import require, unit, validate
from .layout import legend, log_ticks
from .panels import complete, constant, ordered, panels, stroke
from .style import Look


def check_tasks(d: pd.DataFrame, n_tasks: tuple, n_models: tuple) -> tuple:
    """Keep one evaluation protocol per dataset; allow mixed datasets only explicitly."""
    names, models = ordered(d, "dataset"), ordered(d, "method")
    require(n_tasks[0] <= len(names) <= n_tasks[1], f"Need {n_tasks[0]}-{n_tasks[1]} datasets")
    require(n_models[0] <= len(models) <= n_models[1], f"Need {n_models[0]}-{n_models[1]} methods")
    for col in ("phase", "network"):
        constant(d, "dataset", col)
    require(
        d.phase.isin(["validation", "test", "published"]).all(),
        "Supply validation, test or published phase",
    )
    unit(d.dsc)
    tasks = d[["dataset", "phase", "network"]].drop_duplicates().to_dict("records")
    return names, models, tasks


def radar_data(frame: pd.DataFrame) -> dict:
    """Map each fraction to the limits explicitly declared for its own dataset."""
    d = validate(frame, "dataset method phase network dsc# low# high#")
    complete(d, "dataset method")
    names, models, tasks = check_tasks(d, (6, 6), (2, 6))
    for col in ("low", "high"):
        constant(d, "dataset", col)
        unit(d[col])
    require(
        (d.low < d.high).all() and d.dsc.between(d.low, d.high).all(),
        "Every result must be inside its declared nondegenerate scale",
    )
    only = d.drop_duplicates("dataset")
    bounds = only[["low", "high"]].to_numpy(float)
    require(
        (bounds[:, 1] - bounds[:, 0] >= 0.001).all(),
        "Each range must cover at least 0.1 percentage point",
    )
    values = (
        d.pivot(index="method", columns="dataset", values="dsc").loc[models, names].to_numpy(float)
    )
    scaled = (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    return {
        "datasets": names,
        "methods": models,
        "tasks": tasks,
        "bounds": bounds.tolist(),
        "dsc": values.tolist(),
        "scaled": scaled.tolist(),
    }


def plot_radar(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare six tasks on concentric rings; do not pool polygon areas."""
    info = radar_data(frame)
    fig, ax = plt.subplots(
        figsize=(6.02, 4.42), layout="constrained", subplot_kw={"projection": "polar"}
    )
    theta = np.arange(6) * np.pi / 3
    ax.set(
        ylim=(0, 1.24), xticks=theta, xticklabels=[], yticks=[0.25, 0.5, 0.75, 1], yticklabels=[]
    )
    ax.grid(True, color=look.spec["grid_color"], lw=0.64)
    ax.spines["polar"].set_visible(False)
    for angle, label, (a, b) in zip(theta, info["datasets"], info["bounds"]):
        ax.text(
            angle,
            1.18,
            fill(label, 14, break_long_words=True),
            ha="center",
            va="center",
            fontsize="small",
        )
        for r in (0.25, 0.5, 0.75, 1):
            value = (a + r * (b - a)) * 100
            ax.text(
                angle,
                r,
                f"{value:.3f}".rstrip("0").rstrip("."),
                ha="center",
                va="center",
                fontsize="x-small",
                zorder=5,
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", ec="none", alpha=0.73),
            )
    for j, (label, row) in enumerate(zip(info["methods"], info["scaled"])):
        kw = stroke(look, j, label, marker="o" if look.spec["palette"] == "mono" else "")
        ax.plot(np.r_[theta, 2 * np.pi], row + [row[0]], label=label, **kw)
        ax.fill(theta, row, fc=kw["color"], alpha=look.spec["band_alpha"], ec="none")
    legend(fig, look, ncol=3, fontsize="small")
    return (
        fig,
        (
            "每条辐轴独立标出 DSC 百分数，越靠外越高；内点和外圈由各任务的 low、high 确定。"
            "只能在同一辐轴比较方法，不能据多边形面积比较总性能。网络、评估集及原始比例另存。"
        ),
        info,
    )


def plot_lambda(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep full positive weight ranges and every low value visible."""
    d = validate(frame, "dataset method phase network weight# dsc#")
    names, models, tasks = check_tasks(d, (1, 3), (2, 6))
    complete(d, "dataset method weight")
    weights = np.sort(d.weight.unique().astype(float))
    require(
        len(weights) >= 3 and 1e-12 <= weights[0] < weights[-1] <= 1e12,
        "Use at least three distinct positive weights in [1e-12,1e12]",
    )
    fig, axes = panels(len(names), len(names), (3.21, 2.68), look)
    results = []
    source_order = ["RCE (L1)", "RCE (KL)", "DBCE", "DiceCE", "LogDiceCE"]
    use_source_order = set(models) <= set(source_order)
    for i, (ax, name) in enumerate(zip(axes, names)):
        part = d[d.dataset == name]
        for index, model in enumerate(models):
            j = source_order.index(model) if use_source_order else index
            run = part[part.method == model].sort_values("weight")
            values = run.dsc.to_numpy(float)
            kw = stroke(
                look, j, model, marker="o^ss^D"[j], line=["-", "-", "-.", "-", "--", ":"][j]
            )
            if look.spec["palette"] == "mono" and "marker" not in look.spec["series"].get(
                model, {}
            ):
                kw["marker"] = "o^sDvP"[j]
            ax.plot(weights, 100 * values, label=model if i == 0 else None, **kw)
            results.append({"dataset": name, "method": model, "dsc": values.tolist()})
        ax.set_xscale("log")
        log_ticks(ax.xaxis, dense=weights[-1] / weights[0] < 10)
        if len(weights) <= 6 and np.min(np.diff(np.log10(weights))) >= 0.14 * np.log10(
            weights[-1] / weights[0]
        ):
            ax.set_xticks(weights)
        ax.set_xlabel("λ")
        if not i:
            ax.set_ylabel("DSC (%)")
        ax.set_title(f"({chr(97 + i)}) {name}", fontsize="medium")
        v = part.dsc.to_numpy(float) * 100
        pad = max(0.5, float(np.ptp(v)) * 0.08)
        ax.set_ylim(max(-0.4, float(v.min() - pad)), min(100.4, float(v.max() + pad)))
        if look.spec["grid"]:
            ax.grid(True, linestyle="-.", lw=0.48)
    legend(fig, look, ncol=min(5 if len(names) == 3 else 3, len(models)), fontsize="small")
    return (
        fig,
        (
            "各面板在相同正权重网格上比较损失函数，横轴取对数，纵轴为 DSC 百分数，按任务独立定界。"
            "显示所有输入记录；原图越界的点不能按边界值或零补入。禁止以测试集峰值选权重。"
        ),
        {"tasks": tasks, "weights": weights.tolist(), "scores": results},
    )


def plot_dsc_violin(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display paired cases from a declared unit with observed min-to-max support."""
    d = validate(frame, "dataset method phase network unit case dsc#")
    names, models, tasks = check_tasks(d, (1, 5), (2, 5))
    constant(d, "dataset", "unit")
    fig, (ax,) = panels(1, 1, (max(4.3, len(names) * (0.69 + 0.355 * len(models))), 3.56), look)
    centers = []
    results = []
    for j, name in enumerate(names):
        part = d[d.dataset == name]
        complete(part, "method case")
        require(
            set(part.method) == set(models) and part.case.nunique() >= 2,
            "At least two paired cases per task; do not duplicate summary scores",
        )
        base = (len(models) + 1.08) * j
        centers.append(base + (len(models) - 1) / 2)
        for i, method in enumerate(models):
            data = part[part.method == method].sort_values("case")
            values = data.dsc.to_numpy(float) * 100
            low, high, mean = float(values.min()), float(values.max()), float(values.mean())
            x = base + i
            color = stroke(look, i, method)["color"]
            label = method if not j else None
            hatch = ["/", "\\", "x", "-", "."][i] if look.spec["palette"] == "mono" else None
            if high - low > 1e-9:
                ys = np.linspace(low, high, 160)
                f = gaussian_kde((values - low) / (high - low))(np.linspace(0, 1, len(ys)))
                w = 0.435 * f / f.max()
                ax.fill_betweenx(
                    ys,
                    x - w,
                    x + w,
                    alpha=0.36,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.38,
                    hatch=hatch,
                    label=label,
                )
            else:
                ax.scatter([x], [mean], marker="s", s=22, color=color, label=label)
            ax.vlines(x, low, high, color=color, lw=0.76)
            ax.hlines([low, high], x - 0.22, x + 0.22, color=color, lw=0.8)
            ax.hlines(mean, x - 0.27, x + 0.27, color=color, lw=1.32)
            ax.text(
                x,
                mean + 1.25,
                f"{mean:.1f}",
                ha="center",
                va="bottom",
                weight="bold",
                fontsize="small",
                zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.62, "pad": 0.14},
            )
            results.append(
                {
                    "dataset": name,
                    "unit": part.unit.iloc[0],
                    "method": method,
                    "n": len(values),
                    "min_pct": low,
                    "max_pct": high,
                    "mean_pct": mean,
                    "constant": high - low <= 1e-9,
                }
            )
    ax.set(
        ylim=(-4, 108),
        ylabel="DSC (%)",
        xticks=centers,
        xticklabels=[fill(k, 16) for k in names],
        xlim=(-0.75, base + len(models) - 0.25),
    )
    ax.tick_params(axis="x", labelsize="small")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    legend(
        fig, look, [unique[m] for m in models], models, ncol=min(len(models), 4), fontsize="small"
    )
    return (
        fig,
        (
            "同一数据集内逐个配对观测。横线和数字为百分制算术均值，竖线为最小至最大值；"
            "按 Scott 带宽的高斯核估计在观测范围内独立缩放至相同最大宽度。"
            "常数列只标单值。宽度不是样本量，汇总表不足以恢复分布。"
        ),
        {"tasks": tasks, "summary": results},
    )
