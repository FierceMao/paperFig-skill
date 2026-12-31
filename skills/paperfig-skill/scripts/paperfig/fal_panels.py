"""Source-specific panels for federated selectors and class composition."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .data import require, validate
from .fal_statistics import GROUPS, SETTINGS, acquisition_curves, design, selector_curves
from .layout import legend
from .panels import complete, integers, stroke
from .style import Look


def curve_axes(
    ax: plt.Axes, look: Look, x: np.ndarray, name: str, ytitle: str, *, cycle: bool = False
) -> None:
    """Use the actual x spacing and retain the five printed ticks for nine budgets."""
    if look.spec["palette"] == "source":
        ax.set_facecolor("#EAEAF2")
        for spine in ax.spines.values():
            spine.set_visible(False)
        if look.spec["grid"]:
            ax.grid(True, color="white", lw=0.7, linestyle="--" if cycle else "-")
    elif look.spec["grid"]:
        ax.grid(True, lw=0.48)
    idx = np.unique(np.rint(np.linspace(0, len(x) - 1, min(5, len(x)))).astype(int))
    ax.set_xticks(x[idx], [f"{v:g}" for v in x[idx]])
    ax.set_xlabel("AL cycle" if cycle else "Labeled samples (%)", fontsize="small")
    ax.set_ylabel(ytitle, fontsize="small")
    ax.set_title(name, fontsize="small", pad=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(labelsize="x-small", length=2, pad=2.5)
    ax.margins(x=0.045, y=0.07)


def band_caption(kind: str) -> str:
    """Name the uncertainty actually available in the input."""
    if kind == "none":
        return "没有可核实的离散度，未绘制阴影。"
    if kind == "digitized":
        return "阴影仅表示原图所示范围；原文未标明统计定义，不能称为标准差或置信区间。"
    return "阴影是逐预算的跨次样本标准差，不是配对差值的置信区间。"


def draw_series(
    ax: plt.Axes,
    rows: pd.DataFrame,
    label: str,
    index: int,
    look: Look,
    marker: str,
    line: str,
    *,
    key: bool,
) -> None:
    """One ordered curve, with an optional band in identical measurement units."""
    part = rows.sort_values("fraction")
    opts = stroke(look, index, label, marker=marker, line=line)
    x = part.fraction.to_numpy(float) * 100
    if "low" in part:
        ax.fill_between(
            x,
            100 * part.low.to_numpy(float),
            100 * part.high.to_numpy(float),
            alpha=look.spec["band_alpha"],
            lw=0,
            color=opts["color"],
        )
    ax.plot(
        x,
        100 * part.accuracy,
        **opts,
        markersize=min(3.3, look.spec["marker_size"]),
        linewidth=look.spec["line_width"] * 0.8,
        label=label if key else None,
    )


def plot_fal_factors(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Vary global imbalance independently from client heterogeneity."""
    cycles = kind == "fal_groups"
    data, settings, stats = (acquisition_curves if cycles else selector_curves)(frame)
    fig, axes = plt.subplots(1, 4, figsize=(10.65, 2.74), layout="constrained")
    for i, (ax, (a, r)) in enumerate(zip(axes, settings)):
        sub = data[(data.alpha == a) & (data.rho == r)]
        if cycles:
            x = np.sort(sub.cycle.unique())
            for j, g in enumerate(GROUPS):
                for k, s in enumerate(["G", "L"]):
                    rows = sub[(sub.selector == s) & (sub.group == g)].sort_values("cycle")
                    label = f"{s}-{g}"
                    style = stroke(look, j, label, marker="o^s"[j], line="--" if k else "-")
                    if look.spec["palette"] == "mono" and "linestyle" not in look.spec[
                        "series"
                    ].get(label, {}):
                        style["linestyle"] = "--" if k else "-"
                    ax.plot(
                        x,
                        100 * rows.share,
                        **style,
                        ms=3.05,
                        lw=look.spec["line_width"] * 0.86,
                        label=label if i == 0 else None,
                    )
        else:
            x = np.sort(sub.fraction.unique()) * 100
            for j, strategy in enumerate(["Entropy", "Coreset"]):
                for k, s in enumerate(["G", "L"]):
                    part = sub[(sub.strategy == strategy) & (sub.selector == s)]
                    label = f"{s}-{strategy}"
                    draw_series(
                        ax, part, label, 2 * j + k, look, "o^"[j], "--" if k else "-.", key=i == 0
                    )
        curve_axes(
            ax,
            look,
            x,
            f"({chr(97 + i)})  α = {a:g}, ρ = {r:g}",
            ("Sampling share (%)" if cycles else "Test accuracy (%)") if not i else "",
            cycle=cycles,
        )
    legend(fig, look, ncol=6 if cycles else 4, fontsize="small", columnspacing=1.25)
    if cycles:
        detail = (
            "每次运行中先累加各组新增数，再以当时总量为分母，最后等权平均各次比例。"
            if stats["basis"] == "additions"
            else "使用已给出的累计比例，不将曲线值再次累加，也不逆推逐组人数。"
        )
        caption = (
            "对比全局 G 与本地 L 查询器。按固定的训练集类别顺序划分三组。"
            + detail
            + "首轮差异单列记录；横轴是标注周期，不是联邦通信轮数。"
        )
    else:
        detail = (
            "审计按运行配对，固定为本地减全局；两侧检验在八个比较上作 Holm 校正。"
            if stats.get("observed_seeds") and stats["observed_seeds"] > 1
            else "只有汇总曲线或单次运行，不计算跨次配对检验。"
        )
        caption = (
            "按全局失衡比 ρ 与客户端浓度 α 分面，对比全局 G 和本地 L 查询器。"
            + band_caption(stats["band"])
            + "曲线面积按已观测的标注百分比作梯形积分。"
            + detail
        )
    return fig, caption + "各面板纵轴独立。", stats


def client_grid(frame: pd.DataFrame) -> tuple:
    """Validate the full inventory, including zeros and invariant class margins."""
    d = validate(frame, "alpha# rho# client# label# count#", "alpha rho client label")
    complete(d, "alpha rho client label")
    configs = design(d)
    for col in ["client", "label", "count"]:
        integers(d[col])
    for col in ["client", "label"]:
        values = sorted(d[col].unique())
        require(
            2 <= len(values) <= 20 and values == list(range(len(values))), "Use 2-20 zero-based IDs"
        )
    totals = d.groupby(SETTINGS + ["label"])["count"].sum()
    require(
        totals.gt(0).all() and totals.groupby(level=["rho", "label"]).nunique().eq(1).all(),
        "Each rho must preserve global class totals when repartitioning",
    )
    require(d.groupby(SETTINGS + ["client"])["count"].sum().gt(0).all(), "Empty training client")
    return d, configs


def plot_fal_clients(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare client-by-class counts with one marker-area scale across panels."""
    d, configs = client_grid(frame)
    n, m = d.client.nunique(), d.label.nunique()
    diameter = min(222 / n, 184 / m, 30)
    scale = diameter**2 / d["count"].max()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.95), layout="constrained")
    records = []
    for i, (ax, (a, r)) in enumerate(zip(axes.flat, configs)):
        part = d[(d.alpha == a) & (d.rho == r)]
        table = (
            part.pivot(index="client", columns="label", values="count")
            .sort_index()
            .sort_index(axis=1)
            .to_numpy(int)
        )
        positive = part[part["count"] > 0]
        ax.scatter(
            positive.client,
            positive.label,
            s=positive["count"] * scale,
            edgecolors="none",
            c=look.color(0),
            linewidths=0,
        )
        ax.set(xlim=(-0.55, n - 0.45), ylim=(-0.7, m - 0.3), xticks=range(n), yticks=range(m))
        ax.set_title(f"({chr(97 + i)})  α = {a:g}, ρ = {r:g}", fontsize="small", pad=3)
        ax.set_xlabel("Clients", fontsize="small")
        ax.set_ylabel("Classes", fontsize="small")
        ax.tick_params(labelsize="x-small", length=2.1)
        for spine in ax.spines.values():
            spine.set_visible(True)
        counts = table.sum(axis=0)
        records.append(
            {
                "alpha": a,
                "rho": r,
                "actual_ratio": float(counts.max() / counts.min()),
                "class_totals": counts.tolist(),
                "client_totals": table.sum(axis=1).tolist(),
                "missing_cells": int((table == 0).sum()),
                "table": table.tolist(),
            }
        )
    return (
        fig,
        (
            "圆面积正比于本地训练样本数，四幅图共用同一尺度，零计数不画圆。"
            f"最大圆对应 {int(d['count'].max())} 个样本。横向改变浓度参数，纵向改变名义失衡比。"
            "每行核对全局各类总量，实际总量比另存。不得由汇总数推断具体样本归属。"
        ),
        {"marker_area_per_sample": float(scale), "panels": records},
    )
