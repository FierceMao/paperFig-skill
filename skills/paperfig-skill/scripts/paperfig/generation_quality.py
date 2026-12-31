"""Fidelity diagnostics for long-tail generation, using logged evaluation outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .data import require, validate
from .panels import complete, integers, legend, ordered, panels, stroke
from .style import Look

CIFAR10 = ("airplane", "auto", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
TAU = (0.1, 0.5, 1.0, 2.0, 5.0)
OMEGA = np.arange(11) / 5


def _axes(ax: Axes, kind: str, look: Look) -> None:
    """Use the source's light grid only in the corresponding source palette."""
    if look.source_colors(kind):
        ax.set_facecolor("#EBEBF3")
        for spine in ax.spines.values():
            spine.set_visible(False)
    if look.spec["grid"]:
        ax.grid(
            color="white" if look.source_colors(kind) else look.spec["grid_color"],
            lw=0.69,
            axis="y" if kind == "diffusion_weight" else "both",
        )


def plot_fid_gain(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Subtract in the lower-is-better direction before smoothing across class IDs."""
    d = validate(frame, "class_index# train_n# ddpm_fid# cbdm_fid#", "class_index")
    integers(d.train_n, 1)
    require(set(d.class_index) == set(range(100)), "Supply class indices 0 to 99")
    d = d.sort_values("class_index")
    require(
        d.train_n.is_monotonic_decreasing and d.train_n.nunique() > 1,
        "Class indices must follow non-increasing long-tail training counts",
    )
    require((d[["ddpm_fid", "cbdm_fid"]] >= 0).all().all(), "FID must be nonnegative")
    raw = d.ddpm_fid - d.cbdm_fid
    curve = raw.rolling(5, center=True, min_periods=1).mean().to_numpy()
    x = d.class_index.to_numpy()
    fig, (ax,) = panels(1, 1, (5.45, 2.99), look, grid=True)
    handles = []
    for i, (label, mask) in enumerate((("Better", curve >= 0), ("Worse", curve < 0))):
        color = look.color(i)
        ax.fill_between(x, curve, 0, where=mask, interpolate=True, color=color, lw=0)
        handles.append(Patch(color=color, label=label))
    ax.plot(x, curve, ls="--", lw=0.97, color=look.color(2))
    ax.axhline(0, lw=0.5, color=look.spec["muted"])
    ax.set(xlabel="Class Index", ylabel="FID(DDPM) - FID(CBDM)", xticks=range(0, 101, 20))
    ax.legend(handles=handles, loc="best", frameon=True, fontsize="small")
    return (
        fig,
        (
            "按训练样本数递减的 100 个类别，逐类用 DDPM 的 FID 减去 CBDM 的 FID。"
            "虚线为五类居中移动平均，端点用可用邻类；正值表示 CBDM 的 FID 较低。"
            "原始差值及被平滑掩盖的退化类索引另见审计，阴影不是置信区间。"
        ),
        {
            "class_index": x.tolist(),
            "raw": raw.tolist(),
            "centered_mean": curve.tolist(),
            "window": 5,
            "hidden_regressions": x[(raw.to_numpy() < 0) & (curve >= 0)].tolist(),
        },
    )


def plot_fid_by_class(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare matched per-class 5K vs 5K FID evaluations, never average into FID."""
    d = validate(frame, "method label real_n# generated_n# fid#")
    complete(d, "method label")
    methods = ordered(d, "method")
    require(
        len(methods) == 4 and set(d.label) == set(CIFAR10), "Use four methods and CIFAR-10 labels"
    )
    require(
        d.real_n.eq(5000).all() and d.generated_n.eq(5000).all(),
        "Match 5000 real and 5000 generated images for every class",
    )
    require(d.fid.ge(0).all(), "FID must be nonnegative")
    fig, (ax,) = panels(1, 1, (6.8, 3.26), look)
    stats = {
        "class_order": list(CIFAR10),
        "real_per_class": 5000,
        "generated_per_class": 5000,
        "fid": {},
    }
    x = np.arange(10)
    for i, name in enumerate(methods):
        y = d[d.method == name].set_index("label").loc[list(CIFAR10), "fid"].to_numpy()
        stats["fid"][name] = y.tolist()
        ax.bar(x + 0.19 * (i - 1.5), y, width=0.19, label=name, color=look.color(i))
    ax.set(ylabel="FID", xticks=x, xticklabels=CIFAR10, ylim=(0, max(1, d.fid.max() * 1.12)))
    ax.yaxis.set_major_locator(MaxNLocator(10))
    legend(ax, loc="best", fontsize="small")
    return (
        fig,
        (
            "CIFAR10-LT 类条件生成的逐类 FID，越低越好。每种方法每类生成 5000 张，"
            "与相应平衡参考集同类的 5000 张真实图像比较。标签顺序固定，柱高来自独立的逐类评估，"
            "不能用十根柱的平均值替代全局 FID。"
        ),
        stats,
    )


def plot_fid_progress(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use discriminator exposure as the x axis, not epochs or generator steps."""
    d = validate(frame, "method reals# fid_fs# subset real_per_class#")
    integers(d.reals)
    integers(d.real_per_class, 1)
    require(d.fid_fs.ge(0).all(), "FID-FS must be nonnegative")
    complete(d, "method reals")
    require(
        d.subset.nunique() == d.real_per_class.nunique() == 1,
        "Use a fixed few-shot reference subset and equal real counts per class",
    )
    names = ordered(d, "method")
    x = np.sort(d.reals.unique())
    require(len(names) == 4 and len(x) >= 2, "Compare four methods on a shared exposure grid")
    fig, (ax,) = panels(1, 1, (5.18, 3.68), look)
    _axes(ax, kind, look)
    stats = {
        "subset": d.subset.iloc[0],
        "real_per_class": int(d.real_per_class.iloc[0]),
        "reals": x.tolist(),
        "fid_fs": {},
    }
    for j, name in enumerate(names):
        values = d[d.method == name].sort_values("reals").fid_fs
        stats["fid_fs"][name] = values.tolist()
        ax.plot(x, values, label=name, lw=1.35, **stroke(look, j, name, marker=""))
    ax.set(xlabel="Training Progress (reals shown to D)", ylabel="FID Few-Shot (FID-FS)")
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:g}M" if x[-1] >= 1e6 else f"{v:g}")
    legend(ax, loc="best", fontsize="small")
    return (
        fig,
        (
            "在相同少样本类别子集和固定参考协议下，按判别器累计接收的真实图片数比较四种方法。"
            "每个点为该子集实测的联合 FID-FS，越低越好；每类真实参考图像数相同。"
            "仅对应训练曲线，未绘制论文中的生成样例。"
        ),
        stats,
    )


def plot_diffusion_sweep(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render two distinct CBDM ablations with fixed budgets and original grids."""
    weight = kind == "diffusion_weight"
    key = "tau_ratio" if weight else "omega"
    d = validate(
        frame, ("tau_ratio#" if weight else "method omega#") + " generated_n# fid# inception#"
    )
    require(d.generated_n.eq(10000).all(), "Ablations require 10000 generated images at each point")
    require(d.fid.ge(0).all() and d.inception.ge(1).all(), "Invalid FID or Inception Score")
    if weight:
        require("method" not in d or d.method.eq("CBDM").all(), "Weight sweep is CBDM only")
        d["method"] = "CBDM"
    complete(d, "method " + key)
    names = ["CBDM"] if weight else ["DDPM", "CBDM"]
    expected = np.array(TAU) if weight else OMEGA
    levels = np.sort(d[key].unique())
    require(
        set(d.method) == set(names)
        and len(levels) == len(expected)
        and np.allclose(expected, levels, atol=1e-10, rtol=0),
        f"Expected {names} and the paper's {key} grid",
    )
    fig, axes = panels(2, 2, (3.48, 2.57), look)
    stats = {key: levels.tolist(), "generated_n": 10000, "metrics": {}}
    for ax, (metric, label) in zip(axes, (("fid", "FID"), ("inception", "IS"))):
        _axes(ax, kind, look)
        stats["metrics"][metric] = {}
        for i, name in enumerate(names):
            y = d[d.method == name].sort_values(key)[metric].to_numpy()
            stats["metrics"][metric][name] = y.tolist()
            if weight:
                x = np.arange(len(levels))
                ax.bar(x, y, color=[look.color(j) for j in x])
                ax.set(
                    xticks=x,
                    xticklabels=[f"{v:.1f}" for v in levels],
                    xlabel="× τ₀",
                    ylim=(0, None),
                )
            else:
                ax.plot(levels, y, label=name, lw=1.48, ms=4, **stroke(look, i, name, marker="o"))
                ax.set(xticks=np.linspace(0, 2, 9), xlabel="ω")
                ax.tick_params(axis="x", labelsize="small")
                legend(ax, loc="best", frameon=False)
        ax.set_ylabel(label)
    description = (
        "比较五个正则化权重倍数，基准 τ₀ 为 0.001。柱形从零起，不预先把某个点称为最优。"
        if weight
        else "按 0.2 的步长比较 0 至 2 的引导强度，折线连接 DDPM 与 CBDM 各自的 11 个实测点。"
    )
    return (
        fig,
        (
            description + "每个条件使用 10000 张生成图片。左为 FID，越低越好；右为 IS，越高越好。"
            "两种指标分别报告，不据此自动选择测试集上的最优参数。"
        ),
        stats,
    )
