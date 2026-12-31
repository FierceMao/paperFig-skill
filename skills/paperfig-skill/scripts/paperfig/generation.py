"""Long-tailed generation: class frequencies and score-error fields."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from .data import require, validate
from .panels import complete, integers, ordered, panels
from .style import Look


def plot_generated(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use measured class counts, never estimate FID from class proportions."""
    d = validate(frame, "series class count#")
    complete(d, "series class")
    integers(d["count"])
    require("fid" in d, "Supply measured FID for each generator")
    names = ordered(d, "series")
    labels = ordered(d, "class")
    require(len(names) == 5 and names[0] == "Train", "Use Train followed by four generators")
    require(2 <= len(labels) <= 20, "Use 2–20 classes, including absent classes with count 0")
    fig, axes = panels(5, 5, (2.53, 2.09), look)
    stats = {"class_order": labels, "series": {}}
    n_generated = None
    for i, (ax, name) in enumerate(zip(axes, names)):
        block = d[d.series == name].set_index("class").loc[labels]
        n = int(block["count"].sum())
        require(n > 0, "Empty series")
        fid = None
        title = "Training Distribution"
        if i:
            values = pd.to_numeric(block.fid, errors="raise")
            require(
                values.notna().all()
                and values.nunique() == 1
                and np.isfinite(values).all()
                and values.ge(0).all(),
                "Use one finite, nonnegative FID per model",
            )
            fid = float(values.iloc[0])
            title = f"{name} (FID: {fid:.2f})"
            if n_generated is None:
                n_generated = n
            require(n_generated == n, "Equalize the number of generated samples across models")
        else:
            require(
                block.fid.fillna("").astype(str).str.strip().eq("").all(),
                "Leave training FID blank",
            )
        frequency = block["count"].to_numpy(float) / n
        stats["series"][name] = {"n": n, "probability": frequency.tolist(), "fid": fid}
        ax.bar(range(len(labels)), frequency, width=0.8, color=look.color(0))
        ax.set_xticks(
            range(len(labels)), labels, rotation=45 if len(labels) > 10 else 0, fontsize="small"
        )
        ax.set_title(title)
        ax.set(xlabel="Classes", ylabel="Probability")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    limit = max(0.30, max(max(s["probability"]) for s in stats["series"].values()) * 1.03)
    for ax in axes:
        ax.set_ylim(0, limit)
    return (
        fig,
        (
            f"左为训练类别频率，右为四个生成器各 {n_generated} 个样本在同一外部标注器下的预测类别分布。"
            "各标题中的 FID 来自独立特征评价；类别频率接近均匀不能证明生成质量、类内多样性或真实性。"
        ),
        stats,
    )


def plot_score_field(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display observed densities and pointwise squared errors on one common grid."""
    d = validate(frame, "group time# x# density# target_score# mutual_score# vanilla_score#")
    complete(d, "group time x")
    require(set(d.group) == {"Tail", "Head"}, "Provide Tail and Head groups")
    require(
        d.density.ge(0).all() and d.time.min() == 0, "Need nonnegative densities and initial time 0"
    )
    t, x = (np.sort(d[c].unique()) for c in ("time", "x"))
    for axis in (t, x):
        require(
            len(axis) >= 3 and np.allclose(np.diff(axis), np.diff(axis)[0]), "Use a uniform grid"
        )
    d["mutual"] = np.square(d.target_score - d.mutual_score)
    d["vanilla"] = np.square(d.target_score - d.vanilla_score)
    require(np.isfinite(d[["mutual", "vanilla"]]).all().all(), "Score error overflow")
    density_max = float(d.density.max())
    error_max = float(max(d.mutual.max(), d.vanilla.max()))
    require(d.groupby(["group", "time"]).density.max().gt(0).all(), "A density slice has no mass")
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(10.14, 4.88),
        layout="constrained",
        sharey=True,
        gridspec_kw={"width_ratios": [0.18, 1, 1, 1]},
    )
    info = {
        "shape": [len(x), len(t)],
        "max_density": density_max,
        "max_squared_error": error_max,
        "groups": {},
    }
    cmap = plt.get_cmap("viridis") if look.source_colors(kind) else look.heatmap()
    for j, name in enumerate(("Tail", "Head")):
        block = d[d.group == name]
        first = block[block.time == 0].sort_values("x")
        ax = axes[j, 0]
        ax.fill_betweenx(x, 0, first.density.to_numpy(), color=look.color(0), alpha=0.18)
        ax.plot(first.density, x, color=look.color(0), lw=1)
        ax.invert_xaxis()
        ax.set(xticks=[], ylabel=f"{name}  ·  x")
        if not j:
            ax.set_title("Initial")
        info["groups"][name] = {}
        for i, (key, title) in enumerate(
            [
                ("density", "Conditional density"),
                ("mutual", "Squared error · mutual"),
                ("vanilla", "Squared error · baseline (β = 0)"),
            ],
            start=1,
        ):
            arr = block.pivot(index="x", columns="time", values=key).to_numpy(float)
            info["groups"][name][key] = {
                "min": float(arr.min()),
                "max": float(arr.max()),
                "grid_mean": arr.mean(axis=0).tolist(),
            }
            ax = axes[j, i]
            vmax = density_max if i == 1 else error_max
            ax.pcolormesh(
                t, x, arr, shading="nearest", vmin=0, vmax=vmax or 1, cmap=cmap, rasterized=True
            )
            ax.set(xlim=(0, t[-1]), ylim=(x[0], x[-1]))
            if not j:
                ax.set_title(title)
            else:
                ax.set_xlabel("Time t")
            ax.tick_params(axis="y", left=False)
    return (
        fig,
        (
            "上排尾类，下排头类。从左至右为初始密度、各时刻条件密度、互学习与基线的逐网格得分函数平方误差。"
            "密度与误差分别使用统一色阶，网格统计不按概率加权；更高色值分别表示更高密度或更大误差。"
        ),
        info,
    )
