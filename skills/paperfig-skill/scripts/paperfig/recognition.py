"""Long-tailed recognition diagnostics using the paper's stated unit of analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .layout import log_ticks
from .data import require, unit, validate
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look, cell_text


def effective_number(n: np.ndarray, beta: float) -> np.ndarray:
    """Evaluate the finite geometric series accurately near beta=1."""
    require(0 < beta <= 1 and (n >= 1).all(), "Require positive class counts and 0 < beta <= 1")
    return n.astype(float) if beta == 1 else -np.expm1(n * np.log(beta)) / (1 - beta)


def plot_effective(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare counts and effective sample sizes on logarithmic ordinates."""
    data = validate(frame, "dataset class train_n#", "dataset class")
    integers(data.train_n, 1)
    groups = list(data.groupby("dataset", sort=False))
    fig, axes = panels(len(groups), 2, (4.72, 2.68), look)
    stats = {}
    for ax, (dataset, group) in zip(axes, groups):
        group = group.sort_values("train_n", ascending=False, kind="stable")
        n = group.train_n.to_numpy(float)
        size = len(n)
        require(size >= 2, "Expected at least two classes")
        stats[dataset] = {
            "class_order": group["class"].tolist(),
            "counts": n.tolist(),
            "effective": {},
        }
        ax.set(
            yscale="log",
            xlabel=f"{dataset} class index",
            ylabel="Effective number of samples",
            xlim=(0, size - 1),
        )
        log_ticks(ax.yaxis)
        ax.set_title(f"{dataset} (Imbalance Factor = {n[0] / n[-1]:g})", pad=3)
        ax.plot(n, **stroke(look, 0, "counts", marker=""), label="number of samples")
        for i, beta in enumerate((0.9999, 0.999, 0.99, 0.9), start=1):
            series = effective_number(n, beta)
            ax.plot(
                series,
                **stroke(look, i, str(beta), marker="", line="--"),
                label=f"effective number of samples ({beta})",
            )
            stats[dataset]["effective"][str(beta)] = series.tolist()
        if look.spec["grid"]:
            ax.grid(True, axis="y", which="both", linewidth=0.42)
        ax.margins(y=0.11)
        legend(ax, loc="upper right", fontsize="x-small")
    return (
        fig,
        "类别按训练频数递减排列。比较原始样本量和不同 β 对应的有效样本量，符号见图例，纵轴为对数尺度。",
        stats,
    )


def plot_norm(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Measure per-run L2 norms before averaging, not the norm of averaged weights."""
    d = validate(frame, "dataset optimizer run class train_n# component weight#")
    integers(d.train_n, 1)
    constant(d, "dataset class", "train_n")
    groups = list(d.groupby("dataset", sort=False))
    fig, axes = panels(len(groups), 2, (4.05, 2.75), look)
    info = {}
    for j, (ax, (dataset, block)) in enumerate(zip(axes, groups)):
        complete(block, "optimizer run class component")
        require(
            block.run.nunique() == 5 and set(block.optimizer) == {"Momentum", "Adam"},
            "Expect five runs for Momentum and Adam",
        )
        classes = (
            block.drop_duplicates("class")
            .sort_values("train_n", ascending=False, kind="stable")["class"]
            .tolist()
        )
        norms = np.sqrt(
            block.weight.pow(2).groupby([block.optimizer, block.run, block["class"]]).sum()
        ).unstack("class")
        info[dataset] = {"order": classes}
        ax.set_facecolor("#ebebf2" if look.spec["palette"] != "mono" else "#eeeeee")
        for edge in ax.spines.values():
            edge.set_visible(False)
        if look.spec["grid"]:
            ax.grid(color="white", linewidth=0.8)
        x = np.arange(len(classes))
        for i, name in enumerate(("Momentum", "Adam")):
            vals = norms.loc[name, classes].to_numpy()
            m, s = vals.mean(axis=0), vals.std(axis=0, ddof=1)
            spec = stroke(look, i, name, marker="")
            ax.plot(x, m, **spec, label=name)
            ax.fill_between(
                x, m - s, m + s, alpha=min(1.0, look.spec["band_alpha"] * 2), color=spec["color"]
            )
            info[dataset][name] = {"mean": m.tolist(), "sd": s.tolist()}
        ax.set(xlabel=f"Class y\n\n({chr(97 + j)}) {dataset}", ylabel="‖wᵧ‖₂")
        legend(ax, loc="upper center" if j == 0 else "upper right")
    return (
        fig,
        "类别按训练频数降序排列。先对每次运行的分类器权向量求二范数，曲线和阴影为五次运行的均值与一个样本标准差。",
        info,
    )


def plot_class_confusion(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Align observations across methods, then normalize true-class rows."""
    data = validate(frame, "method id truth prediction")
    complete(data, "id method")
    constant(data, "id", "truth")
    labels = ordered(data, "truth")
    require(
        set(data.prediction) <= set(labels) and 2 <= len(labels) <= 14,
        "Require 2–14 true classes and no unsupported prediction",
    )
    methods = ordered(data, "method")
    size = max(3.1, 0.288 * len(labels) + 0.94)
    fig, axes = panels(len(methods), 3, (size, size), look)
    info = {"labels": labels, "methods": {}}
    cmap = plt.get_cmap("Blues") if look.source_colors(kind) else look.heatmap()
    for j, (ax, method) in enumerate(zip(axes, methods)):
        d = data[data.method == method]
        counts = (
            pd.crosstab(d.truth, d.prediction)
            .reindex(index=labels, columns=labels, fill_value=0)
            .to_numpy()
        )
        proportions = counts / counts.sum(axis=1, keepdims=True)
        info["methods"][method] = {
            "counts": counts.tolist(),
            "row_proportions": proportions.tolist(),
        }
        image = ax.imshow(proportions, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for (r, c), v in np.ndenumerate(proportions):
            ax.text(
                c,
                r,
                f"{v:.2f}",
                color=cell_text(cmap(v)),
                ha="center",
                va="center",
                fontsize="x-small",
            )
        ax.set_title(method, pad=3)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize="x-small")
        ax.set_yticks(range(len(labels)), labels, fontsize="x-small")
        ax.set(xlabel=f"Predicted Label\n\n({chr(97 + j)})", ylabel="True Label")
        ax.tick_params(length=1.8, pad=1)
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.05)
        bar.ax.tick_params(labelsize="x-small", length=2, pad=1)
    return (
        fig,
        "同一批测试样本在不同方法下的混淆矩阵。行是真实类别，列是预测类别；按行归一化，各面板色阶统一为 0 至 1。",
        info,
    )


def plot_phase(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Overlay imbalanced training error and balanced test error for each method."""
    d = validate(frame, "method epoch# train_error# test_error#")
    complete(d, "method epoch")
    unit(d.train_error)
    unit(d.test_error)
    integers(d.epoch)
    require(d.epoch.nunique() >= 2, "Provide at least two epochs")
    fig, axes = panels(1, 1, (4.73, 3.63), look, True)
    ax = axes[0]
    handles = [Line2D([], [], lw=0, label="method")]
    stats = {}
    for i, (name, rows) in enumerate(d.groupby("method", sort=False)):
        block = rows.sort_values("epoch")
        color = stroke(look, i, name)["color"]
        marker = ("o", "s", "^", "D")[i % 4] if look.spec["palette"] == "mono" else ""
        for field, ls in (("test_error", "-"), ("train_error", "--")):
            ax.plot(
                block.epoch,
                block[field] * 100,
                color=color,
                ls=ls,
                marker=marker,
                markevery=max(1, len(block) // 10),
                ms=2.5,
                lw=look.spec["line_width"] * 0.83,
            )
        handles.append(Line2D([], [], label=name, color=color, marker=marker))
        stats[name] = {
            "last_epoch": float(block.epoch.iloc[-1]),
            "test_error": float(block.test_error.iloc[-1]),
            "train_error": float(block.train_error.iloc[-1]),
        }
    handles += [
        Line2D([], [], lw=0, label="phase"),
        Line2D([], [], color="#606060", label="test"),
        Line2D([], [], color="#606060", ls="--", label="train"),
    ]
    legend(ax, loc="upper right", handles=handles)
    ax.set(xlabel="epoch", ylabel="err (%)")
    return (
        fig,
        "虚线为不平衡训练集的分类错误率，实线为均衡测试集的分类错误率。横轴为训练轮次，不按测试曲线选择检查点。",
        stats,
    )


def plot_experts(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Count routed test samples, rather than averaging percentages over classes."""
    d = validate(frame, "id class train_n# capacity# used#")
    complete(d, "id capacity")
    constant(d, "id", "class")
    constant(d, "class", "train_n")
    integers(d.train_n, 1)
    integers(d.used, 1)
    require(
        set(d.capacity) == {3, 4} and (d.used <= d.capacity).all(),
        "Expected 3/4 experts and valid routing",
    )
    d["shot"] = np.select([d.train_n > 100, d.train_n > 20], ["Many", "Medium"], default="Few")
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.46))
    fig.subplots_adjust(hspace=0.05, wspace=0.04, bottom=0.125, top=0.91, left=0.065, right=0.99)
    info = {}
    for row, cap in enumerate((3, 4)):
        for j, name in enumerate(("Many", "Medium", "Few")):
            ax = axes[row, j]
            block = d[(d.shot == name) & (d.capacity == cap)]
            require(len(block) > 0, "Missing shot group")
            counts = block.used.value_counts().reindex(range(1, cap + 1), fill_value=0)
            values = counts.to_numpy() / len(block)
            wedges, _, labels = ax.pie(
                values,
                startangle=90,
                colors=[look.color(v) for v in range(cap)],
                autopct=lambda p: f"{p:.1f}%" if p >= 3 else "",
                pctdistance=0.62,
                textprops={"fontsize": "small", "weight": "bold"},
                wedgeprops={"edgecolor": "white", "linewidth": 0.3},
            )
            for wedge, label in zip(wedges, labels):
                label.set_color(cell_text(wedge.get_facecolor()))
            if not row:
                ax.set_title(name, pad=0)
            if not j:
                ax.set_ylabel(f"# expert = {cap}")
            info[f"{cap} {name}"] = {
                "n": len(block),
                "counts": counts.tolist(),
                "fractions": values.tolist(),
            }
    fig.legend(
        handles=[
            Patch(fc=look.color(i), label=f"{i + 1} expert" + ("s" if i else "")) for i in range(4)
        ],
        ncol=4,
        loc="lower center",
        frameon=True,
        fancybox=False,
    )
    return (
        fig,
        "按训练频数划分 Many（>100）、Medium（21 至 100）、Few（≤20）。各扇区为该组测试样本实际调用相应专家数的比例。小于 3% 的扇区保留，数值见记录。",
        info,
    )
