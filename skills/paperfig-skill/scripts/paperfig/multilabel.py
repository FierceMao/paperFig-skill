"""Conditional co-occurrence, class-aware sampling and probability diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.sparse import csc_matrix

from .data import require, unit, validate
from .layout import log_ticks
from .panels import complete, constant, integers, legend, ordered, panels, stroke
from .style import Look, cell_text


def _incidence(block: pd.DataFrame) -> tuple[csc_matrix, list, np.ndarray]:
    """Build a sparse document by label table in stable training-frequency order."""
    require(
        not block.duplicated(["id", "label"]).any(), "One record per positive label per instance"
    )
    frequency = (
        block.groupby("label", sort=False).size().sort_values(ascending=False, kind="stable")
    )
    labels = list(frequency.index)
    counts = frequency.to_numpy(float)
    require(len(counts) >= 2, "Need at least two positive labels")
    rows, instances = pd.factorize(block.id, sort=False)
    cols = pd.Index(labels).get_indexer(block.label)
    matrix = csc_matrix((np.ones(len(block)), (rows, cols)), shape=(len(instances), len(labels)))
    return matrix, labels, counts


def cooccurrence(block: pd.DataFrame) -> dict:
    """Condition each row on a present label; rows need not sum to one."""
    matrix, labels, counts = _incidence(block)
    require(len(counts) <= 500, "Use at most 500 positive labels for label_sampling")
    probability = (matrix.T @ matrix).toarray() / counts[:, None]
    # First draw a class uniformly, then choose a row containing it uniformly.
    exposure = (matrix @ (1 / counts)) / len(counts)
    expected = matrix.T @ exposure * matrix.shape[0]
    variance = []
    for start, stop in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        within = exposure[matrix.indices[start:stop]]
        variance.append(float(np.var(within / within.mean(), ddof=0)))
    return {
        "labels": labels,
        "instances_with_labels": matrix.shape[0],
        "frequency": counts.astype(int).tolist(),
        "probability": probability.tolist(),
        "expected_occurrences": expected.tolist(),
        "variance": variance,
    }


def text_matrix(
    block: pd.DataFrame, encoding: str, max_cells: int = 500
) -> tuple[np.ndarray, dict]:
    """Apply the paper's color transform to each pair before optional display pooling."""
    require(encoding in {"linear", "log_root4"}, "Use linear or log_root4 encoding")
    require(2 <= max_cells <= 500, "Use 2 to 500 display bins per axis")
    matrix, labels, counts = _incidence(block)
    size = len(labels)
    exponent = 0.25 if encoding == "log_root4" else 1.0
    stats = {
        "labels": labels,
        "frequency": counts.astype(int).tolist(),
        "instances_with_labels": matrix.shape[0],
        "encoding": encoding,
        "color_power": exponent,
        "frequency_scale": "log" if encoding == "log_root4" else "linear",
    }
    if size <= max_cells:
        probability = (matrix.T @ matrix).toarray() / counts[:, None]
        stats["probability"] = probability.tolist()
        return probability**exponent, stats

    # Large vocabularies: keep only a sparse strip of pairs and two display grids.
    bins = np.arange(size, dtype=np.int64) * max_cells // size
    widths = np.bincount(bins)
    areas = np.outer(widths, widths)
    colors = np.zeros(areas.shape)
    raw = np.zeros_like(colors)
    documents = matrix.tocsr()
    for start in range(0, size, 32):
        pairs = (matrix[:, start : start + 32].T @ documents).tocoo()
        rows = pairs.row + start
        values = pairs.data / counts[rows]
        cells = (bins[rows], bins[pairs.col])
        np.add.at(raw, cells, values)
        np.add.at(colors, cells, values**exponent)
    # The denominator also counts pairs absent from the sparse product.
    colors /= areas
    stats["bin_edges"] = [0, *widths.cumsum().tolist()]
    stats["block_mean_probability"] = (raw / areas).tolist()
    stats["block_mean_color"] = colors.tolist()
    return colors, stats


def plot_cooccurrence(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render Wu et al. or Huang et al., whose marginal panels are different."""
    d = validate(frame, "dataset id label", "dataset id label")
    sampling = kind == "label_sampling"
    if sampling:
        require("encoding" not in d, "encoding is only for text_cooccurrence")
    elif "encoding" in d:
        d = validate(d, "encoding")
        constant(d, "dataset", "encoding")
    else:
        d["encoding"] = "linear"
    groups = list(d.groupby("dataset", sort=False))
    require(1 <= len(groups) <= 3, "Use 1–3 datasets")
    fig = plt.figure(figsize=(4.25 * len(groups), 4.77 if sampling else 5.77), layout="constrained")
    layout = fig.add_gridspec(1, len(groups))
    info = {}
    notes = []
    for j, (name, block) in enumerate(groups):
        if sampling:
            stats = cooccurrence(block)
            colors = stats["probability"]
        else:
            colors, stats = text_matrix(block, block.encoding.iloc[0])
            transform = (
                "频数取对数轴，颜色为条件概率的四次方根"
                if stats["encoding"] == "log_root4"
                else "线性频数轴，颜色为原始条件概率"
            )
            if "bin_edges" in stats:
                transform += (
                    "；超过 500 个标签，按相邻排序区间对变换后的颜色值等权平均，包含零共现对"
                )
            notes.append(f"{name}：{transform}。")
        info[name] = stats
        x = np.arange(len(stats["labels"]))
        grid = layout[0, j].subgridspec(
            2,
            2,
            height_ratios=[3.3, 1.19] if sampling else [1.53, 3.1],
            width_ratios=[1, 0.046],
        )
        b = fig.add_subplot(grid[int(sampling), 0])
        a = fig.add_subplot(grid[int(not sampling), 0])
        color_axis = fig.add_subplot(grid[int(not sampling), 1])
        if look.source_colors(kind):
            cmap = plt.get_cmap("magma" if sampling else "YlGnBu")
        else:
            cmap = look.heatmap()
        limit = len(x) - 0.5
        if "bin_edges" in stats:
            edges = np.asarray(stats["bin_edges"]) - 0.5
            image = a.pcolormesh(
                edges,
                edges,
                colors,
                rasterized=True,
                cmap=cmap,
                vmin=0,
                vmax=1,
                shading="flat",
            )
            a.set(xlim=(-0.5, limit), ylim=(limit, -0.5))
        else:
            image = a.imshow(
                colors,
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="auto",
                extent=(-0.5, limit, limit, -0.5),
            )
        fig.colorbar(image, cax=color_axis)
        for axis in (a.xaxis, a.yaxis, b.xaxis):
            axis.set_major_locator(MaxNLocator(nbins=14, integer=True))
        for ax in (a, b):
            ax.tick_params(length=2, pad=1, labelsize="x-small")
        b.set_xlim(-0.5, len(x) - 0.5)
        if sampling:
            a.set_title("conditional probability heat map", pad=3)
            b.bar(x, stats["expected_occurrences"], color=look.color(0), width=0.82)
            b.set(xlabel="sorted class index", ylabel="re-sampled number")
            twin = b.twinx()
            twin.spines["right"].set_visible(True)
            twin.plot(x, stats["variance"], color=look.color(1), linestyle="--", lw=0.93)
            twin.set_ylabel("variance")
            twin.set_ylim(bottom=0)
        else:
            a.set(xlabel="Sorted Label Index", ylabel="Sorted Label Index")
            b.plot(x, stats["frequency"], color=look.color(0), lw=1.1)
            b.set(xlabel="Sorted Label Index", ylabel="Number of Articles")
            if stats["frequency_scale"] == "log":
                b.set_yscale("log")
                log_ticks(b.yaxis)
            else:
                b.set_ylim(bottom=0)
        if len(groups) > 1:
            (a if sampling else b).set_title(name)
    note = (
        "标签按原始出现频次降序排列。矩阵第 j 行第 i 列表示出现标签 j 时同时出现标签 i 的条件概率。"
    )
    note += (
        "下方柱为按类均匀采样后的期望标签出现数，虚线为类内期望抽取次数归一至均值 1 后的总体方差。"
        if sampling
        else "上图为各正标签的文档频次；多标签共现使行和可能超过 1。" + "".join(notes)
    )
    return fig, note, info


def plot_pseudo(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Average soft predictions within true classes, not argmax predictions."""
    d = validate(frame, "stage id truth label probability#")
    complete(d, "stage id label")
    constant(d, "id", "truth")
    unit(d.probability)
    require(
        np.allclose(d.groupby(["stage", "id"]).probability.sum(), 1, atol=1e-6, rtol=0),
        "Each pseudo-label vector must sum to one",
    )
    labels = ordered(d, "label")
    stages = ["Original", "Unpruned", "Pruned"]
    require(
        set(d.truth) == set(labels) and 2 <= len(labels) <= 14,
        "Need observations for every true class",
    )
    require(set(d.stage) == set(stages), "Use Original, Unpruned and Pruned as stage names")
    fig, axes = panels(len(stages), 3, (3.26, 3.51), look)
    cmap = plt.get_cmap("Greys") if look.source_colors(kind) else look.heatmap()
    info = {"order": labels, "true_class_axis": "columns", "matrices": {}}
    for j, (name, ax) in enumerate(zip(stages, axes)):
        matrix = (
            d[d.stage == name]
            .groupby(["label", "truth"])
            .probability.mean()
            .unstack()
            .loc[labels, labels]
            .to_numpy()
        )
        info["matrices"][name] = matrix.tolist()
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for (r, c), v in np.ndenumerate(matrix):
            ax.text(
                c,
                r,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize="x-small",
                color=cell_text(cmap(v)),
            )
        ax.set(xticks=[], yticks=[], xlabel=f"({chr(97 + j)}) {name}")
    fig.colorbar(im, ax=list(axes), fraction=0.022, pad=0.018, shrink=0.89)
    return (
        fig,
        (
            "按真实类别（列）对每个候选标签（行）的软伪标签概率取平均，依次展示原始、未剪枝校正和剪枝校正。"
            "每列和为 1，真值只用于事后评估。"
        ),
        info,
    )


def plot_confidence(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use positive and negative label entries, not mutually exclusive classes."""
    d = validate(frame, "method iteration# positives# negatives# sum_positive# sum_negative#")
    complete(d, "method iteration")
    for col in ["positives", "negatives"]:
        integers(d[col], 1)
    integers(d.iteration)
    d["pos"] = d.sum_positive / d.positives
    d["neg"] = 1 - d.sum_negative / d.negatives
    unit(d.pos)
    unit(d.neg)
    methods = ordered(d, "method")
    require(
        len(methods) == 3 and d.iteration.nunique() >= 2,
        "Use three training methods and multiple iterations",
    )
    fig, axes = panels(3, 3, (3.66, 2.39), look)
    stats = {}
    lower = min(0.5, d.pos.min(), d.neg.min())
    for ax, m in zip(axes, methods):
        block = d[d.method == m].sort_values("iteration")
        ax.set_title(m, pad=3)
        for i, (col, label) in enumerate(
            [("pos", "positive examples"), ("neg", "negative examples")]
        ):
            ax.plot(block.iteration, block[col], label=label, **stroke(look, i, label, marker=""))
        ax.set(xlabel="Iteration", ylabel="Mean confidence", ylim=(lower, 1.005))
        legend(ax, loc="lower right", fontsize="x-small")
        stats[m] = {
            "p_positive": block.pos.tolist(),
            "p_negative": block.neg.tolist(),
            "gap": (block.pos - block.neg).tolist(),
            "iteration": block.iteration.tolist(),
        }
    return (
        fig,
        "每个训练批次分别计算正标签位置的平均预测概率和负标签位置的平均互补概率；两条曲线均表示对相应真值的置信度。",
        stats,
    )


def plot_marginal(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Class probability mass under different training imbalance factors."""
    data = validate(frame, "factor# method class train_n# test_n# score_sum#")
    complete(data, "factor method class")
    integers(data.train_n, 1)
    integers(data.test_n, 1)
    constant(data, "factor class", "train_n")
    constant(data, "factor", "test_n")
    require(set(data.factor) == {10, 100, 200}, "Use imbalance factors 10, 100 and 200")
    data["mass"] = data.score_sum / data.test_n
    unit(data.mass)
    require(
        np.allclose(data.groupby(["factor", "method"]).mass.sum(), 1, rtol=0, atol=1e-6),
        "Class score sums must add to the number of test examples",
    )
    fig, axes = panels(3, 3, (3.35, 2.72), look)
    info = {}
    upper = data.mass.max() * 1.05
    for ax, factor in zip(axes, (10, 100, 200)):
        block = data[data.factor == factor]
        table = block.drop_duplicates("class").sort_values(
            "train_n", ascending=False, kind="stable"
        )
        labels = table["class"].tolist()
        require(
            np.isclose(table.train_n.max() / table.train_n.min(), factor, rtol=0.02),
            "Check training counts against the imbalance factor",
        )
        info[str(factor)] = {"labels": labels, "mass": {}}
        ax.set_facecolor("#eaeaf2" if look.spec["palette"] != "mono" else "#ededed")
        if look.spec["grid"]:
            ax.grid(color="white", lw=0.6)
        for t in ax.spines.values():
            t.set_visible(False)
        for i, name in enumerate(ordered(block, "method")):
            mass = block[block.method == name].set_index("class").loc[labels, "mass"].to_numpy()
            ax.plot(
                mass,
                label=name,
                **stroke(
                    look, i, name, marker=("s", "^", "o")[i % 3], line=("--", ":", "-")[i % 3]
                ),
                markevery=max(1, len(labels) // 18),
                ms=2.85,
            )
            info[str(factor)]["mass"][name] = mass.tolist()
        ax.set(xlabel=f"Imbalance Factor = {factor}", ylim=(0, upper))
    axes[0].legend(loc="upper left", fontsize="small")
    return (
        fig,
        "横轴为按训练频次降序排列的类别，纵轴为测试样本在每类上的预测概率之和除以测试样本数。",
        info,
    )
