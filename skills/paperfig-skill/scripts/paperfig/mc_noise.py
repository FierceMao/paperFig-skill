"""MC-CCR: measured label-noise curves and reported paired-test counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, unit, validate
from .panels import complete, integers, legend, ordered, panels, stroke
from .style import Look

METHODS = ("MC-CCR", "SMOTE-all", "S-SMOTE", "MDO", "SMOM", "SMOTE-IPF")
METRICS = ("AvAcc", "CBA", "mGM", "CEN")
CLASSIFIERS = ("C5.0", "MLP", "k-NN", "NB")
NOISE = (0, 5, 10, 15, 20, 25)


def from_confusion(matrix: np.ndarray) -> dict[str, float]:
    """Evaluate section 2.3, with true classes in rows and predictions in columns."""
    a = np.asarray(matrix, dtype=float)
    require(
        a.ndim == 2 and a.shape[0] == a.shape[1] and len(a) >= 3, "Need a square multiclass matrix"
    )
    require(np.isfinite(a).all() and (a >= 0).all() and (a == np.floor(a)).all(), "Invalid counts")
    rows, cols = a.sum(axis=1), a.sum(axis=0)
    require((rows > 0).all(), "Every true class needs support")
    recall = a.diagonal() / rows
    mass = rows + cols
    errors = np.where(np.eye(len(a), dtype=bool), 0.0, a)
    entropy = np.zeros(len(a))
    for counts in (errors, errors.T):
        p = counts / mass[:, None]
        entropy -= (p * np.log(np.where(p > 0, p, 1))).sum(axis=1) / np.log(2 * (len(a) - 1))
    gm = np.exp(np.log(recall).mean()) if np.all(recall > 0) else 0.0
    return {
        "AvAcc": float(recall.mean()),
        "CBA": float((a.diagonal() / np.maximum(rows, cols)).mean()),
        "mGM": float(gm),
        "CEN": float(np.average(entropy, weights=mass)),
    }


def _series(ax, table: pd.DataFrame, x: str, y: str, look: Look, scale: float) -> None:
    """Preserve the marker, line pattern and method order across every panel."""
    for i, label in enumerate(METHODS):
        g = table[table.method == label].sort_values(x)
        sty = stroke(
            look, i, label, marker=("s", "+", "^", "D", "v", "x")[i], line="--" if i % 2 else "-"
        )
        ax.plot(
            g[x],
            g[y] * scale,
            **sty,
            label=label,
            mfc="none",
            mew=0.83,
            lw=look.spec["line_width"] * 0.83,
            ms=look.spec["marker_size"] * 0.8,
        )
    ax.tick_params(length=2, pad=1.5, labelsize="x-small")
    ax.locator_params(axis="y", nbins=6)
    ax.set_xticks(sorted(table[x].unique()))
    ax.margins(x=0.042, y=0.075)


def plot_noise(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw comparable methods at all six training-label corruption rates."""
    if "classifier" in frame:
        require(frame.classifier.eq("C5.0").all(), "Figure 6 uses C5.0")
    data = validate(frame, "dataset method noise_pct# cba#")
    complete(data, "dataset method noise_pct")
    unit(data.cba)
    require(
        set(data.method) == set(METHODS) and set(data.noise_pct) == set(NOISE),
        "Need all six methods and 0, 5, 10, 15, 20, 25 percent noise",
    )
    names = ordered(data, "dataset")
    require(1 <= len(names) <= 20, "Use 1–20 benchmarks per page")
    fig, axes = panels(len(names), 4, (2.94, 2.32), look)
    info = {}
    for i, (ax, task) in enumerate(zip(axes, names)):
        sub = data[data.dataset == task]
        _series(ax, sub, "noise_pct", "cba", look, 100)
        ax.set_title(task, fontsize="small", pad=3)
        ax.set_xlabel("Class label noise level [%]", fontsize="small")
        ax.set_ylabel("CBA [%]", fontsize="small")
        if not i:
            legend(ax, loc="best", fontsize="xx-small")
        info[task] = sub.pivot(index="noise_pct", columns="method", values="cba").to_dict("list")
    return (
        fig,
        (
            "每格一个数据集，C5.0 分类器。噪声仅施加到训练标签，所选样本改为随机的其他类别。"
            "纵轴将 CBA 比例换算为百分数，子图范围独立；不从六个点推断退化函数的阶数。"
        ),
        {"noise_pct": list(NOISE), "cba": info},
    )


def plot_affected(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Keep averaged-only data separate from a complete per-noise design."""
    if "classifier" in frame:
        require(frame.classifier.eq("C5.0").all(), "Figure 8 uses C5.0")
    if "dataset" in frame:
        require(frame.dataset.astype(str).str.lower().eq("yeast").all(), "Figure 8 uses Yeast")
    d = validate(frame, "method metric affected# noise_pct value#")
    integers(d.affected, 1)
    require(
        set(d.method) == set(METHODS) and set(d.metric) == set(METRICS), "Missing metric or sampler"
    )
    require(set(d.affected) == set(range(1, 11)), "Expected 1–10 affected Yeast classes")
    unit(d.value)
    published = set(d.noise_pct) == {"mean_5_25"}
    if not published:
        d = validate(d, "noise_pct#")
        require(set(d.noise_pct) == set(NOISE[1:]), "Use five positive rates or mean_5_25 only")
    complete(d, "method metric affected noise_pct")
    means = d.groupby(["method", "metric", "affected"], as_index=False).value.mean()
    fig, axes = panels(4, 4, (2.97, 2.7), look)
    info = {}
    for i, (ax, metric) in enumerate(zip(axes, METRICS)):
        block = means[means.metric == metric]
        _series(ax, block, "affected", "value", look, 1 if metric == "CEN" else 100)
        ax.set_ylabel(metric if metric == "CEN" else metric + " [%]", fontsize="small")
        ax.set_xlabel("No. of classes affected by label noise", fontsize="x-small")
        if not i:
            legend(ax, loc="best", fontsize="xx-small")
        info[metric] = block.pivot(index="affected", columns="method", values="value").to_dict(
            "list"
        )
    mode = (
        "仅输入已发布的五档均值，不反推单档分数。"
        if published
        else "对五个正噪声水平等权平均，不含零噪声。"
    )
    return (
        fig,
        "Yeast，C5.0，训练标签噪声从 5% 到 25%。"
        + mode
        + "前三项越高越好；CEN 为混淆熵，越低越好。",
        {"aggregated_input": published, "affected": list(range(1, 11)), "means": info},
    )


def plot_counts(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Display already adjudicated comparisons; never infer tests from mean scores."""
    d = validate(frame, "classifier metric baseline better# unresolved# worse#")
    complete(d, "classifier metric baseline")
    require(
        set(d.classifier) == set(CLASSIFIERS)
        and set(d.metric) == set(METRICS)
        and set(d.baseline) == set(METHODS[1:]),
        "Expected four classifiers, four metrics and five comparators",
    )
    cols = ["better", "unresolved", "worse"]
    for col in cols:
        integers(d[col])
    noisy = kind == "mc_noisy_counts"
    total = 100 if noisy else 20
    require(d[cols].sum(axis=1).eq(total).all(), f"Each comparison must sum to {total}")
    fig, axes = panels(16, 4, (3.06, 2.10), look)
    info = {}
    for index, ax in enumerate(axes):
        row, col = divmod(index, 4)
        clf, metric = CLASSIFIERS[row], METRICS[col]
        g = (
            d[(d.classifier == clf) & (d.metric == metric)]
            .set_index("baseline")
            .loc[list(METHODS[1:]), cols]
        )
        info.setdefault(clf, {})[metric] = g.astype(int).to_dict("index")
        start = np.zeros(len(g))
        for j, label in enumerate(cols):
            color = look.spec["series"].get(label, {}).get("color", look.color(j))
            hatch = ("/", "", "\\")[j] if look.spec["palette"] == "mono" else None
            ax.barh(
                np.arange(len(g)),
                g[label],
                left=start,
                height=1.0,
                color=color,
                edgecolor=look.spec["ink"],
                hatch=hatch,
                lw=0.52,
            )
            start += g[label].to_numpy()
        ax.set_yticks(range(len(g)), g.index)
        ax.set(xlim=(0, total), ylim=(len(g) - 0.5, -0.5))
        ax.set_xticks(np.arange(0, total + 1, 10 if noisy else 5))
        ax.set_title(f"[{metric}] MC-CCR vs.", fontsize="small", pad=3)
        ax.set_xlabel(
            "No. of dataset–noise pairs" if noisy else "No. of datasets", fontsize="x-small"
        )
        if col == 0:
            ax.set_ylabel(clf, fontsize="small", fontweight="bold")
        ax.tick_params(labelsize="x-small", length=2, pad=2)
        ax.tick_params(axis="y", length=0)
    unit_text = (
        "20 个任务各 5 个非零噪声条件，共 100 对，不能视为独立数据集。"
        if noisy
        else "20 个无加噪的任务。"
    )
    return (
        fig,
        (
            unit_text + "从左到右为 MC-CCR 显著较好、未检出差异和显著较差的计数。"
            "输入为已判定的比较次数；原文采用组合十折交叉验证 F 检验，水平 0.05。中段不表示等效。"
        ),
        {"total": total, "counts": info, "inference": "supplied outcomes only"},
    )
