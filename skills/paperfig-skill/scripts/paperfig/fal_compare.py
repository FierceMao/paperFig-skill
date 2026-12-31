"""Matched benchmark grids for figures 3, 5 and 6 of FairFAL."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import require
from .fal_panels import band_caption, curve_axes, draw_series
from .fal_statistics import curve_input, design
from .layout import legend
from .panels import complete, integers, ordered
from .style import Look

VARIABLES = {"fal_benchmark": "dataset", "fal_optimizer": "optimizer", "fal_population": "clients"}
SELECTORS = ("G", "L")
METHODS = (
    "Ours",
    "IFAL",
    "LoGo",
    "KAFAL",
    "ALFA-Mix",
    "GCNAL",
    "BADGE",
    "Coreset",
    "LC",
    "Margin",
    "Entropy",
    "Random",
)
MARKERS = "oDsx^P^sv+Do"
LINES = ("-", "-.", "--", ":", "-.", "--", "-.", "--", ":", "--", ":", "-.")


def method_pairs(raw: pd.DataFrame) -> dict:
    """Compare only registered paired selectors or single, selector-independent runs."""
    modes = {}
    for method in ordered(raw, "method"):
        require(
            len(method) <= 20 and not method.startswith(("G-", "L-")),
            "Use short unprefixed method names",
        )
        sub = raw[raw.method == method]
        values = set(sub.selector)
        require(values in ({"shared"}, set(SELECTORS)), "Use shared or both G and L")
        modes[method] = values == {"shared"}
    require(
        2 <= len(modes) <= 12 and not all(modes.values()),
        "Include at least one selector contrast and 2-12 methods",
    )
    return modes


def compare_curves(frame: pd.DataFrame, kind: str) -> tuple:
    """Require one fixed imbalance ratio, a matched two-level factor and full support."""
    axis = VARIABLES[kind]
    factors = "alpha rho " + axis + " method selector"
    d, avg, report = curve_input(frame, factors)
    settings = design(d, factorial=False)
    if axis == "clients":
        integers(d.clients, 2)
        levels = sorted(int(n) for n in d.clients.unique())
    else:
        levels = ordered(d, axis)
        require(max(map(len, levels)) <= 22, "Use short panel labels")
    require(
        len(levels) == (3 if axis == "dataset" else 2),
        "Incorrect number of levels for panel design",
    )
    modes = method_pairs(d)
    combinations = avg[["alpha", axis]].drop_duplicates()
    complete(combinations, "alpha " + axis)
    require(
        len(avg)
        == len(levels)
        * 2
        * sum(1 if shared else 2 for shared in modes.values())
        * d.fraction.nunique(),
        "A method, setting or selector is missing",
    )
    methods = sorted(modes, key=lambda k: METHODS.index(k) if k in METHODS else 100)
    report.update(
        axis=axis,
        levels=levels,
        methods=methods,
        shared=[m for m in methods if modes[m]],
        rho=settings[0][1],
        fractions=sorted(float(v) for v in d.fraction.unique()),
    )
    return avg, report, modes, [a for a, _ in settings]


def plot_fal_comparison(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Render two matched blocks; never double count the repeated common references."""
    data, report, modes, alphas = compare_curves(frame, kind)
    axis = report["axis"]
    levels = report["levels"]
    methods = report["methods"]
    primary = axis == "dataset"
    cols = 3 if primary else 2
    fig, axes = plt.subplots(
        4, cols, layout="constrained", figsize=(11.5 if primary else 9.25, 9.55)
    )
    x = 100 * np.array(report["fractions"])
    final = []
    prefix = "K = " if axis == "clients" else ""
    for i, ax in enumerate(axes.flat):
        r, c = divmod(i, cols)
        s = SELECTORS[r // 2]
        pos = r % 2
        val, a = (levels[c], alphas[pos]) if primary else (levels[pos], alphas[c])
        part = data[(data.alpha == a) & (data[axis] == val)]
        heading = f"({chr(i + 97)})  {s}  ·  {prefix}{val}  ·  α = {a:g}"
        for idx, method in enumerate(methods):
            selector = "shared" if modes[method] else s
            group = part[(part.method == method) & (part.selector == selector)]
            j = METHODS.index(method) if method in METHODS else idx
            marker = MARKERS[j] if look.spec["palette"] != "mono" else "os^DvP<>x*+h"[idx]
            draw_series(ax, group, method, j, look, marker, LINES[j], key=i == 0)
            if not modes[method] or s == "G":
                final.append(
                    {
                        "level": val,
                        "alpha": a,
                        "selector": selector,
                        "method": method,
                        "final_accuracy": float(
                            group.loc[group.fraction == group.fraction.max(), "accuracy"].item()
                        ),
                    }
                )
        curve_axes(ax, look, x, heading, "Test accuracy (%)" if c == 0 else "")
    legend(
        fig, look, ncol=min(6 if primary else 5, len(methods)), fontsize="small", columnspacing=1.25
    )
    report.update(endpoints=final)
    variable = {"dataset": "数据集", "optimizer": "联邦优化器", "clients": "客户端数"}[axis]
    return (
        fig,
        (
            f"固定名义失衡比 ρ = {report['rho']:g}，按{variable}和浓度 α 比较标注比例与测试准确率。"
            "上两行 G 与下两行 L 分别使用全局与本地查询器；共用方法在两个区块重复显示，审计只计一次。"
            "各面板纵轴独立。" + band_caption(report["band"])
        ),
        report,
    )
