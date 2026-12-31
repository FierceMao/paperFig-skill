"""Instance, image, area and matched-pair statistics in the LVIS analysis."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .data import require, validate
from .layout import log_ticks
from .panels import integers, panels, stroke
from .style import Look


def class_lists(series: pd.Series) -> list[list[str]]:
    """Decode positive class IDs for each image; repeated instances count once."""
    rows = []
    for value in series:
        try:
            labels = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Each image needs a JSON list of class IDs") from exc
        require(
            isinstance(labels, list)
            and all(type(z) in (str, int) and str(z).strip() for z in labels),
            "Use a JSON array of nonempty strings or integer IDs; [] for an empty image",
        )
        rows.append(sorted({str(z).strip() for z in labels}))
    return rows


def image_histogram(frame: pd.DataFrame) -> dict:
    """Count the number of distinct visible categories, including empty images."""
    d = validate(frame, "dataset image classes", "dataset image")
    require(d.dataset.nunique() <= 4, "Compare at most four datasets")
    result = {}
    for name, block in d.groupby("dataset", sort=False):
        counts = np.array([len(v) for v in class_lists(block.classes)], int)
        x, n = np.unique(counts, return_counts=True)
        result[name] = {
            "images": len(counts),
            "empty": int((counts == 0).sum()),
            "mean": float(counts.mean()),
            "classes": x.tolist(),
            "counts": n.tolist(),
            "percent": (n * 100 / len(counts)).tolist(),
        }
    return result


def size_histogram(frame: pd.DataFrame) -> dict:
    """Compute a linear relative scale, then a population mass per 0.01-wide bin."""
    d = validate(frame, "dataset id mask_area# image_area#", "dataset id")
    require(d.dataset.nunique() <= 3, "Compare at most three datasets")
    require(
        (d.image_area > 0).all() and ((d.mask_area >= 0) & (d.mask_area <= d.image_area)).all(),
        "Expected 0 <= mask area <= positive image area",
    )
    edges = np.arange(101, dtype=float) / 100
    result = {}
    for name, block in d.groupby("dataset", sort=False):
        relative = np.sqrt(block.mask_area.to_numpy(float) / block.image_area.to_numpy(float))
        hist, _ = np.histogram(relative, bins=edges)
        result[name] = {
            "instances": len(block),
            "zero_area": int((relative == 0).sum()),
            "full_image": int((relative == 1).sum()),
            "median": float(np.median(relative)),
            "edges": edges.tolist(),
            "counts": hist.tolist(),
            "percent": (100 * hist / len(block)).tolist(),
        }
    return result


def plot_inventory(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use log percentages; never convert a missing or empty bin into a small count."""
    scale = kind == "mask_scale"
    stats = size_histogram(frame) if scale else image_histogram(frame)
    fig, ax = plt.subplots(figsize=(5.05, 2.76), layout="constrained")
    for i, (name, record) in enumerate(stats.items()):
        if scale:
            edges = np.array(record["edges"])
            x = (edges[:-1] + edges[1:]) / 2
            y = np.array(record["percent"])
        else:
            x = np.array(record["classes"])
            y = np.array(record["percent"])
            gaps = np.flatnonzero(np.diff(x) > 1) + 1
            x = np.insert(x, gaps, x[gaps] - 1)
            y = np.insert(y, gaps, 0)
        # Isolated positive bins must remain visible even when both neighbors are empty.
        present = y > 0
        singles = present & ~np.r_[False, present[:-1]] & ~np.r_[present[1:], False]
        style = stroke(look, i, name, marker="")
        ax.plot(x, np.where(present, y, np.nan), label=name, **style)
        ax.scatter(x[singles], y[singles], s=6, color=style["color"], zorder=3)
    ax.set_yscale("log")
    log_ticks(ax.yaxis)
    if scale:
        ax.set_xlim(0, 1)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.set(
        xlabel="Relative segmentation mask size" if scale else "Number of categories per image",
        ylabel="Percent of instances" if scale else "Percent of images",
    )
    if look.spec["grid"]:
        ax.grid(ls=":", alpha=0.85)
    ax.legend(loc="best", fontsize=7.7)
    if scale:
        note = (
            "相对大小为实例掩膜面积除以图像面积后开平方。每 0.01 一箱，末箱含 1。"
            "纵轴为该箱实例百分比，对数轴不连接空箱。不是目标框面积，也不按类别平均。"
        )
        zeros = sum(v["zero_area"] for v in stats.values())
        if zeros:
            note += f"共 {zeros} 条零面积标注保留在首箱，已在审计中按数据集列出，须检查标注。"
    else:
        note = (
            "横轴为每张图标注的不同类别数，同类多个实例只计一次。纵轴为该类数对应的图像百分比，"
            "分母含空标注图像。对数轴不显示零频箱。未标注不能直接解释为真实不存在。"
        )
    return fig, note, stats


def instance_ranks(frame: pd.DataFrame) -> dict:
    """Count only observed classes in the rank curve; keep zeros in the audit."""
    d = validate(frame, "class instances# shared#", "class")
    integers(d.instances)
    require(d.shared.isin([0, 1]).all(), "shared must be 0 or 1")
    order = d.sort_values(["instances", "class"], ascending=[False, True])
    seen = order[order.instances > 0]
    require(len(seen) > 0, "All classes have zero instances")
    return {
        "class": seen["class"].tolist(),
        "counts": seen.instances.tolist(),
        "shared": seen.shared.tolist(),
        "median": float(seen.instances.median()),
        "total": int(seen.instances.sum()),
        "observed": len(seen),
        "unobserved": order[order.instances == 0]["class"].tolist(),
    }


def plot_instance_ranks(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Draw the long tail with shared benchmark synsets as a separate overlay."""
    stats = instance_ranks(frame)
    fig, ax = plt.subplots(figsize=(5.15, 2.68), layout="constrained")
    x = np.arange(stats["observed"])
    y = np.asarray(stats["counts"])
    shared = np.asarray(stats["shared"], bool)
    ax.plot(x, y, **stroke(look, 0, "Observed", marker="o" if len(x) == 1 else ""))
    if shared.any():
        ax.scatter(
            x[shared],
            y[shared],
            s=10,
            color=look.spec["series"].get("Shared", {}).get("color", look.color(1)),
            edgecolor="none",
            zorder=4,
            label="Shared categories",
        )
        ax.legend(loc="upper right", fontsize=7.6)
    ax.set_yscale("log")
    log_ticks(ax.yaxis)
    if look.spec["grid"]:
        ax.grid(which="both", ls=":", alpha=0.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.set(xlabel="Sorted category index", ylabel="Number of instances")
    note = (
        f"按实例数降序排列 {len(x)} 个出现过的类别，纵轴为对数，中位数 {stats['median']:g}。"
        f"其中 {int(shared.sum())} 个与参照词表对应。输入中 {len(stats['unobserved'])} 个零频类别未进入对数轴。"
        "类别对应必须由核实的语义映射确定，不能直接比较不同数据集的编号。"
    )
    return fig, note, stats


def agreement(frame: pd.DataFrame) -> dict:
    """Maximize summed IoU before discarding low matches, as in LVIS section 4.2."""
    d = validate(frame, "image class iou_matrix", "image class")
    ious, recognition = [], []
    for raw in d.iou_matrix:
        try:
            cells = json.loads(raw)
            require(
                isinstance(cells, list)
                and all(
                    isinstance(r, list) and all(type(x) in (int, float) for x in r) for r in cells
                ),
                "Invalid IoU matrix",
            )
            matrix = np.asarray(cells, dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "Use a rectangular JSON IoU matrix for each doubly positive pair"
            ) from exc
        require(
            matrix.ndim == 2
            and min(matrix.shape) > 0
            and np.isfinite(matrix).all()
            and (matrix >= 0).all()
            and (matrix <= 1).all(),
            "Both annotators need instances and every pair needs a valid IoU",
        )
        a, b = linear_sum_assignment(matrix, maximize=True)
        selected = matrix[a, b]
        valid = selected[selected >= 0.5]
        ious.extend(valid.tolist())
        recognition.append(2 * len(valid) / sum(matrix.shape))
    require(ious, "No matches at IoU >= 0.5; the quality curve is undefined")
    return {
        "images": d.image.nunique(),
        "pairs": len(recognition),
        "matches": len(ious),
        "mean_iou": float(np.mean(ious)),
        "mean_f1": float(np.mean(recognition)),
        "sorted_iou": sorted(ious),
        "sorted_f1": sorted(recognition),
    }


def plot_agreement(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot the sorted values against cumulative mass, not a mean over categories."""
    stats = agreement(frame)
    fig, axes = panels(2, 2, (3.66, 2.38), look, True)
    for i, (ax, key) in enumerate(zip(axes, ["sorted_iou", "sorted_f1"])):
        values = stats[key]
        x = 100 * np.arange(1, len(values) + 1) / len(values)
        ax.step(np.r_[0, x], [values[0], *values], where="pre", color=look.color(0))
        ax.set(
            xlim=(-1, 101),
            ylim=(0.48 if i == 0 else -0.02, 1.025),
            xlabel="Percent of instances" if i == 0 else "Percent of image-category pairs",
            ylabel="Mask quality (IoU)" if i == 0 else "Recognition quality (F1)",
        )
        ax.spines[["top", "right"]].set_visible(False)
    return (
        fig,
        (
            f"同一图像与类别内，按掩膜 IoU 总和最大做一对一匹配，再剔除低于 0.5 的配对。"
            f"左为 {stats['matches']} 个保留配对的 IoU；右为 {stats['pairs']} 个双侧正标注图像与类别组合的 F1，"
            "即匹配数的两倍除以两次标注实例数之和。横轴是累计百分比，右图保留全部失配组合。"
        ),
        stats,
    )
