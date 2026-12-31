"""Discrete segmentation checks after Reinke et al., Nature Methods 2024."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from .data import require, validate
from .panels import complete, integers, panels
from .style import Look, lighten


def masks(frame: pd.DataFrame, fields: list[str]) -> list[np.ndarray]:
    """Read a dense grid with integer zero-based row and column coordinates."""
    d = validate(frame, "row# col# " + " ".join(f + "#" for f in fields))
    for key in ("row", "col"):
        integers(d[key])
        require(
            2 <= d[key].nunique() <= 80 and d[key].max() == d[key].nunique() - 1,
            f"Expected 2-80 consecutive {key} indices from zero",
        )
    complete(d, "row col")
    require(d[fields].isin([0, 1]).all().all(), "Binary masks only")
    return [d.pivot(index="row", columns="col", values=f).to_numpy(bool) for f in fields]


def overlap(reference: np.ndarray, prediction: np.ndarray) -> dict:
    """Report pixel counts and overlap, preserving the undefined empty case."""
    require(
        reference.ndim == 2 and reference.shape == prediction.shape,
        "Expected two identically sized 2D masks",
    )
    require(reference.dtype == prediction.dtype == bool, "Pass boolean masks")
    ref = int(reference.sum())
    pred = int(prediction.sum())
    tp = int((reference & prediction).sum())
    return {
        "reference": ref,
        "prediction": pred,
        "tp": tp,
        "fn": ref - tp,
        "fp": pred - tp,
        "dice": 2 * tp / (ref + pred) if ref + pred else None,
        "iou": tp / (ref + pred - tp) if ref + pred else None,
    }


def surface_distances(reference: np.ndarray, prediction: np.ndarray) -> dict:
    """Compare directed four-connected surface pixels at isotropic unit spacing."""
    overlap(reference, prediction)
    require(reference.any() and prediction.any(), "Hausdorff distance requires two nonempty masks")
    a, b = [
        np.argwhere(x & ~ndimage.binary_erosion(x, border_value=0)) for x in (reference, prediction)
    ]
    forward, backward = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
    q = [float(np.quantile(d, 0.95, method="linear")) for d in (forward, backward)]
    return {
        "hd": float(max(forward.max(), backward.max())),
        "hd95": max(q),
        "directed_p95": q,
        "pooled_p95": float(np.quantile(np.r_[forward, backward], 0.95, method="linear")),
        "boundary_sizes": [len(a), len(b)],
        "unit": "px",
    }


def _segments(x: np.ndarray) -> list:
    """Trace only cell boundaries that separate foreground from background."""
    sides = np.diff(np.pad(x.astype(int), ((0, 0), (1, 1))), axis=1)
    tops = np.diff(np.pad(x.astype(int), ((1, 1), (0, 0))), axis=0)
    return [((c, r), (c, r + 1)) for r, c in np.argwhere(sides)] + [
        ((c, r), (c + 1, r)) for r, c in np.argwhere(tops)
    ]


def diagram(
    ax: plt.Axes,
    mask: np.ndarray,
    color: str,
    look: Look,
    *,
    reference: np.ndarray | None = None,
    title: str = "",
) -> None:
    """Use vector cell faces and an exact outline rather than interpolated contours."""
    rows, cols = mask.shape
    ax.set(xlim=(0, cols), ylim=(rows, 0))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    pixels = [((c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)) for r, c in np.argwhere(mask)]
    ax.add_collection(PolyCollection(pixels, facecolors=color, edgecolors="none"))
    lines = [((0, y), (cols, y)) for y in range(rows + 1)] + [
        ((x, 0), (x, rows)) for x in range(cols + 1)
    ]
    ax.add_collection(
        LineCollection(
            lines,
            colors=lighten(look.spec["ink"], 0.63),
            linewidths=min(0.48, 9 / max(rows, cols)),
            alpha=0.68,
            clip_on=False,
        )
    )
    if reference is not None:
        ax.add_collection(
            LineCollection(
                _segments(reference),
                colors=look.color(0),
                linewidths=look.spec["line_width"] * 0.83,
                clip_on=False,
            )
        )
    if title:
        ax.text(0.5, 1.095, title, transform=ax.transAxes, ha="center", va="bottom")
        ax.plot(
            [0.22, 0.78],
            [1.053, 1.053],
            color=color,
            transform=ax.transAxes,
            lw=look.spec["line_width"] * 1.5,
            clip_on=False,
        )


def _hits(reference: np.ndarray, pred: np.ndarray) -> tuple[int, int]:
    """Count unique intersected reference components, not one-to-one detections."""
    labels, n = ndimage.label(reference)
    return int(np.unique(labels[pred & reference]).size), int(n)


def plot_overlap(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Compare the same two predictions by area, missed objects, or object scale."""
    sized = kind == "mask_size"
    detect = kind == "mask_hits"
    if sized:
        frame = validate(frame, "size")
        require(set(frame["size"]) == {"large", "small"}, "Need large and small mask triplets")
        frames = [frame.loc[frame["size"] == name] for name in ["large", "small"]]
    else:
        frames = [frame]
    fig, axes = panels(3 * len(frames), 3, (2.15, 2.74 if detect else 2.55), look)
    info = []
    for i, d in enumerate(frames):
        ref_mask, *predictions = masks(d, ["reference", "first", "second"])
        require(ref_mask.any(), "Missing reference foreground")
        if sized:
            require(
                np.count_nonzero(predictions[0] != predictions[1]) == 1,
                "Compare predictions differing at exactly one pixel per size",
            )
        diagram(axes[3 * i], ref_mask, lighten(look.color(0), 0.21), look, title="Reference")
        if sized:
            axes[3 * i].text(
                -0.11,
                0.5,
                ["Large", "Small"][i],
                rotation=90,
                transform=axes[3 * i].transAxes,
                ha="center",
                va="center",
            )
        pair = []
        for j, pred in enumerate(predictions, 1):
            ax = axes[3 * i + j]
            diagram(
                ax,
                pred,
                lighten(look.color(j), 0.18),
                look,
                reference=ref_mask,
                title=f"Prediction {j}",
            )
            values = overlap(ref_mask, pred)
            label = f"DSC = {values['dice']:.2f}"
            if detect:
                hit, total = _hits(ref_mask, pred)
                require(total >= 2, "At least two separate reference components required")
                values.update(hits=hit, objects=total)
                label = f"{hit} of {total} objects hit\n" + label
            ax.text(
                0.5, -0.066, label, transform=ax.transAxes, ha="center", va="top", linespacing=1.5
            )
            pair.append(values)
        info.append(pair)
    if sized:
        require(
            info[0][0]["reference"] > info[1][0]["reference"], "Large mask must have greater area"
        )
        note = "每行的两个预测只差一个像素；对照大小前景的 Dice 变化。不把网格面积视为独立病例数。"
    elif detect:
        note = (
            "深色轮廓为参考掩膜。按四连通分量计目标，有任一前景交集即记一次命中。"
            "这是本图的覆盖定义，不是按 IoU 阈值一一匹配的检测召回。"
        )
    else:
        note = "轮廓表示参考掩膜。Dice 只使用像素交并计数，不反映缺失像素位于边缘还是内部。"
    return fig, note, {"rows": info, "connectivity": 4 if detect else None}


def plot_surface(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Recompute Hausdorff distances for a flagged reference artifact."""
    ref_mask, pred, flag = masks(frame, ["reference", "prediction", "flag"])
    require(
        flag.sum() == 1 and (flag & ref_mask & ~pred).any(),
        "Mark exactly one reference-only pixel explicitly",
    )
    values = surface_distances(ref_mask, pred)
    fig, axes = panels(2, 2, (2.65, 2.68), look)
    diagram(axes[0], ref_mask, lighten(look.color(0), 0.19), look, title="Reference")
    diagram(
        axes[1], pred, lighten(look.color(1), 0.16), look, reference=ref_mask, title="Prediction"
    )
    row, col = np.argwhere(flag)[0]
    x, y = (col + 0.5) / flag.shape[1], 1 - (row + 0.5) / flag.shape[0]
    axes[0].annotate(
        "Flagged pixel",
        xy=(x, y),
        xycoords="axes fraction",
        xytext=(0.975 if x < 0.5 else 0.025, 0.86 if y > 0.5 else 0.14),
        textcoords="axes fraction",
        ha="right" if x < 0.5 else "left",
        va="center",
        fontsize="small",
        color=look.spec["ink"],
        bbox=dict(facecolor="white", alpha=0.88, pad=1.5, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=look.spec["ink"], lw=0.85),
    )
    axes[1].text(
        1.075,
        0.5,
        f"HD = {values['hd']:.2f} px\nHD95 = {values['hd95']:.2f} px",
        transform=axes[1].transAxes,
        ha="left",
        va="center",
        linespacing=1.65,
    )
    values["flag_row_col"] = [int(row), int(col)]
    return (
        fig,
        (
            "箭头为输入标记，并非自动判错。等距二维像素、四邻域内边界、欧氏距离；"
            "两个方向分别取线性插值第 95 百分位再取大者。合并距离的百分位另存，不等同于毫米。"
        ),
        values,
    )
