"""Analytical region-size penalties and sharpening in Liu et al. (MedIA)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import require, unit, validate
from .panels import complete, legend, panels, stroke
from .style import Look


def penalties(q: np.ndarray, target: float) -> dict[str, np.ndarray]:
    """Return Fig. 2 terms, plus the full two-class L1 from Table 1.

    The first L1 is the foreground-only value (also the two-class mean).
    The unregularized KL is infinite at both endpoints for 0 < target < 1.
    """
    require(np.isfinite(target) and 0 < target < 1, "Expected an interior target")
    require(q.ndim == 1 and len(q) > 0 and ((q >= 0) & (q <= 1)).all(), "Expected proportions")
    absolute = np.abs(q - target)
    with np.errstate(divide="ignore"):
        kl = target * (np.log(target) - np.log(q)) + (1 - target) * (
            np.log1p(-target) - np.log1p(-q)
        )
    foreground = np.log(q + target)
    return {
        "L1": absolute,
        "KL": np.maximum(kl, 0.0),
        "DB1": foreground,
        "DB": foreground + np.log((1 - q) + (1 - target)),
        "L1_sum": 2 * absolute,
    }


def plot_penalties(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Plot the four binary curves without substituting a finite KL at 0 or 1."""
    d = validate(frame, "predicted# target#", "predicted").sort_values("predicted")
    unit(d.predicted)
    q = d.predicted.to_numpy(float)
    y = float(d.target.iloc[0])
    require(d.target.nunique() == 1, "Supply a single foreground target")
    require(
        len(q) >= 11 and q[0] == 0 and q[-1] == 1 and np.any(np.isclose(q, y, rtol=0, atol=1e-12)),
        "Cover [0,1] with at least eleven values including the target",
    )
    values = penalties(q, y)
    fig, (ax,) = panels(1, 1, (5.22, 3.21), look)
    ax.axvline(y, color=look.spec["muted"], linestyle="-.", lw=1.1)
    extrema = {}
    for i, name in enumerate(["L1", "KL", "DB1", "DB"]):
        v = values[name]
        good = np.isfinite(v)
        ax.plot(
            q[good],
            v[good],
            label=name,
            **stroke(look, i, name, marker="", line="-" if i < 2 else "--"),
        )
        extrema[name] = {
            "min": float(v[good].min()),
            "max_finite": float(v[good].max()),
            "min_at": float(q[np.argmin(v)]),
        }
    # The published window highlights the finite interior. Report clipping
    # explicitly and expand downward for rarer targets instead of hiding DB1.
    lower = min(-2.5, float(values["DB1"].min()) - 0.12)
    top = max(2.5, float(np.max(values["L1"])) + 0.1)
    ax.set(
        xlim=(-0.05, 1.05),
        ylim=(lower, top),
        xticks=np.linspace(0, 1, 11),
        xlabel="Predicted foreground fraction",
        ylabel="Region-size term",
    )
    if look.spec["grid"]:
        ax.grid(True, linestyle="-.", lw=0.55)
    legend(ax, loc="lower right" if y <= 0.5 else "lower left")
    clipped = int(np.count_nonzero(np.isfinite(values["KL"]) & (values["KL"] > top)))
    return (
        fig,
        (
            f"竖线是真实前景比例 {y:g}。L1 按图 2 用前景绝对差，表 1 的二类求和为其两倍。"
            "KL 方向为真实到预测，端点为正无穷，不以有限值代替；"
            f"显示上限 {top:g}，另有 {clipped} 个有限 KL 采样点高于此限。"
            "DB1 是前景对数项，DB 为两类对数项之和，均不等于完整损失。"
        ),
        {
            "target": y,
            "extrema": extrema,
            "kl_infinite_at": [0, 1],
            "above_ylim": clipped,
            "L1_sum_scale": 2,
            "log_base": "e",
        },
    )


def plot_sharpening(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Use tau as a positive logit multiplier, not a calibration divisor."""
    d = validate(frame, "tau# gap#", "tau gap")
    complete(d, "tau gap")
    tau = sorted(d.tau.unique())
    require(2 <= len(tau) <= 6 and tau[0] > 0, "Use 2-6 strictly positive multipliers")
    q = np.sort(d.gap.unique().astype(float))
    require(
        len(q) >= 11 and q[0] < 0 < q[-1] and 0 in q, "Gap grid must contain zero and both signs"
    )
    require(max(abs(q[0]), abs(q[-1])) <= 1e6 and tau[-1] <= 1e6, "Excessive scaling")
    fig, (ax,) = panels(1, 1, (5.28, 2.67), look)
    slopes = []
    for i, t in enumerate(tau):
        p = expit(float(t) * q)
        label = f"τ = {t:g}"
        ax.plot(
            q, p, label=label, **stroke(look, i, label, marker="", line="--" if i == 0 else "-")
        )
        slopes.append(
            {
                "tau": float(t),
                "slope_at_zero": float(t) / 4,
                "p_low": float(p[0]),
                "p_high": float(p[-1]),
            }
        )
    ax.set(
        ylim=(-0.05, 1.05),
        yticks=np.arange(0, 1.01, 0.2),
        xlabel="Foreground minus background logit",
        ylabel="Foreground probability",
    )
    if look.spec["grid"]:
        ax.grid(True, linestyle="-.", lw=0.55)
    legend(ax, loc="upper left", ncol=2 if len(tau) > 4 else 1)
    return (
        fig,
        (
            "二分类时以 τ 乘前景与背景的 logit 差，再取 sigmoid。所有曲线在差值为零时给出 0.5。"
            "这是区域比例估计的锐化参数，与常见的除温度校准方向相反；曲线更陡不等于预测更准。"
        ),
        {"convention": "multiply", "curves": slopes},
    )
