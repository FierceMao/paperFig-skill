"""Audit-ready quantities for Fed-GraB; no training or hidden imputation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import require, validate
from .panels import complete, integers

PID = {
    "FedAvg": "FedAvg",
    "P1": "[1, 0, 0]",
    "P10": "[10, 0, 0]",
    "PD": "[10, 0, 0.1]",
    "PID": "[10, 0.01, 0.1]",
}
METHODS = {
    "grab_trace": ("Softmax", "Eqlv2-FL", "Ours"),
    "grab_clients": ("Eqlv2", "Ours"),
    "grab_pid": tuple(PID),
    "grab_scope": ("Local-SGB", "Global-SGB"),
    "grab_sweep": ("FedAvg", "FedNova", "Fed-GraB"),
}


def provenance(d: pd.DataFrame, *bases: str) -> tuple[str, str]:
    """Avoid mixing read-off coordinates with numerical observations."""
    basis = d.basis.iloc[0]
    allowed = bases or ("measured",)
    require(
        d.basis.nunique() == 1 and basis in (*allowed, "digitized"),
        "Inconsistent or unsupported basis",
    )
    note = "从发表图形读取的近似值，不是原始日志。 " if basis == "digitized" else ""
    return basis, note


def method_grid(d: pd.DataFrame, kind: str, x: str, *, sparse: bool = False) -> tuple:
    """Require the source design, and pair numeric grids when data are available."""
    labels = METHODS[kind]
    require(set(d.method) == set(labels), f"Expected {labels}")
    require(d.groupby("method")[x].nunique().min() >= 2, "Need at least two coordinates per series")
    if not sparse:
        complete(d, "method " + x)
    return labels


def gradient_logs(logs: pd.DataFrame, kind: str, *, ddof: int = 0) -> pd.DataFrame:
    """Accumulate class-specific weighted magnitudes per fixed client before averaging.

    Args:
        logs: Per-step increments, not already accumulated statistics. One class,
            split, run and layer; all methods observe the same client-step grid.
        kind: grab_trace, grab_clients or grab_pid.
        ddof: Across-client SD divisor correction (0 population, 1 sample).
    """
    require(kind in ("grab_trace", "grab_clients", "grab_pid"), "Not a gradient template")
    keys = "method client iteration"
    d = validate(logs, "method client iteration# positive# negative#", keys)
    for name in ("label", "seed", "run", "layer", "dataset", "split", "round", "fold"):
        if name in d:
            require(
                d[name].nunique(dropna=False) == 1 and d[name].notna().all(), f"Split by {name}"
            )
    if "split" in d:
        require(d.split.str.lower().eq("train").all(), "Training gradients only")
    integers(d.iteration)
    steps = np.sort(d.iteration.unique())
    require(
        len(steps) >= 2 and steps[0] in (0, 1) and np.all(np.diff(steps) == 1), "Missing increments"
    )
    require((d[["positive", "negative"]] >= 0).all().all(), "Supply nonnegative magnitudes")
    require(set(d.method) == set(METHODS[kind]), "Missing method or wrong method")
    complete(d, keys)
    d = d.sort_values(keys.split())
    d["step"] = d.positive.astype(float) - d.negative.astype(float)
    d["delta"] = d.groupby(["method", "client"]).step.cumsum()
    require(np.isfinite(d.delta).all(), "Non-finite cumulative difference")
    if kind != "grab_clients":
        require(d.client.nunique() == 1, "Use one specified trajectory")
        return d[["method", "iteration", "delta"]].assign(basis="measured")
    require(d.client.nunique() >= 2 and ddof in (0, 1), "Need multiple clients and ddof 0 or 1")
    groups = d.groupby(["method", "iteration"]).delta
    return (
        pd.DataFrame({"delta": groups.mean(), "sd": groups.std(ddof=ddof)})
        .reset_index()
        .assign(basis="sample" if ddof else "population")
    )


def prior_logs(logs: pd.DataFrame) -> pd.DataFrame:
    """Compare normalized classifier-row norms with fixed training proportions.

    Tail masks are provided explicitly; no k or threshold is learned from test labels.
    """
    d = validate(
        logs, "ratio# round# label norm# count# true_tail# predicted_tail#", "ratio round label"
    )
    for key in ("seed", "run", "layer", "dataset", "split", "fold", "method"):
        if key in d:
            require(d[key].notna().all() and d[key].nunique() == 1, f"Split by {key}")
    if "split" in d:
        require(d.split.str.lower().eq("train").all(), "Training priors only")
    require((d.ratio >= 1).all() and (d.norm >= 0).all(), "Check ratios and row norms")
    integers(d["round"])
    integers(d["count"])
    require(
        d[["true_tail", "predicted_tail"]].isin([0, 1]).all().all(), "Tail masks must be binary"
    )
    records = []
    for r, sub in d.groupby("ratio"):
        complete(sub, "round label")
        checks = sub.groupby("label")[["count", "true_tail"]].nunique()
        require((checks == 1).all().all(), "Changing true counts or tail membership")
        for t, part in sub.groupby("round"):
            true = part.true_tail.to_numpy(bool)
            predicted = part.predicted_tail.to_numpy(bool)
            counts = part["count"].to_numpy(float)
            weights = part.norm.to_numpy(float)
            require(0 < true.sum() < len(part), "Need both tail and non-tail labels")
            require(
                0 < weights.sum() < np.inf and 0 < counts.sum() < np.inf, "Zero or invalid mass"
            )
            distance = np.linalg.norm(weights / weights.sum() - counts / counts.sum())
            records.extend(
                [
                    (r, t, "distance", float(distance)),
                    (r, t, "recall", float(predicted[true].mean())),
                ]
            )
    return pd.DataFrame(records, columns=["ratio", "round", "metric", "value"]).assign(
        basis="probability"
    )
