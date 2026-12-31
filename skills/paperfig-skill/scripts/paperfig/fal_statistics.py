"""Measurement units for federated active learning, following Zong and Huang."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import rankdata

from .data import require, unit, validate
from .panels import complete, integers

SUMMARY = {"digitized", "mean"}
GROUPS = ["Majority", "Intermediate", "Minority"]
SETTINGS = ["alpha", "rho"]


def design(data: pd.DataFrame, *, factorial: bool = True) -> list[tuple]:
    """Return the 2 x 2 or 2 x 1 grid in rho-major, then alpha order."""
    a = sorted(data.alpha.unique())
    r = sorted(data.rho.unique())
    require(len(a) == 2 and min(a) > 0, "Use two positive concentration parameters")
    require(
        len(r) == (2 if factorial else 1) and min(r) >= 1, "Check nominal majority/minority ratios"
    )
    return [(float(u), float(v)) for v in r for u in a]


def paired_gain(delta: np.ndarray) -> dict:
    """Exact signed-rank tails by sign flips, omitting zeros and averaging tied ranks.

    Inputs are local-minus-global AULCs in the original units. The null assumes
    independent, sign-symmetric differences. Never pick a tail after seeing the data.
    """
    require(
        delta.ndim == 1 and 1 <= len(delta) <= 200 and np.isfinite(delta).all(),
        "Use 1-200 paired AULCs",
    )
    d = np.round(delta, 10)
    pair_means = (d[:, None] + d[None, :]) / 2
    hl = float(np.median(pair_means[np.triu_indices(len(d))]))
    nonzero = d[d != 0]
    # Twice the average ranks are integers, even with repeated absolute differences.
    weights = np.rint(2 * rankdata(np.abs(nonzero))).astype(int)
    observed = int(weights[nonzero > 0].sum())
    mass = np.ones(1)
    for w in weights:
        up = np.zeros(len(mass) + w)
        up[: len(mass)] = mass / 2
        up[w:] += mass / 2
        mass = up
    less, greater = float(mass[: observed + 1].sum()), float(mass[observed:].sum())
    return {
        "n": len(d),
        "nonzero": len(nonzero),
        "positive_fraction": float(np.mean(d > 0)),
        "negative_fraction": float(np.mean(d < 0)),
        "hodges_lehmann": hl,
        "signed_rank_positive": observed / 2,
        "p_local_greater": greater,
        "p_global_greater": less,
        "p_two_sided": min(1.0, 2 * min(less, greater)),
    }


def curve_input(frame: pd.DataFrame, factors: str) -> tuple:
    """Separate observed seed rows, printed means and digitized bands."""
    keys = factors + " seed fraction"
    bounds = {"low", "high"} & set(frame.columns)
    require(not bounds or len(bounds) == 2, "Band requires both low and high")
    names = {"alpha", "rho", "clients"}
    fields = " ".join(s + ("#" if s in names else "") for s in factors.split())
    d = validate(
        frame, fields + " seed fraction# accuracy#" + (" low# high#" if bounds else ""), keys
    )
    unit(d.fraction)
    unit(d.accuracy)
    require(
        (d.fraction > 0).all() and 2 <= d.fraction.nunique() <= 24,
        "Need 2-24 distinct positive budgets",
    )
    summary = SUMMARY.intersection(d.seed.unique())
    require(not summary or d.seed.nunique() == 1, "Do not pool summary curves and seeds")
    require(d.seed.nunique() <= 200, "Use at most 200 paired seeds")
    require(
        not bounds or summary == {"digitized"}, "Only digitized rows take explicit band coordinates"
    )
    if bounds:
        require(((d.low <= d.accuracy) & (d.accuracy <= d.high)).all(), "Means outside band")
    by = factors.split() + ["fraction"]
    sizes = d.groupby(factors.split()).size()
    require(
        sizes.eq(d.seed.nunique() * d.fraction.nunique()).all(),
        "Incomplete matched seed or budget grid",
    )
    data = d.groupby(by, sort=False, as_index=False).agg(
        accuracy=("accuracy", "mean"), sd=("accuracy", "std")
    )
    mode = next(iter(summary)) if summary else "runs"
    if bounds:
        data = data.merge(d[by + ["low", "high"]], on=by, validate="one_to_one")
        band = "digitized"
    elif mode == "runs" and d.seed.nunique() > 1:
        data["low"] = data.accuracy - data.sd
        data["high"] = data.accuracy + data.sd
        band = "sample_sd"
    else:
        band = "none"
    metadata = {
        "mode": mode,
        "band": band,
        "observed_seeds": None if summary else int(d.seed.nunique()),
    }
    return d, data, metadata


def selector_curves(frame: pd.DataFrame) -> tuple:
    """Integrate on the recorded budget axis before any paired seed comparison."""
    factors = "alpha rho strategy selector"
    raw, summary, report = curve_input(frame, factors)
    panels = design(raw)
    require(set(raw.selector) == {"G", "L"}, "Expected G and L query selectors")
    require(set(raw.strategy) == {"Entropy", "Coreset"}, "Need both Entropy and Coreset")
    complete(raw, "alpha rho selector strategy seed fraction")
    pairs = []
    for (a, r, strategy), block in raw.groupby(["alpha", "rho", "strategy"], sort=True):
        table = block.pivot(
            index=["seed", "selector"], columns="fraction", values="accuracy"
        ).sort_index(axis=1)
        areas = pd.Series(
            trapezoid(table.to_numpy() * 100, x=100 * table.columns.to_numpy(), axis=1),
            index=table.index,
        ).unstack("selector")
        diff = areas["L"] - areas["G"]
        out = {
            "alpha": float(a),
            "rho": float(r),
            "strategy": strategy,
            "mean_local_minus_global": float(diff.mean()),
            "final_delta_pp": float(
                100
                * (
                    table.iloc[:, -1].unstack("selector").L
                    - table.iloc[:, -1].unstack("selector").G
                ).mean()
            ),
        }
        if report["mode"] == "runs":
            out["paired_seeds"] = diff.index.tolist()
            out["per_seed_delta"] = diff.tolist()
            if len(diff) > 1:
                out.update(paired_gain(diff.to_numpy()))
        pairs.append(out)
    if pairs and "p_two_sided" in pairs[0]:
        previous = 0.0
        for i, record in enumerate(sorted(pairs, key=lambda p: p["p_two_sided"])):
            previous = max(previous, min(1.0, (len(pairs) - i) * record["p_two_sided"]))
            record["p_holm_two_sided"] = previous
    report.update(
        pairs=pairs,
        unit="accuracy pp x labeled-data pp",
        contrast="L minus G",
        integration="trapezoids on observed budgets only",
    )
    return summary, panels, report


def acquisition_curves(frame: pd.DataFrame) -> tuple:
    """Accumulate counts within one seed and selector before taking seed means."""
    d = validate(
        frame,
        "alpha# rho# selector seed cycle# group basis value#",
        "alpha rho selector seed cycle group",
    )
    complete(d, "alpha rho selector seed cycle group")
    configs = design(d)
    require(
        set(d.selector) == {"G", "L"} and set(d.group) == set(GROUPS), "Missing selectors or groups"
    )
    require(
        2 <= d.cycle.nunique() <= 30
        and sorted(d.cycle.unique()) == list(range(1, d.cycle.nunique() + 1)),
        "Use complete consecutive cycles starting at 1",
    )
    keys = SETTINGS + ["selector", "seed"]
    d = d.sort_values(keys + ["cycle", "group"]).reset_index(drop=True)
    basis = set(d.basis)
    if basis == {"additions"}:
        require(not set(d.seed).intersection(SUMMARY), "Use seed IDs for additions")
        integers(d.value)
        require(d.groupby(keys + ["cycle"]).value.sum().gt(0).all(), "Empty acquisition batch")
        d["cumulative"] = d.groupby(keys + ["group"]).value.cumsum()
        den = d.groupby(keys + ["cycle"]).cumulative.transform("sum")
        require(
            pd.concat([d, den.rename("denominator")], axis=1)
            .groupby(SETTINGS + ["seed", "cycle"])
            .denominator.nunique()
            .eq(1)
            .all(),
            "Selectors must have equal cumulative labeling budgets",
        )
        d["share"] = d.cumulative / den
    else:
        require(
            basis == {"cumulative_share"} and set(d.seed) <= SUMMARY and d.seed.nunique() == 1,
            "Use additions by seed OR aggregate cumulative shares",
        )
        unit(d.value)
        require(
            np.allclose(d.groupby(keys + ["cycle"]).value.sum(), 1, atol=1e-6, rtol=0),
            "Shares must sum to one per selector and cycle",
        )
        d["share"] = d.value
    averages = d.groupby(SETTINGS + ["selector", "cycle", "group"], as_index=False).share.mean()
    records = []
    for (a, r), part in averages.groupby(SETTINGS):
        t = part.pivot(index="cycle", columns=["selector", "group"], values="share")
        table = part[part.cycle == part.cycle.max()]
        records.append(
            {
                "alpha": float(a),
                "rho": float(r),
                "first_cycle_max_gap_pp": float(
                    np.max(np.abs(t["G"].iloc[0] - t["L"].iloc[0])) * 100
                ),
                "final": {
                    s: {k: float(v) for k, v in zip(sub.group, sub.share)}
                    for s, sub in table.groupby("selector")
                },
            }
        )
    return (
        averages,
        configs,
        {
            "basis": d.basis.iloc[0],
            "panels": records,
            "observed_seeds": int(d.seed.nunique()) if basis == {"additions"} else None,
        },
    )
