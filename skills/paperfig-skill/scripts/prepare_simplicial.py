"""Audit Simplicial SMOTE score tables, mean ranks and reported pairwise tests."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.simplicial import METHODS, PRINTED, conover
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://arxiv.org/pdf/2503.03418"
DIGEST = "1390b2e17e76ac18b7d204c51019df0bde93eaa7a48470247f1598bcf84c3556"
DATA = "https://raw.githubusercontent.com/av-savchenko/simplical-smote/ce709778fd9ab646e554f800de1a7556ba6fd9af/data/datasets.hdf5"
DATA_DIGEST = "0ac550b0a0330a15c28eec5021ade209db0a625a15cab213094ee66dd06a6f93"
PANELS = {
    ("KNN", "F1"): (2, 7),
    ("GB", "F1"): (3, 9),
    ("KNN", "MCC"): (5, 8),
    ("GB", "MCC"): (6, 10),
}


def printed_table(section: str, pairwise: bool) -> pd.DataFrame:
    """Verify method positions before mapping the abbreviated S-Safe. column."""
    lines = section.replace("S-Safe.", "S-Safelevel").replace("−", "-").splitlines()
    require(any(line.split() == METHODS for line in lines), "Unexpected method order")
    records = []
    for line in lines:
        tokens = line.split()
        if len(tokens) == 15 and all(re.fullmatch(r"-?\d+\.\d+", s) for s in tokens[1:]):
            records.append(tokens)
    data = pd.DataFrame(records, columns=["label", *METHODS]).set_index("label").astype(float)
    require(
        data.index.is_unique and np.isfinite(data.values).all(), "Duplicate row or invalid score"
    )
    if pairwise:
        require(
            data.index.tolist() == METHODS
            and np.array_equal(data.values, data.values.T)
            and np.all(np.diag(data) == 1)
            and ((data >= 0) & (data <= 1)).all().all(),
            "Expected a symmetric 14 × 14 probability matrix",
        )
    else:
        require(
            data.shape == (23, 14) and data.index[-2:].tolist() == ["mean", "rank"],
            "Incomplete score table",
        )
    return data


def inventory(page: str, hdf: Path | None) -> pd.DataFrame:
    """Compare task counts, without fitting any transformer or loading pickles."""
    rows = []
    for line in page.partition("Features Size Minor Major Ratio")[2].splitlines():
        fields = line.split()
        if len(fields) == 6 and all(s.isdigit() for s in fields[1:]):
            rows.append((fields[0], *map(int, fields[1:])))
    data = pd.DataFrame(
        rows, columns="dataset features samples minority majority ir_rounded".split()
    )
    require(
        len(data) == data.dataset.nunique() == 21
        and (data.minority + data.majority == data.samples).all(),
        "Incomplete Table 4 or inconsistent class totals",
    )
    if hdf is not None:
        raw = verified_bytes(hdf, DATA_DIGEST, max_bytes=32_000_000)
        try:
            import h5py
        except ImportError as exc:
            raise ValueError("Install h5py only for the optional HDF5 audit") from exc
        with h5py.File(BytesIO(raw), "r") as f:
            require(set(f) == set(data.dataset), "HDF5 datasets differ from Table 4")
            actual = []
            for name in data.dataset:
                n, features = f[name]["x"].shape
                y = f[name]["y"][:].reshape(-1)
                require(len(y) == n and set(np.unique(y)) == {-1, 1}, "Unexpected binary labels")
                actual.append((n, features, int((y == 1).sum()), int((y == -1).sum())))
        for key, values in zip(["samples", "features", "minority", "majority"], zip(*actual)):
            data["observed_" + key] = values
            data[key + "_match"] = data[key].eq(data["observed_" + key])
    return data


def compare(panel: tuple[str, str], values: pd.DataFrame, pvalues: pd.DataFrame) -> tuple:
    """Keep raw, Holm-adjusted and printed values in separate named columns."""
    clf, metric = panel
    y = values.iloc[:-2]
    require(
        ((y >= (-1 if metric == "MCC" else 0)) & (y <= 1)).all().all(), "Score outside metric range"
    )
    stats = conover(y)
    published = values.loc["rank"]
    ordered = published.sort_values(kind="stable").index.tolist()
    bounds = [y.rank(axis=1, ascending=False, method=rule).mean() for rule in ("min", "max")]
    tasks = []
    for m in METHODS:
        tasks.append(
            (
                clf,
                metric,
                m,
                values.at["mean", m],
                y[m].mean(),
                published[m],
                stats["ranks"][m],
                bounds[0][m],
                bounds[1][m],
            )
        )
    means = pd.DataFrame(
        tasks,
        columns="classifier metric method printed_mean recalculated_mean printed_rank recalculated_rank min_rank max_rank".split(),
    )
    means["compatible_rank"] = means.printed_rank.between(
        means.min_rank - 0.000050001, means.max_rank + 0.000050001
    )
    comparisons = []
    for pair in stats["pairs"]:
        a, b = pair["first"], pair["second"]
        x, z = sorted((ordered.index(a), ordered.index(b)))
        joined = any(lo <= x and z <= hi for _, lo, hi in PRINTED[panel])
        printed = pvalues.at[a, b]
        comparisons.append(
            (
                clf,
                metric,
                a,
                b,
                printed,
                pair["raw"],
                pair["holm"],
                joined,
                bool(printed == 0.05),
                bool(printed < 0.05 and joined),
            )
        )
    cases = pd.DataFrame(
        comparisons,
        columns="classifier metric first second printed_p recalculated_raw recalculated_holm printed_bar spans_threshold touches_under_threshold".split(),
    )
    scores = (
        y.rename_axis("dataset")
        .reset_index()
        .melt("dataset", var_name="method", value_name="value")
    )
    scores.insert(2, "metric", metric)
    ranks = pd.DataFrame(
        {
            "dataset": "published_rank:" + clf,
            "method": METHODS,
            "metric": metric,
            "value": published.to_numpy(),
        }
    )
    return scores, ranks, means, cases


def convert(pdf: Path, out: Path, data: Path | None = None) -> dict:
    """Produce distinct inputs for article geometry and analysis of rounded scores."""
    raw = verified_bytes(pdf, DIGEST)
    parts = {}
    for page in (7, 8, 12, 13, 14):
        for section in pdf_page(raw, page, "-raw").split("Table ")[1:]:
            number = int(section.partition(":")[0])
            require(number not in parts, "Duplicate appendix table")
            parts[number] = printed_table(section, number >= 7)
    tasks = inventory(pdf_page(raw, 9, "-raw"), data)
    tables = {"task_inventory": tasks}
    means, pairs = [], []
    for panel, (number, pnum) in PANELS.items():
        require(
            parts[number].index[:-2].tolist() == tasks.dataset.tolist(), "Unexpected dataset order"
        )
        scores, ranks, summary, tests = compare(panel, parts[number], parts[pnum])
        name = "_".join(panel).lower()
        tables[name + "_scores"] = scores
        tables[name + "_published"] = ranks
        means.append(summary)
        pairs.append(tests)
    a = tables["rank_check"] = pd.concat(means, ignore_index=True)
    b = tables["pair_check"] = pd.concat(pairs, ignore_index=True)
    meta = {
        "source": PDF,
        "sha256": DIGEST,
        "paper": "simplesmote",
        "mode": "*_published.csv: exact printed ranks and observed bars only; *_scores.csv: recomputation on displayed scores.",
        "scope": "No fold-level recovery. A displayed p=0.000 is rounded. The paper does not specify a correction for bar grouping.",
        "rank_matches": int((a.printed_rank - a.recalculated_rank).abs().le(0.000050001).sum()),
        "rank_in_possible_range": int(a.compatible_rank.sum()),
        "joined_below_005": int(b.touches_under_threshold.sum()),
        "boundary_printed_005": int(b.spans_threshold.sum()),
    }
    if data is not None:
        meta["hdf5"] = {
            "source": DATA,
            "sha256": DATA_DIGEST,
            "matching_tasks": int(tasks.filter(regex="_match$").all(axis=1).sum()),
        }
    return publish(out, tables, meta)


def main() -> None:
    """Validate the pinned PDF and optionally compare the coauthor's task file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hdf5", type=Path, help="Optional coauthor data/datasets.hdf5")
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.pdf, args.out, args.hdf5), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
