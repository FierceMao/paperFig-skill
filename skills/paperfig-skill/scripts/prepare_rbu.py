"""Convert the published RBU logs into plot inputs without running upstream code."""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.neighborhood import CLASSIFIERS, COMBINED, METRICS, TYPES, fold_means, rank_fit
from paperfig.sampling_budget import rbu_summary
from source_inputs import pdf_page as _page
from source_inputs import publish
from source_inputs import verified_bytes as _read

COMMIT = "a2eb82d2fdb8eb205b829070a0ce3790220ddab6"
RESULTS = f"https://github.com/michalkoziarski/RBU/blob/{COMMIT}/results/results.csv"
RESULTS_DIGEST = "f2761fa006d64d9327bf5be72201d45b7b6c207ccd1e2c63fd1f66ce4e65ee7e"
PAPER = "https://arxiv.org/pdf/1906.00452"
PAPER_DIGEST = "0fb38ecf120fc428f4bb05d3c81b508b24cfa3aa2ae3478dea6e48bb30088300"
METHODS = (
    "RBU",
    "RUS",
    "AKNN",
    "CC",
    "CNN",
    "ENN",
    "IHT",
    "NCL",
    "NM",
    "OSS",
    "RENN",
    "TL",
    "ROS",
    "SMOTE",
    "Bord",
    "RBO",
    "SMOTE+TL",
    "SMOTE+ENN",
)


def trials(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split 9,600 preliminary rows from 21,600 final rows before reshaping."""
    data = pd.read_csv(io.BytesIO(_read(source, RESULTS_DIGEST, csv=True)))
    parameters = data.Parameters.map(ast.literal_eval)
    data["classifier"] = [p["classifier"] for p in parameters]
    scores = pd.DataFrame(data.Scores.map(ast.literal_eval).tolist())
    data = pd.concat([data, scores], axis=1).rename(
        columns={"Dataset": "dataset", "Algorithm": "method", "Fold": "fold"}
    )
    final = data[data.Description == "Final"].copy()
    preliminary = data[data.Description != "Final"].copy()
    require(
        len(final) == 21600
        and len(preliminary) == 9600
        and set(final.method) == set(METHODS)
        and set(preliminary.method) == {"RBU"},
        "Unexpected RBU study design",
    )
    require(not set(final.dataset).intersection(preliminary.dataset), "Study partitions overlap")
    preliminary["sweep"] = preliminary.Description.str.extract(r"\((\w+)\)")
    preliminary["setting"] = [parameters[idx][key][0] for idx, key in preliminary.sweep.items()]
    sweep = preliminary.melt(
        id_vars=["dataset", "classifier", "fold", "sweep", "setting"],
        value_vars=list(METRICS),
        var_name="metric",
        value_name="value",
    )
    final["order"] = final.method.map({name: i for i, name in enumerate(METHODS)})
    combined = final.sort_values("order", kind="stable").melt(
        id_vars=["dataset", "classifier", "method", "fold"],
        value_vars=list(COMBINED),
        var_name="metric",
        value_name="value",
    )
    require(len(rbu_summary(sweep)["datasets"]) == 20, "Wrong number of preliminary datasets")
    require(len(fold_means(combined, "RBU")) == 30 * 4 * 3, "Wrong number of final scores")
    return sweep, combined


def profiles(text: str, datasets: set[str]) -> pd.DataFrame:
    """Read the four published rounded percentages for the final cohort of Table 1."""
    rows = []
    for line in text.splitlines():
        cells = line.strip().rsplit(maxsplit=7)
        if len(cells) == 8:
            key = "_".join(cells[0].split())
            if key in datasets:
                rows.append([key, *map(float, cells[-4:])])
    table = pd.DataFrame(rows, columns=["dataset", *TYPES])
    require(
        len(table) == len(datasets) and set(table.dataset) == datasets,
        "Table 1: missing or repeated dataset. No profile was inferred.",
    )
    values = table.loc[:, list(TYPES)]
    require(
        values.ge(0).all().all()
        and values.le(100).all().all()
        and np.allclose(values.sum(axis=1), 100, rtol=0, atol=0.020001),
        "Table 1: invalid percentages",
    )
    return table


def table_three(text: str, results: pd.DataFrame) -> pd.DataFrame:
    """Check only the 48 Table 3 entries corresponding to the three Figure 6 metrics."""
    cells = []
    for line in text.splitlines():
        if re.fullmatch(
            r"(Precision|Recall|F-measure|AUC|G-mean)( [+-]\d[.]\d{4}){4}", line.strip()
        ):
            cells.append(line.split())
    require(
        [row[0] for row in cells] == list(METRICS) * len(CLASSIFIERS),
        "Table 3: missing or unexpected metric order",
    )
    ranks = fold_means(results, "RBU").rank(axis=1, ascending=False, method="average")["RBU"]
    by_dataset = results.drop_duplicates("dataset").set_index("dataset")
    report = []
    for i, classifier in enumerate(CLASSIFIERS):
        for metric in COMBINED:
            row = cells[i * len(METRICS) + METRICS.index(metric)]
            ar = ranks.xs((classifier, metric), level=("classifier", "metric"))
            for key, published in zip(TYPES, row[1:]):
                x = by_dataset.loc[ar.index, key].to_numpy()
                correlation = rank_fit(x, ar.to_numpy())["correlation"]
                require(correlation is not None, "Unexpected constant published panel")
                match = round(correlation, 4) == float(published)
                report.append([classifier, metric, key, published, correlation, match])
    return pd.DataFrame(
        report, columns=["classifier", "metric", "type", "published", "computed", "match"]
    )


def convert(source: Path, out: Path, pdf: Path | None = None) -> dict:
    """Publish exclusively validated tables and local provenance, never a source PDF."""
    require(not out.exists(), "Choose a new directory for the converted RBU tables")
    sweep, final = trials(source)
    tables = {"rbu_sweep": sweep, "nb_outcomes": final.loc[final.classifier == "NB"].copy()}
    report = {
        "source": RESULTS,
        "sha256_normalized_lf": RESULTS_DIGEST,
        "input_rows": 31200,
        "scope": "Published outer-fold scores. No retraining or model selection.",
        "type_ranks": "Not generated. Supply the checked paper PDF for Tables 1 and 3.",
    }
    if pdf is not None:
        payload = _read(pdf, PAPER_DIGEST)
        table = profiles(_page(payload, 8, "-layout"), set(final.dataset))
        study = final.merge(table, on="dataset", validate="many_to_one").assign(scope="published")
        comparison = table_three(_page(payload, 12, "-raw"), study)
        require(comparison.match.all(), "Table 3 disagreement; inspect the pinned data and parser")
        tables.update({"type_ranks": study, "table3": comparison})
        report.update(
            {
                "paper": PAPER,
                "pdf_sha256": PAPER_DIGEST,
                "type_ranks": "Published dataset descriptors: post-hoc use only.",
                "matching_coefficients": int(comparison.match.sum()),
            }
        )
    return publish(out, tables, report)


def main() -> None:
    """Convert local copies only, never downloading a file automatically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Pinned author results/results.csv")
    parser.add_argument("out", type=Path, help="A new output directory")
    parser.add_argument("--pdf", type=Path, help="Checked RBU paper for the Fig. 6 profile data")
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.results, args.out, args.pdf), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
