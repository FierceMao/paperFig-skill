"""Convert the two author RB-CCR result CSVs and optionally audit Table 5."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import pandas as pd

from paperfig.data import require
from paperfig.rb_scores import (
    CLASSIFIERS,
    METHODS,
    METRICS,
    average_ranks,
    checked,
    metric_errors,
)
from source_inputs import pdf_page, publish, verified_bytes

SOURCE = "https://github.com/michalkoziarski/RB-CCR/tree/198b79df02c4df1ce37ce0e2cad070a7c582990c/results"
DIGESTS = {
    "results_final.csv": "935aabf7b83ee0a510a98d6f582224cbd860655add188411702a663588789171",
    "results_preliminary_energy.csv": "4f13c09730d4cb05c87d704627a16d0cb1caa9315e7280101512364b0b2786b3",
}
PAPER = "https://arxiv.org/pdf/2105.04009"
PAPER_DIGEST = "2650f485b9b31ca27c81cd6ba005ac27e7dcf09388235f231b1e4b3eb78d9ef2"


def records(path: Path, setting: str) -> tuple[pd.DataFrame, dict]:
    """Preserve 'None', the binary64 scores and the order of the ten measurements."""
    raw = verified_bytes(path, DIGESTS[path.name], csv=True, max_bytes=20_000_000)
    data = pd.read_csv(BytesIO(raw), keep_default_na=False, float_precision="round_trip")
    data.columns = ["dataset", "fold", "classifier", setting, "metric", "value"]
    require(data.dataset.nunique() == 57, "Expected the 57 RB-CCR datasets")
    errors = metric_errors(data, setting)
    rows = len(data)
    if setting == "method":
        data["method"] = data.method.replace({"RB-CCR-CV": "RB-CCR"})
        require(
            set(data.method) == set(METHODS) | {"CCR", "RB-CCR-L", "RB-CCR-E", "RB-CCR-H"},
            "Unexpected set of RB-CCR variants",
        )
        data = data.loc[data.method.isin(METHODS)]
    return checked(data, setting), {"rows": rows, "max_absolute_metric_errors": errors}


def table_five(page: str, ranks: pd.DataFrame) -> pd.DataFrame:
    """Audit descriptive ranks, not the Shaffer post-hoc test or its signs."""
    lines = [s.strip() for s in page.splitlines() if s.strip()]
    require("Clf. Metric " + " ".join(METHODS) in lines, "Table 5 header not found")
    require([s for s in lines if s in CLASSIFIERS] == CLASSIFIERS, "Table 5 classifier order")
    cells = [s for s in lines if s.split()[0] in METRICS]
    require([s.split()[0] for s in cells] == METRICS * len(CLASSIFIERS), "Table 5 metric order")
    rows = []
    for line, (clf, metric) in zip(cells, ranks.index):
        row = re.findall(r"\b[1-7]\.\d\d\b", line)
        require(len(row) == 7, "Missing Table 5 value")
        for method, value in zip(METHODS, row):
            rows.append((clf, metric, method, float(value), ranks.at[(clf, metric), method]))
    result = pd.DataFrame(rows, columns="classifier metric method printed calculated".split())
    result["absolute_error"] = (result.printed - result.calculated).abs()
    result["rounding_compatible"] = result.absolute_error.le(0.005 + 1e-12)
    return result


def convert(folder: Path, out: Path, pdf: Path | None = None) -> dict:
    """Write paired scores only, separate from significance tests or fitted models."""
    tables = {}
    inputs = {}
    for name, setting, key in zip(DIGESTS, ["method", "energy"], ["rb_radar", "rb_energy"]):
        tables[key], inputs[name] = records(folder / name, setting)
        inputs[name]["sha256"] = DIGESTS[name]
    require(set(tables["rb_radar"].dataset) == set(tables["rb_energy"].dataset), "Dataset mismatch")
    report = {
        "paper": "rbccr",
        "source": SOURCE,
        "inputs": inputs,
        "scope": "Precomputed split scores, 5 x 2 CV. AUC computed on hard labels. No retraining or significance inference.",
        "ranking": "Table 5 / Figure 8: average the 10 splits in source order; keep None in ranks. Not Tables 6–8.",
    }
    if pdf is not None:
        raw = verified_bytes(pdf, PAPER_DIGEST)
        audit = table_five(pdf_page(raw, 15, "-raw"), average_ranks(tables["rb_radar"]))
        tables["table_five_check"] = audit
        report["table_five"] = {
            "source": PAPER,
            "sha256": PAPER_DIGEST,
            "compatible": int(audit.rounding_compatible.sum()),
            "max_absolute_error": float(audit.absolute_error.max()),
        }
    return publish(out, tables, report)


def main() -> None:
    """Validate local artifacts and write a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory with both unchanged result files")
    parser.add_argument("out", type=Path)
    parser.add_argument("--pdf", type=Path, help="Optional pinned author PDF for Table 5")
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.folder, args.out, args.pdf), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
