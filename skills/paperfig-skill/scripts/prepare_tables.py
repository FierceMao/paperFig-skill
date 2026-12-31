"""Convert checked local PDFs into plot-ready CSVs without estimating unseen observations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import pandas as pd

from paperfig.data import require
from paperfig.sampling_budget import BUDGETS, SHARES, prior_summary
from paperfig.subpopulation import CHOICES, SHIFTS, improvement_summary, stage_summary
from source_inputs import pdf_page, publish, verified_bytes

PAPERS = {
    "rigor": (6, "153966cc6b9ccf4d19e20a71430e865aaa540858db605f8aa88e28c4e062b8bb"),
    "treeprior": (32, "81c7526bb07bc0159d1dcf452b021cf5f430c313dcf48bc075932c3fa978cc7c"),
    "subpop": (6, "e65e1f570ca0a7eea50ef74999e1553a0e211a79f718c0bf9dee1658116c370b"),
    "fedlc": (6, "0f1cd9ebb973350d8d6741f425f2a5f3916dc0d91e1d54bd92eb31e3710161ce"),
}
METHODS = ("ERM", "GroupDRO", "JTT", "Mixup", "ReWeight", "CBLoss", "BSoftmax", "DFR", "CRT")
PANELS = {
    "Waterbirds": "SC",
    "CelebA": "SC",
    "CivilComments": "AI",
    "MultiNLI": "AI",
    "MIMIC-CXR": "AI",
    "CXRMultisite": "CI",
    "MIMICNotes": "CI",
    "ImageNetBG": "AG",
    "Living17": "AG",
    "NICO++": "AG",
}
# Independently checked CSVs in canonical order, with UTF-8 and LF line endings.
CHECKS = {
    "pa_correlation": "e72599406e36e571b161ac789d6d09b7da9559652497dbe9bac22f1560c4097e",
    "budget_prior": "8f990c7f4104a819468b2e8e514fd8d1f3cd209619cf627bd1d6342c8a7289f7",
    "client_counts": "6dfe0c66737fabf905574225d7b6d3a7cef6a653fc5648297ee43469804522cf",
    "worst_gain": "d2252296ce3f8f2505bf7a40ba674b2b539b2a8d7460e4d5b23d6064e817ed16",
    "stage_balance": "947aea06c5360e1a869e1260b328e5b471aa265e46e39b3f9a8d2551c32046ac",
}


def adult_table(text: str) -> pd.DataFrame:
    """Read Table B1a in its original order, excluding adjacent datasets."""
    lines = [s.split() for s in text.splitlines() if s.strip()]
    starts = [idx for idx, words in enumerate(lines) if words[0] == "ADULT"]
    require(len(starts) == 1, "Expected exactly one Adult block")
    start = starts[0]
    require(start > 0 and start + 18 <= len(lines), "Incomplete Adult block")
    header = lines[start - 1]
    require(len(header) == 13 and header[4] == "23.9*", "Expected a starred 23.9% natural prior")
    shares = [float(value.rstrip("*")) for value in header]
    require(shares == sorted([*SHARES, 23.9]), "Unexpected order of Adult priors")
    rows = []
    for offset, budget in enumerate(BUDGETS):
        auc, error = lines[start + offset], lines[start + offset + 9]
        require(
            len(auc) >= 15 and len(error) >= 15 and auc[1] == error[1] == budget,
            "Missing or misaligned budget rows",
        )
        for x, err, area in zip(shares, error[-13:], auc[-13:]):
            rows.append((budget, x, 23.9, float(err), float(area)))
    table = pd.DataFrame(rows, columns="budget minority_pct natural_pct error_pct auc".split())
    prior_summary(table)
    return table


def subgroup_table(text: str) -> pd.DataFrame:
    """Use only methods and datasets in Figure 1, in figure order rather than table order."""
    headers = [s.split() for s in text.splitlines() if s.strip().startswith("Algorithm ")]
    require(len(headers) == 1 and headers[0][-1] == "Avg", "Unexpected Table 3 header")
    columns = headers[0][1:-1]
    require(
        len(columns) == 12 and set(columns) == set(PANELS) | {"CheXpert", "MetaShift"},
        "Missing, duplicated or renamed dataset",
    )
    entries = {}
    for line in text.splitlines():
        words = line.split()
        if not words or words[0] not in METHODS:
            continue
        pairs = re.findall(r"(?<![\d.])(\d+\.\d)\s*±\s*(\d+\.\d)(?![\d.])", line)
        require(len(pairs) == 12 and words[0] not in entries, "Incomplete or repeated method row")
        entries[words[0]] = dict(zip(columns, pairs))
    require(set(entries) == set(METHODS), "Missing a method shown in Figure 1")
    rows = []
    for dataset, shift in PANELS.items():
        measure = "wga"
        if dataset == "Living17":
            measure = "accuracy"
        elif dataset in ("MIMICNotes", "CXRMultisite"):
            measure = "min_attr_auroc"
        for method in METHODS:
            mean, uncertainty = entries[method][dataset]
            rows.append((dataset, shift, method, measure, mean, "reported", uncertainty))
    table = pd.DataFrame(
        rows, columns="dataset shift method measure score_pct error_type error_pp".split()
    )
    improvement_summary(table)
    return table


def subgroup_heatmap(xml: str) -> pd.DataFrame:
    """Recover the four 3x3 panels from their printed labels, not their color scales."""
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise ValueError("Malformed PDF word coordinates") from exc
    cells = {}
    # Page-space centers on the pinned PMLR PDF. Right-hand colorbar ticks
    # also have two decimal places but do not lie at these grid coordinates.
    for word in root.iter():
        if not word.tag.endswith("word") or not re.fullmatch(r"\d\d\.\d\d", word.text or ""):
            continue
        x = (float(word.attrib["xMin"]) + float(word.attrib["xMax"])) / 2
        y = float(word.attrib["yMin"])
        for p, shift in enumerate(SHIFTS):
            c = round((x - 83.5 - 123.43 * p) / 26.98)
            r = round((y - 275.3) / 27.85)
            if not (0 <= r < 3 and 0 <= c < 3):
                continue
            if abs(y - 275.3 - r * 27.85) > 1 or abs(x - 83.5 - 123.43 * p - c * 26.98) > 1:
                continue
            key = shift, r, c
            require(key not in cells, "Duplicate Figure 3 cell")
            cells[key] = word.text
    require(len(cells) == 36, "Expected all 36 printed Figure 3 means")
    rows = [
        (shift, rep, rule, cells[shift, i, j], "published_mean")
        for shift in SHIFTS
        for i, rep in enumerate(CHOICES)
        for j, rule in enumerate(CHOICES)
    ]
    table = pd.DataFrame(rows, columns="shift representation classifier_rule wga_pct scope".split())
    stage_summary(table)
    return table


def client_table(text: str) -> pd.DataFrame:
    """Decode embedded digit glyphs in FedLC Fig. 4, retaining explicit zero cells."""
    rows = []
    # The pinned PDF has no normal Unicode digit mapping. Its last row prints
    # 0..9 twice. Require that calibration before interpreting the five rows.
    for line in text.split("\n"):
        tokens = re.findall(r"(?:\x00[\x13-\x1c])+", line)
        if len(tokens) == 20:
            rows.append([int("".join(str(ord(ch) - 19) for ch in word[1::2])) for word in tokens])
    require(len(rows) == 6 and rows[-1] == list(range(10)) * 2, "Cannot decode the Figure 4 axes")
    points = [
        (name, client, label, rows[client][offset + label])
        for offset, name in ((0, "quantity"), (10, "distribution"))
        for client in range(5)
        for label in range(10)
    ]
    data = pd.DataFrame(points, columns="partition client label count".split())
    require(
        data.groupby(["partition", "label"])["count"].sum().eq(5000).all(),
        "Incorrect class totals in Figure 4",
    )
    require(
        data.iloc[:50].groupby("client")["count"].sum().eq(10000).all(),
        "The fixed-shard client sizes are not equal",
    )
    return data


def adjustment_table(text: str) -> pd.DataFrame:
    """Take only the eight methods discussed in section 5.3 from Table 2."""
    block = text.partition("Table 2:")[0]
    require("SWaT WADI MSL SMAP SMD" in block, "Unexpected order of Table 2 columns")
    methods = ("USAD", "DAGMM", "LSTM-VAE", "OmniAnomaly", "GDN", "Case 1", "Case 2", "Case 3")
    values = {}
    for method in methods:
        lines = [line for line in block.splitlines() if line.startswith(method + " ")]
        require(len(lines) == 1, f"Expected one Table 2 row for {method}")
        pairs = re.findall(r"0\.\d+", lines[0])
        require(len(pairs) >= 4, f"Incomplete F1 values for {method}")
        values[method] = [float(x) for x in pairs[:4]]
    rows = [
        (name, method, values[method][i + 1], values[method][i])
        for name, i in (("SWaT", 0), ("WADI", 2))
        for method in methods
    ]
    return pd.DataFrame(rows, columns=["dataset", "method", "f1", "f1_pa"])


def convert(paper: str, pdf: Path, out: Path) -> dict:
    """Validate an exact edition and every extracted value before publishing CSVs."""
    require(not out.exists(), "Choose a new directory for the converted tables")
    require(paper in PAPERS, "Unknown PDF adapter")
    number, digest = PAPERS[paper]
    payload = verified_bytes(pdf, digest)
    text = pdf_page(payload, number, "-raw" if paper == "rigor" else "-layout")
    if paper == "rigor":
        tables = {"pa_correlation": adjustment_table(text)}
        note = (
            "Table 2, the eight methods in section 5.3. Three of four coefficients at "
            "two decimal places differ from Figure 4. No digitized points substituted."
        )
    elif paper == "treeprior":
        tables = {"budget_prior": adult_table(text)}
        note = "Table B1a, Adult. Both metrics, including error rates beyond the plot range."
    elif paper == "fedlc":
        tables = {"client_counts": client_table(text)}
        note = "Figure 4. Counts printed on the two panels, not a new Dirichlet partition."
    else:
        tables = {
            "worst_gain": subgroup_table(text),
            "stage_balance": subgroup_heatmap(pdf_page(payload, number, "-bbox")),
        }
        note = (
            "Table 3 subset for Figure 1. Metrics follow the pinned author script. "
            "Reported errors are neither verified SD/SE nor paired intervals. "
            "Figure 3: published means only, not per-dataset observations."
        )
    for name, table in tables.items():
        raw = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
        require(
            hashlib.sha256(raw).hexdigest() == CHECKS[name],
            f"{name}: extracted values differ from the checked transcription",
        )
    atlas = Path(__file__).resolve().parents[1] / "references" / "atlas.json"
    record = json.loads(atlas.read_text(encoding="utf-8"))["papers"][paper]
    report = {
        "paper": paper,
        "url": record["url"],
        "page": number,
        "pdf_sha256": digest,
        "scope": note,
    }
    if "implementation" in record:
        report["implementation"] = record["implementation"]
    return publish(out, tables, report)


def main() -> None:
    """Import an existing local file. Never fetch or run author code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", choices=sorted(PAPERS))
    parser.add_argument("pdf", type=Path, help="Exact paper version specified in the guide")
    parser.add_argument("out", type=Path, help="New directory for CSVs and provenance")
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.paper, args.pdf, args.out), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
