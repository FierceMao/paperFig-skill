"""Verify the CLIMB proceedings PDF and extract Tables 3 and 6–9 without refitting."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from paperfig.climb import BRANCHES, FACTORS
from paperfig.data import require
from source_inputs import pdf_page, publish, verified_bytes

SOURCE = "https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf"
DIGEST = "fb8a6cd7791562a76cab3f334082adafaef7928fed3806b08beac00174090d24"
METADATA = "https://raw.githubusercontent.com/ZhiningLiu1998/imbalanced-ensemble/58faeb44ece1a791120f288de3b51a186204905b/imbens/datasets/_openml_datainfo.csv"
META_DIGEST = "f98980eb7dd9b2a6486f4a5c062e9cf5e15b8432eb2fa125ae3141b77dc3a07b"
METHODS = (
    "Base RUS CC IHT NM TL ENN RENN AKNN OSS NCR ROS SMT BSMT SSMT ASYN "
    "SENN STom SPE BC BRF EE UBS UBA OBS SMBS OBA SMBA AdaC AdaBS AsyBS CS XGB LGB CAT"
).split()
NAMES = (
    "Base RUS CC IHT NM TL ENN RENN AKNN OSS NCR ROS SMOTE B-SMOTE SVMSMOTE ADASYN "
    "SMOTEENN SMOTETomek SPE BC BRF EE RUSBoost UnderBagging OverBoost SMOTEBoost "
    "OverBagging SMOTEBagging AdaCost AdaUBoost AsymBoost Cost-Sensitive XGBoost LightGBM CatBoost"
).split()
MAIN = METHODS[:16] + METHODS[18:28] + ["CS", "AdaC", "AdaBS", "AsyBS"]
FAMILIES = dict(
    zip(
        METHODS,
        np.repeat(
            [
                "Base",
                "Undersample",
                "Cleaning",
                "Oversample",
                "Hybrid",
                "Undersample Ensemble",
                "Oversample Ensemble",
                "Cost-Sensitive",
                "GBDT",
            ],
            [1, 4, 6, 5, 2, 6, 4, 4, 3],
        ),
    )
)
SCORE_KEYS = {"auprc": "climb_runtime", "macro_f1": "climb_fone_time", "bac": "climb_bac_time"}


def inventory(page: str) -> pd.DataFrame:
    """Keep the printed dimensionality, not the raw OpenML column count."""
    pattern = r"^(.+?)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(Binary|Multiclass)\s+"
    records = []
    for line in page.split("IR Type Domain Description")[-1].splitlines():
        match = re.match(pattern, line)
        if match:
            name, n, d, ir, target = match.groups()
            records.append((name, int(n), int(d), float(ir), target))
    data = pd.DataFrame(records, columns="dataset samples features ir target".split())
    require(len(data) == data.dataset.nunique() == 73, "Table 3: expected 73 unique datasets")
    require((data.ir > 2).all() and (data[["samples", "features"]] > 0).all().all(), "Bad Table 3")
    return data.set_index("dataset")


def table(section: str, datasets: pd.Index, number: int) -> pd.DataFrame:
    """Reject an altered header, shifted cells, missing keys or non-finite times."""
    lines = [s.strip() for s in section.splitlines() if s.strip()]
    header = next((s for s in lines if s.startswith("RUS CC ")), "")
    require(header.split() == METHODS[1:], f"Table {number}: unexpected method order")
    rows = [s.split() for s in lines if s.split()[0] in datasets]
    require(
        len(rows) == len(datasets)
        and {row[0] for row in rows} == set(datasets)
        and all(len(row) == len(METHODS) + 1 for row in rows),
        f"Table {number}: missing, duplicate or misaligned data",
    )
    values = pd.DataFrame(rows, columns=["dataset", *METHODS]).set_index("dataset").loc[datasets]
    values = values.astype(float)
    require(np.isfinite(values).all().all() and (values >= 0).all().all(), "Invalid result")
    require(number == 9 or (values <= 100).all().all(), "Score outside 0–100")
    return values


def score_check(page: str, info: pd.DataFrame, scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare 4 × 3 × 30 printed score means; never mix the adjacent rank rows."""
    text = page.partition("Group Stat ")[2]
    require(text.splitlines() and text.splitlines()[0].split() == MAIN[1:], "Table 2 header")
    raw = [s.split() for s in text.splitlines() if re.match(r"^(AP|F1|BAC)\s+\d", s)]
    require(
        [r[0] for r in raw] == ["AP", "F1", "BAC"] * 8 and all(len(r) == 31 for r in raw),
        "Table 2: incomplete score or rank rows",
    )
    published = np.array([row[1:] for row in raw], float).reshape(4, 2, 3, 30)[:, 0]
    rows = []
    for side in ("right", "left"):
        strata = np.searchsorted([5.0, 10.0, 50.0], info.ir, side=side)
        for i, (metric, frame) in enumerate(scores.items()):
            grouped = frame[MAIN].groupby(strata).mean()
            for j, means in grouped.iterrows():
                for k, method in enumerate(MAIN):
                    rows.append(
                        (
                            "table_2" if side == "right" else "upper_inclusive",
                            j,
                            int((strata == j).sum()),
                            metric,
                            method,
                            means[method],
                            published[j, i, k],
                        )
                    )
    out = pd.DataFrame(
        rows, columns="boundary stratum datasets metric method calculated_pct printed_pct".split()
    )
    out["absolute_pp"] = (out.calculated_pct - out.printed_pct).abs()
    out["rounding_compatible"] = out.absolute_pp.le(0.1 + 1e-10)
    return out


def win_check(page: str, ap: pd.DataFrame) -> pd.DataFrame:
    """Bound unobservable strict wins by treating displayed ties as unresolved."""
    text = page.partition("C.2 Pairwise")[2]
    labels = [s.strip() for s in text.splitlines() if s.strip()][1:71]
    require(labels == NAMES * 2, "Figure 5: unrecognized row/column order")
    values = [int(p) for p in re.findall(r"(\d+)%", text)]
    require(len(values) == len(METHODS) * (len(METHODS) - 1), "Figure 5: missing annotations")
    rows = []
    for a in METHODS:
        for b in METHODS:
            if a == b:
                continue
            delta = ap[a] - ap[b]
            count = int((delta > 0).sum())
            ties = int((delta == 0).sum())
            rows.append(
                (
                    a,
                    b,
                    a in MAIN and b in MAIN,
                    count,
                    ties,
                    len(delta),
                    round(100 * count / len(delta)),
                    round(100 * (count + ties) / len(delta)),
                    values[len(rows)],
                )
            )
    out = pd.DataFrame(
        rows,
        columns="row column both_main wins tied_at_print_precision datasets lower_pct upper_pct figure_pct".split(),
    )
    out["compatible"] = out.figure_pct.between(out.lower_pct, out.upper_pct)
    return out


def metadata_check(path: Path, info: pd.DataFrame) -> pd.DataFrame:
    """Cross-check author metadata while separating raw and encoded dimensions."""
    data = pd.read_csv(io.BytesIO(verified_bytes(path, META_DIGEST, csv=True))).set_index(
        "dataset_name"
    )
    require(
        data.index.is_unique and set(data.index) == set(info.index), "Unexpected OpenML identifiers"
    )
    data = data.loc[info.index]
    result = info.copy()
    result["raw_features"] = data.NumberOfFeatures - 1
    result["metadata_ir"] = data.IR
    result["metadata_stratum"] = data.imalance_type
    result["samples_match"] = data.NumberOfInstances.eq(info.samples)
    result["ir_match"] = (data.IR - info.ir).abs().le(0.005 + 1e-10)
    result["target_match"] = data.target_type.str.lower().eq(info.target.str.lower())
    return result.reset_index()


def robust_curves(raw: bytes) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Recover the 99 plotted aggregate curves from the pinned proceedings PDF."""
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf for --robustness") from exc
    doc = pypdf.PdfReader(io.BytesIO(raw))
    form = doc.pages[7]["/Resources"]["/XObject"]["/Im4"].get_object()
    content = form.get_data().decode("latin1")
    tick_pattern = (
        r"([\d.]+) ([\d.]+) m\n[\d.]+ [\d.]+ l\n\nB\n1 w\nq\n1 0 -0 1 [\d.]+ [\d.]+ cm\n"
        r"BT\n/F1 6 Tf\n0 0 Td\n\[ \(([\d.]+)\) \] TJ"
    )
    axes = []
    for x, y, tick in re.findall(tick_pattern, content):
        if not axes or x != axes[-1][0]:
            axes.append((x, []))
        axes[-1][1].append((float(y), float(tick)))
    require(len(axes) == 18, "Inconsistent Figure 4 tick groups")
    traces = []
    for block in content.split("q\n"):
        offsets = re.findall(r"1 0 0 1 ([\d.\-e]+) ([\d.\-e]+) cm /M\d+ Do", block)
        if len(offsets) in (5, 6):
            traces.append(np.cumsum(np.asarray(offsets, float), axis=0))
    require(len(traces) == 99, "Missing Figure 4 curves")
    rows = []
    curve = 0
    residual = 0.0
    for i, (x, ticks) in enumerate(axes):
        factor = list(FACTORS)[i // 6]
        family = list(BRANCHES)[i % 6]
        levels = FACTORS[factor][1]
        require(len(ticks) >= 3, "Need at least three labeled ticks")
        pixels, labels = np.array(ticks).T
        scale = np.polyfit(pixels, labels, 1)
        residual = max(residual, float(np.max(abs(np.polyval(scale, pixels) - labels))))
        for method in ["Base", *BRANCHES[family]]:
            points = traces[curve]
            curve += 1
            require(
                len(points) == len(levels)
                and 0 < points[0, 0] - float(x) < 6
                and np.ptp(np.diff(points[:, 0])) < 1e-4,
                "Wrong Figure 4 marker positions",
            )
            rows.extend(
                (factor, family, method, level, value)
                for level, value in zip(levels, np.polyval(scale, points[:, 1]))
            )
    vertices = pd.DataFrame(rows, columns="factor panel method level pdf_mean_ap".split())
    require(len(vertices) == 561 and residual < 1e-6, "Figure 4 tick fit differs")
    baseline = vertices[vertices.method == "Base"].groupby(["factor", "level"]).pdf_mean_ap
    spread = float((baseline.max() - baseline.min()).max())
    require(baseline.size().eq(6).all() and spread < 1e-6, "Six shared baselines disagree")
    vertices["family"] = np.where(vertices.method == "Base", "Base", vertices.panel)
    means = vertices.groupby(
        ["family", "method", "factor", "level"], sort=False, as_index=False
    ).pdf_mean_ap.mean()
    means = means.rename(columns={"pdf_mean_ap": "auprc"})
    means.insert(0, "dataset", "published_mean")
    info = {
        "panels": len(axes),
        "curves": curve,
        "points": len(rows),
        "tick_max_residual": residual,
        "base_max_range": spread,
        "scope": "Digitized means only; no per-task scores or fold variance.",
    }
    return means, vertices.drop(columns=["family"]), info


def convert(
    source: Path, out: Path, metadata: Path | None = None, *, robustness: bool = False
) -> dict:
    """Write only measured values from the PDF and separate comparison tables."""
    pdf = verified_bytes(source, DIGEST)
    info = inventory(pdf_page(pdf, 14, "-raw"))
    parts = {}
    for page in (19, 20):
        for section in pdf_page(pdf, page, "-raw").split("Table ")[1:]:
            number = int(section.partition(":")[0])
            require(number not in parts and number in range(6, 10), "Unexpected appendix table")
            parts[number] = table(section, info.index, number)
    require(len(parts) == 4, "Missing appendix table")
    scores = dict(zip(SCORE_KEYS, [parts[6], parts[7], parts[8]]))
    summary = score_check(pdf_page(pdf, 6, "-raw"), info, scores)
    pair = win_check(pdf_page(pdf, 17, "-raw"), parts[6])
    tables = {
        "climb_inventory": info.reset_index(),
        "table_two_check": summary,
        "figure_five_check": pair,
    }
    for key, style in SCORE_KEYS.items():
        rows = [
            (
                ds,
                info.at[ds, "ir"],
                m,
                FAMILIES[m],
                parts[9].at[ds, m] / 1000,
                scores[key].at[ds, m] / 100,
            )
            for ds in info.index
            for m in MAIN
        ]
        tables[style] = pd.DataFrame(
            rows, columns=["dataset", "ir", "method", "family", "seconds", key]
        )
    tables["win_matrix"] = pd.DataFrame(
        [
            (ds, label, FAMILIES[m], parts[6].at[ds, m] / 100)
            for ds in info.index
            for m, label in zip(METHODS, NAMES)
        ],
        columns=["dataset", "method", "family", "auprc"],
    )
    report = {
        "paper": "climb",
        "source": SOURCE,
        "sha256": DIGEST,
        "tables": [2, 3, 6, 7, 8, 9],
        "scope": "Printed, rounded scores and training milliseconds. No raw folds, no imputed Figure 4 values.",
        "scores": "Table 2 intervals include 10 in high; 0.10 pp accommodates rounding twice.",
        "wins": "Figure 5 is audited separately. Ties in Table 6 give bounds, not fractional wins.",
        "table_two_compatible": summary.groupby("boundary")
        .rounding_compatible.sum()
        .astype(int)
        .to_dict(),
        "figure_five_compatible": int(pair.compatible.sum()),
        "figure_five_incompatible_main": int((pair.both_main & ~pair.compatible).sum()),
    }
    if robustness:
        tables["climb_robust"], tables["figure_four_vertices"], report["figure_four"] = (
            robust_curves(pdf)
        )
    if metadata is not None:
        tables["metadata_check"] = metadata_check(metadata, info)
        report["metadata"] = {"source": METADATA, "sha256": META_DIGEST}
    return publish(out, tables, report)


def main() -> None:
    """Extract a verified local PDF into a new folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--metadata", type=Path, help="Optional pinned _openml_datainfo.csv")
    parser.add_argument(
        "--robustness", action="store_true", help="Digitize Figure 4 aggregate curves with pypdf"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                convert(args.pdf, args.out, args.metadata, robustness=args.robustness), indent=2
            )
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
