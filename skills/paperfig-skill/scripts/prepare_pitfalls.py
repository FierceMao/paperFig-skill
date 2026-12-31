"""Read geometric examples in the fixed Reinke et al. Nature Methods PDF."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

from matplotlib.path import Path as Polygon
import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.mask_checks import overlap, surface_distances
from paperfig.metric_conventions import tie_integrals
from paperfig.patient_checks import binary_scores, patient_estimates
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf"
DIGEST = "06778b7ac2872be7d6416e7e27f3f627e3199fe5ab4a63e951f39029894006c4"


def _rectangles(content: str) -> list:
    """Read plain untransformed rectangle paths in the selected layout."""
    return [
        tuple(map(float, line.split()[:4]))
        for line in content.splitlines()
        if line.endswith(" re") and len(line.split()) == 5
    ]


def _occupancy(form: str, grid: tuple, size: int) -> np.ndarray:
    """Sample centers inside one local polygon or nested opposite-winding boxes."""
    x, y, w, h = grid
    rows, cols = np.indices((size, size))
    px, py = x + w * (cols + 0.5) / size, y + h * (rows + 0.5) / size
    path = form.split(" gs\n", 1)[-1].split("\nf\n", 1)[0]
    rectangles = _rectangles(path)
    if rectangles:
        result = np.zeros_like(rows, dtype=bool)
        for a, b, u, v in rectangles:
            result ^= (
                ((px - a) / u > 0) & ((px - a) / u < 1) & ((py - b) / v > 0) & ((py - b) / v < 1)
            )
        return result
    parts = path.splitlines()
    shifts = [
        line.split()[4:6] for line in parts if line.startswith("1 0 0 1 ") and line.endswith(" cm")
    ]
    require(len(shifts) == 1, "Unexpected transformation on filled path")
    vertices = np.asarray(
        [line.split()[:2] for line in parts if line.endswith((" m", " l"))], float
    )
    require(len(vertices) >= 3, "Missing contour")
    region = Polygon(vertices + np.asarray(shifts[0], float))
    return region.contains_points(np.c_[px.ravel(), py.ravel()]).reshape(rows.shape)


def _frames(pdf, page: int, edge: float, count: int, size: int, groups: list) -> list:
    """Select grid frames and Form XObjects in their visually inspected page order."""
    sheet = pdf.pages[page - 1]
    resources = sheet["/Resources"]["/XObject"]
    frames = [
        box
        for box in _rectangles(sheet.get_contents().get_data().decode("latin1"))
        if abs(box[2] - edge) < 0.24 and abs(box[3] + edge) < 0.24
    ]
    require(len(frames) == count, "Unexpected grid count")
    masks = []
    for frame_index, forms in groups:
        arrays = [
            _occupancy(
                resources[f"/Fm{k}"].get_object().get_data().decode("latin1"),
                frames[frame_index],
                size,
            )
            for k in forms
        ]
        masks.append(np.logical_or.reduce(arrays))
    return masks


def _grid(**arrays: np.ndarray) -> pd.DataFrame:
    """Keep all background cells; do not infer image extent from positive points."""
    row, col = np.indices(next(iter(arrays.values())).shape)
    return pd.DataFrame(
        {
            "row": row.ravel(),
            "col": col.ravel(),
            **{name: arr.astype(int).ravel() for name, arr in arrays.items()},
        }
    )


def grid_tables(pdf) -> tuple[dict, dict]:
    """Extract Figures 3, 4a, 5c and Extended Data Figure 1a by pixel centers."""
    hits = _frames(pdf, 5, 70.83, 3, 14, [(0, [1, 2, 3]), (1, [4]), (2, [5, 6, 7])])
    edges = _frames(pdf, 6, 62.4, 3, 11, [(0, [2]), (1, [3]), (2, [4])])
    sizes = _frames(pdf, 14, 66.81, 6, 11, [(i, [i + 2]) for i in range(6)])
    ref, pred, flag = _frames(pdf, 7, 60.89, 2, 14, [(1, [3, 4]), (0, [2]), (1, [4])])
    require(flag.sum() == 1 and np.array_equal(ref ^ pred, flag), "Unexpected pixel artifact")
    tables = {"mask_artifact": _grid(reference=ref, prediction=pred, flag=flag)}
    audit = {"mask_artifact": surface_distances(ref, pred)}
    scaled = []
    for tag, (gt, a, b) in [
        ("mask_hits", hits),
        ("mask_edges", edges),
        ("large", sizes[:3]),
        ("small", sizes[3:]),
    ]:
        frame = _grid(reference=gt, first=a, second=b)
        if tag in {"large", "small"}:
            scaled.append(frame.assign(size=tag))
        else:
            tables[tag] = frame
        audit[tag] = [overlap(gt, mask) for mask in [a, b]]
    tables["mask_size"] = pd.concat(scaled, ignore_index=True)
    return tables, audit


def detection_boxes(lines: list[str], page: str) -> tuple[pd.DataFrame, dict]:
    """Use inspected TP/FP labels, not a retrospectively tuned IoU cutoff."""
    x0, y0, side, _ = next(
        rect
        for rect in _rectangles("\n".join(lines))
        if abs(rect[2] - 120.609) < 0.001 and rect[3] == -rect[2]
    )
    scores = [float(n) for n in re.findall(r"Conf\. = (0\.\d+)", page)]
    printed = [float(n) for n in re.findall(r"AP = (0\.\d+)", page)]
    require(len(scores) == 5 and len(printed) == 4, "Expected five confidences and four AP labels")
    colors = {".223 .321 .541 SCN": "reference", ".90399998 .51 .222 SCN": "prediction"}
    boxes = {"reference": [], "prediction": []}
    role = None
    for i, line in enumerate(lines[:-6]):
        if line.endswith(" SCN"):
            role = colors.get(line)
        if role is None or not line.startswith("1 0 0 1 ") or lines[i + 1] != "0 0 m":
            continue
        if not (
            lines[i + 2].endswith(" 0 l") and lines[i + 4].startswith("0 ") and lines[i + 5] == "h"
        ):
            continue
        x, y = map(float, line.split()[4:6])
        w, h = map(float, lines[i + 3].split()[:2])
        if x0 < x < x0 + side and y0 - side < y < y0 and w > 0 and h < 0:
            boxes[role].append(((x - x0) / side, (y0 - y) / side, w / side, -h / side))
    require([len(v) for v in boxes.values()] == [4, 5], "Unexpected box count")
    records = [("reference", f"r{i}", *box, 0, "-") for i, box in enumerate(boxes["reference"])]
    # PDF draw order: .95 TP, .80 TP, .90 FP, .80 FP, .70 TP. Paper labels
    # identify the matches; the TP at .80 comes before its FP counterpart.
    matches = ["r0", "-", "r1", "-", "r2"]
    for j, k in enumerate([0, 2, 1, 3, 4]):
        records.append(("prediction", f"p{j}", *boxes["prediction"][k], scores[j], matches[j]))
    df = pd.DataFrame(records, columns="role id x y width height score match".split())
    results = tie_integrals(np.asarray(scores), np.asarray(matches) != "-", len(boxes["reference"]))
    values = [r[key] for r in results.values() for key in ["envelope", "trapezoid"]]
    require(np.allclose(np.round(values, 2), printed), "Cannot account for printed AP")
    return df, {"printed": printed, "derived": results, "tie_order": "TP before FP"}


def _box(lines: list[str], tick_x: str, rect_x: str, median_x: str) -> tuple:
    """Read independent tick labels, the box fill and the median stroke."""
    ticks = sorted(
        {float(line.split()[5]) for line in lines if line.startswith(f"1 0 0 1 {tick_x} ")}
    )
    require(len(ticks) == 3 and np.ptp(np.diff(ticks)) < 0.001, "Uneven scale")
    rect = next(line for line in lines if line.startswith(rect_x + " ") and line.endswith(" re"))
    median = next(line for line in lines if line.startswith(f"1 0 0 1 {median_x} "))
    y, h = float(rect.split()[1]), float(rect.split()[3])
    lo, hi = ticks[0], ticks[-1]
    return lo, hi, (np.asarray([y, float(median.split()[5]), y + h]) - lo) / (hi - lo)


def digitize_dots(lines: list[str]) -> tuple[pd.DataFrame, dict]:
    """Recover approximate scores from right-hand dot clip centers; IDs are synthetic."""
    _, _, left = _box(lines, "145.84710693", "151.66200256", "151.66169738")
    lo, hi, right = _box(lines, "299.27389526", "304.95800781", "304.95819091")
    colors = [
        ".244 .298 .519 scn",
        ".59600001 .74400001 .74900001 scn",
        ".90399998 .50700002 .228 scn",
        ".80400002 .597 .722 scn",
    ]
    points = []
    for i, line in enumerate(lines[:-3]):
        if re.search(r" 1\.67\d+ 1\.67\d+ re$", line):
            color = lines[i + 3]
            require(color in colors, "Color missing from the legend")
            y, h = float(line.split()[1]), float(line.split()[3])
            points.append(
                (f"S{1 + colors.index(color)}", f"mark{len(points)}", (y + h / 2 - lo) / (hi - lo))
            )
    df = pd.DataFrame(points, columns=["patient", "image", "value"])
    counts = df.groupby("patient").size().tolist()
    require(counts == [150, 150, 150, 100] and df.value.between(0, 1).all(), "Incomplete dot set")
    q = np.quantile(df.value, [0.25, 0.50, 0.75])
    require(np.max(np.abs(q - right)) < 2e-5, "Box and marks disagree on the right")
    return df, {
        "counts": counts,
        "left_box": left.tolist(),
        "right_box": right.tolist(),
        "readings": q.tolist(),
        "max_right_residual": float(np.max(np.abs(q - right))),
        "max_left_residual": float(np.max(np.abs(q - left))),
    }


def printed_tables(matrix: str, patients: str) -> tuple[dict, dict]:
    """Use the visible labels only; preserve the precision of the printed averages."""
    found = re.search(r"TP FN\s+(\d+)\s+([\d,]+) ([\d,]+)\s+(\d+)\s+Positive", matrix)
    require(found is not None, "Missing printed confusion cells")
    tp, fp, tn, fn = [int(v.replace(",", "")) for v in found.groups()]
    counts = pd.DataFrame([(tp, fn, fp, tn)], columns=["tp", "fn", "fp", "tn"])
    scores = binary_scores(tp, fn, fp, tn)
    labels = [float(v) for v in re.findall(r"(?:Accuracy|BA|MCC) = (0\.\d+)", matrix)]
    require(
        len(labels) == 3
        and np.allclose(
            np.round([scores[k] for k in ["accuracy", "balanced_accuracy", "mcc"]], 2), labels
        ),
        "Printed confusion summaries do not match",
    )
    n = [int(v) for v in re.findall(r"Img (\d+)\b", patients) if int(v) > 1]
    means = sorted(re.findall(r"DSCpatient(\d+) = (0\.\d+)", patients))
    printed = [float(v) for v in re.findall(r"DSC(?:all|hierarchical) = (0\.\d+)", patients)]
    require(
        len(n) == len(means) == 5 and len(printed) == 2 and [k for k, _ in means] == list("12345"),
        "Expected five subjects and two averages",
    )
    subjects = pd.DataFrame(
        [(f"S{k}", "aggregate", count, float(value)) for count, (k, value) in zip(n, means)],
        columns=["patient", "image", "count", "dice"],
    )
    stats = patient_estimates(subjects)
    # A shared offset is a sufficient (not necessary) rounding witness. It
    # does not estimate any unrounded scores or change the plotted values.
    exact = np.array([stats["image_mean"], stats["patient_mean"]])
    delta = np.asarray(printed) - exact
    interval = [
        max(-0.05, -float(subjects.dice.min()), float(delta.max() - 0.05)),
        min(0.05, 1 - float(subjects.dice.max()), float(delta.min() + 0.05)),
    ]
    return (
        {"rare_matrix": counts, "patient_means": subjects},
        {
            "rare_matrix": scores,
            "patient_means": stats,
            "printed_means": printed,
            "common_offset_open_interval": interval,
            "rounding_compatible": interval[0] < interval[1],
        },
    )


def convert(source: Path, out: Path) -> dict:
    """Audit vector marks and printed labels, never clinical records."""
    raw = verified_bytes(source, DIGEST)
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf for geometric extraction") from exc
    pdf = pypdf.PdfReader(BytesIO(raw))
    page = pdf_page(raw, 8, "-raw")
    tables, report = printed_tables(pdf_page(raw, 7, "-raw"), page)
    grids, checks = grid_tables(pdf)
    tables.update(grids)
    lines = pdf.pages[7].get_contents().get_data().decode("latin1").splitlines()
    tables["ap_ties"], boxes = detection_boxes(lines, page)
    tables["patient_dots"], dots = digitize_dots(lines)
    return publish(
        out,
        tables,
        {
            "paper": "pitfalls",
            "source": PDF,
            "sha256": DIGEST,
            "pypdf": pypdf.__version__,
            "scope": "Illustrative grids read at cell centers, rounded means and vector digitizations. "
            "Fig. 6b and 6c are separate examples. No recovered patient records.",
            "limits": "AP conventions reproduce this diagram, not full benchmark evaluators. "
            "Fig. 6c uses the right-hand marks for both panels; left printed quartiles differ. "
            "Fig. 4b costs and Fig. 5b observation-level confidences are not inferred.",
            **report,
            "grid_audit": checks,
            "ap_ties": boxes,
            "patient_dots": dots,
        },
    )


def main() -> None:
    """Read one exact edition and publish all CSVs together."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.pdf, args.out), indent=2))
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.error(str(exc) or "The expected vector layer is missing")


if __name__ == "__main__":
    main()
