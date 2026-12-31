"""Read the Liu et al. MedIA summary tables and check two analytical plots."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit

from paperfig.data import require
from paperfig.region_compare import radar_data
from paperfig.region_terms import penalties
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://arxiv.org/pdf/2104.08717"
DIGEST = "122bf4e90de14a3a61008b94153ce8dbb87c1f1aa17b33af80caac7d4097135c"
METHODS = ["CE", "Dice", "DiceCE", "LogDiceCE", "RCE"]
TASKS = ["KVasir", "CVC-ClinicDB", "Retinal Lesions", "Pancreas & Tumor", "Liver & Tumor", "AMOS"]


def read_summary(page: str, width: int, polyp: bool = False) -> dict:
    """Parse reported percentages and SD without treating SD as a per-case score."""
    result = {}
    for row in page.splitlines():
        pattern = r"(\d+\.\d+)\s*±\s*(\d+\.\d+)"
        values = re.findall(pattern, row)
        if len(values) != width:
            continue
        method = re.sub(r"\s+", "", re.split(pattern, row, 1)[0])
        if method == ("RCE(L1)" if polyp else "RCE(Ours)"):
            method = "RCE"
        if method in METHODS:
            require(method not in result, f"Duplicate table row for {method}")
            result[method] = [(float(x), float(sd)) for x, sd in values]
    require(set(result) == set(METHODS), "Unexpected table rows or missing baseline")
    return result


def from_tables(raw: bytes) -> pd.DataFrame:
    """Read Tables 2-5; preserve the different test and validation protocols."""
    a = read_summary(pdf_page(raw, 12, "-layout"), 8, True)
    b = read_summary(pdf_page(raw, 14, "-layout"), 4)
    page = pdf_page(raw, 18, "-layout")
    c, e = read_summary(page, 6), read_summary(page, 2)
    rows = []
    for i, (source, column, low, high) in enumerate(
        [
            (a, 0, 87, 91),
            (a, 4, 90, 94),
            (b, 0, 51, 55),
            (c, 2, 61, 65),
            (c, 5, 78, 82),
            (e, 0, 60, 88),
        ]
    ):
        for method in METHODS:
            mean, sd = source[method][column]
            rows.append(
                (
                    TASKS[i],
                    method,
                    "test" if i < 3 else "validation",
                    "R50FPN" if i < 3 else "nnUNet",
                    mean / 100,
                    low / 100,
                    high / 100,
                    sd,
                    [2, 2, 3, 4, 4, 5][i],
                )
            )
    table = pd.DataFrame(
        rows, columns="dataset method phase network dsc low high sd_pp table".split()
    )
    radar_data(table)
    return table


def check_appendix(page: str, summary: pd.DataFrame) -> pd.DataFrame:
    """Keep the appendix's mDSC separate from a three-run main-table average."""
    rows = []
    main = summary[summary.dataset == "AMOS"].set_index("method").dsc
    for line in page.splitlines():
        parts = line.replace(" (Ours)", "").split()
        if not parts or parts[0] not in METHODS or len(parts) != 17:
            continue
        values = np.asarray(parts[1:], float)
        require(((values >= 0) & (values <= 100)).all(), "Unexpected class scores")
        rows.append(
            (
                parts[0],
                float(main[parts[0]]) * 100,
                values[-1],
                float(np.mean(values[:-1])),
                int(np.sum(values[:-1] == 0)),
            )
        )
    require(sorted(r[0] for r in rows) == sorted(METHODS), "Missing Appendix E method")
    return pd.DataFrame(
        rows, columns="method table5_pct appendix_pct class_mean_pct zero_classes".split()
    )


def read_spokes(image: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """Sample blue pixels within two pixels of each calibrated spoke in Fig. 1."""
    require(image.shape == (670, 795, 3), "Unexpected radar dimensions")
    red, green, blue = image.transpose((2, 0, 1))
    y, x = np.where((blue > 185) & (red < 80) & (green < 80))
    dx, dy = x - 401.5, 326.7 - y
    rows = []
    summary = table[table.method == "RCE"].set_index("dataset").dsc
    # These zero-radius intercepts belong to the printed graph, not our
    # wider AMOS table axis. One percentage point is about 67.8 pixels.
    for i, zero in enumerate([87, 90, 51, 61, 78, 84]):
        angle = np.pi * i / 3
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = dy * np.cos(angle) - dx * np.sin(angle)
        candidates = along[(np.abs(across) <= 2) & (along > 0)]
        require(len(candidates) > 0 and np.ptp(candidates) < 5, "Ambiguous RCE vertex")
        read = zero + np.median(candidates) / 67.8
        mean = float(summary[TASKS[i]]) * 100
        rows.append((TASKS[i], read, mean, read - mean, len(candidates)))
    return pd.DataFrame(
        rows, columns="dataset figure_read_pct table_pct delta_pp supporting_pixels".split()
    )


def curve_distance(pixels: np.ndarray, curve: np.ndarray) -> dict:
    """Measure ink-to-theoretical-centerline distance, not a difference in DSC."""
    require(len(pixels) > 50 and np.isfinite(curve).all(), "Missing curve")
    distance = cKDTree(curve).query(pixels)[0]
    return {
        "count": len(pixels),
        "median_px": float(np.median(distance)),
        "p95_px": float(np.quantile(distance, 0.95)),
        "max_px": float(distance.max()),
    }


def curve_audit(terms: np.ndarray, temp: np.ndarray) -> dict:
    """Compare solid interior colors to paths, removing legends and dashed gaps."""
    require(terms.shape == (372, 607, 3) and temp.shape == (433, 980, 3), "Unexpected image scale")
    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
    q = np.unique(
        np.r_[
            np.geomspace(1e-11, 0.01, 3001),
            np.linspace(0.01, 0.99, 24001),
            1 - np.geomspace(1e-11, 0.01, 3001),
        ]
    )
    calculated = penalties(q, 0.1)
    gap = np.linspace(-5, 5, 30001)
    results = {}
    for color, key, tau in zip(colors, ["L1", "KL", "DB1", "DB"], [1, 5, 10, 20]):
        y, x = np.where((terms == color).all(axis=2))
        pixels = np.c_[x, y][~((x > 448) & (y >= 195))]
        for k in [key, "L1_sum"] if key == "L1" else [key]:
            curve = np.c_[58 + 519 * q, 174.5 - 68.55 * calculated[k]]
            results[k] = curve_distance(pixels, curve)
        y, x = np.where((temp == color).all(axis=2))
        pixels = np.c_[x, y][~((x < 260) & (y <= 193))]
        curve = np.c_[503 + 85.5 * gap, 390.8 - 368.6 * expit(gap * tau)]
        results[f"tau_{tau}"] = curve_distance(pixels, curve)
    return results


def read_sweep(images: list[np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample the five visible abscissae without extending any off-frame line."""
    settings = [
        (143, 1615, 21.6, 848.5, 35, 60, 9),
        (70.3, 839.7, 7.1, 405.3, 70, 95, 5),
        (75, 689, 7, 364, 70, 90, 4),
    ]
    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (23, 190, 207)]
    names = ["RCE (L1)", "RCE (KL)", "DBCE", "DiceCE", "LogDiceCE"]
    tasks = ["Retinal Lesions", "KVasir", "Liver & Tumor"]
    rows = []
    for i, (left, right, top, bottom, low, high, r) in enumerate(settings):
        for method, color in zip(names, colors):
            mask = (np.abs(images[i].astype(int) - color) <= 54).all(axis=2)
            for weight, x in zip(np.logspace(-3, 1, 5), np.linspace(left, right, 5)):
                ys = np.where(mask[:, round(x) - r : round(x) + r + 1])[0]
                ys = ys[(ys >= top) & (ys <= bottom)]
                if i == 0 and x < 190:
                    ys = ys[ys < 450]  # lower-left legend
                if i == 2 and x > 490:
                    ys = ys[ys > 110]  # upper-right legend
                if len(ys) > 0:
                    ys = ys[np.abs(ys - np.median(ys)) <= 2 * r + 4]
                value = (
                    high - (high - low) * (np.median(ys) - top) / (bottom - top)
                    if len(ys) >= 10
                    else None
                )
                rows.append((tasks[i], method, weight, value, len(ys), low, high))
    all_points = pd.DataFrame(
        rows, columns="dataset method weight read_pct support lower_pct upper_pct".split()
    )
    complete = all_points.groupby("method").read_pct.count().eq(15)
    visible = all_points.loc[all_points.method.isin(complete[complete].index)].copy()
    require(visible.method.nunique() >= 2, "Insufficient complete curves")
    visible["dsc"] = visible.read_pct / 100
    visible["phase"] = "published"
    visible["network"] = np.where(visible.dataset == "Liver & Tumor", "nnUNet", "R50FPN")
    return visible["dataset method phase network weight dsc".split()], all_points


def convert(source: Path, out: Path) -> dict:
    """Publish editable curves, summary rows and the independent cross-checks."""
    raw = verified_bytes(source, DIGEST)
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf for the pixel audit") from exc
    pdf = pypdf.PdfReader(BytesIO(raw))

    def images(page: int) -> list:
        return [np.asarray(obj.image.convert("RGB")) for obj in pdf.pages[page - 1].images]

    summary = from_tables(raw)
    appendix = check_appendix(pdf_page(raw, 31, "-layout"), summary)
    spokes = read_spokes(images(3)[0], summary)
    curves = curve_audit(images(10)[0], images(29)[0])
    panels = images(15)
    require(
        [v.shape[:2] for v in panels] == [(948, 1704), (460, 884), (418, 724)],
        "Unexpected panel scale",
    )
    sweep, checks = read_sweep(panels)
    q = np.unique(
        np.r_[
            0.0,
            np.geomspace(1e-10, 0.01, 101),
            np.linspace(0.01, 0.99, 493),
            1.0 - np.geomspace(1e-10, 0.01, 101),
            0.1,
            1.0,
        ]
    )
    tables = {
        "region_radar": summary.drop(columns=["sd_pp", "table"]),
        "summary_check": summary,
        "appendix_check": appendix,
        "spoke_check": spokes,
        "sweep_check": checks,
        "region_lambda": sweep,
        "region_penalties": pd.DataFrame({"target": 0.1, "predicted": q}),
        "region_temperature": pd.DataFrame(
            [(t, z) for t in [1, 5, 10, 20] for z in np.linspace(-5, 5, 501)],
            columns=["tau", "gap"],
        ),
    }
    return publish(
        out,
        tables,
        {
            "paper": "regionsize",
            "source": PDF,
            "sha256": DIGEST,
            "pypdf": pypdf.__version__,
            "scope": "Fig. 1 redrawn from Tables 2-5. AMOS uses 60-88% to include Dice. "
            "Networks and splits follow the body and tables, not a single caption. "
            "No case-level values or individual runs recovered.",
            "sweep": "Fig. 3 approximate color medians. Require ten supporting pixels and the complete "
            "five-weight grid on all three datasets. Blank entries can be occluded or clipped; "
            "never assumed zero. No selection on these evaluation data.",
            "visible_methods": sweep.method.unique().tolist(),
            "visible_points": int(checks.read_pct.count()),
            "curve_check": "Fig. 2 and C.6: distances from visible interior RGB pixels to calibrated "
            "formula paths in source pixels. Not a comparison of empirical segmentation errors.",
            "curve_distances": curves,
            "max_rce_difference_pp": float(spokes.delta_pp.abs().max()),
        },
    )


def main() -> None:
    """Accept an exact PDF edition and a new destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.pdf, args.out), indent=2))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
