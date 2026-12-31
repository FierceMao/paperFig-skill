"""Audit Li et al. (IEEE TMI 2021) printed tables, curves and mean-logit marks."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from paperfig.data import require
from paperfig.voxel_metrics import focal_shapes
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://arxiv.org/pdf/2102.10365"
DIGEST = "db190cd05ba9694e7d7bd4b867e67bd6748c4f5e5fbb223c0c457176f84d59b2"
RARE = (4, 5, 8, 9, 10, 11, 12, 13)
COLORS = [(0, 114, 189), (217, 83, 25), (237, 177, 32), (128, 128, 128)]
SCORES = ["test_dsc", "sensitivity", "precision", "train_dsc"]
# Measured tick centers and y minima for each embedded panel in Figure 1.
GEOM = {
    8: (38, 214, 11, 304, 0.2, [100, 50, 20, 10, 5]),
    9: (42, 218, 11, 304, 0.1, [100, 50, 40, 30]),
    6: (58, 141, 3, 282, 0.2, [100, 25]),
    20: (59, 143, 4, 276, 0.2, [100, 25]),
    21: (56, 140, 4, 276, 0.2, [100, 25]),
    19: (57, 140, 4, 276, 0.2, [100, 25]),
    15: (34, 209, 5, 341, 0.8, [100, 50, 20]),
    16: (31, 205, 5, 341, 0.1, [100, 50, 20]),
    10: (43, 218, 11, 304, 0.8, [100, 50, 20, 10, 5]),
    7: (40, 215, 11, 304, 0.1, [100, 50, 20, 10, 5]),
}
TASKS = {
    8: ("BRATS", "Core", [190, 95, 38, 19, 10]),
    9: ("ATLAS", "Lesion", [145, 73, 57, 43]),
    6: ("Abdomen", "Gallbladder", [20, 5]),
    20: ("Abdomen", "Aorta", [20, 5]),
    21: ("Abdomen", "Vena cava", [20, 5]),
    19: ("Abdomen", "Vein", [20, 5]),
    15: ("KiTS", "Kidney", [140, 70, 28]),
    16: ("KiTS", "Tumor", [140, 70, 28]),
    10: ("KiTS", "Kidney", [140, 70, 28, 14, 7]),
    7: ("KiTS", "Tumor", [140, 70, 28, 14, 7]),
}


def panel_pixels(pdf, page: int, width: int, height: int, name: str) -> np.ndarray:
    """Return the pinned panel; different forms may reuse an image name."""
    for item in pdf.pages[page - 1].images:
        if item.image.size == (width, height) and item.name.split(".")[0] == name:
            return np.asarray(item.image.convert("RGB"), dtype=int)
    raise ValueError(f"Missing pinned image {name} on page {page}")


def marker_center(mask: np.ndarray, x: int, top: int, bottom: int, square: bool) -> tuple:
    """Score empty circles and squares against their interiors and neighboring ink."""
    ygrid, xgrid = np.mgrid[-6:7, -6:7]
    radius = np.maximum(abs(ygrid), abs(xgrid)) if square else np.hypot(xgrid, ygrid)
    high, low = (3.9, 1.6) if square else (5.3, 2.5)
    weights = (
        ((radius <= high) & (radius >= low)).astype(float)
        - 0.5 * (radius < low)
        - 0.25 * (radius > high)
    )
    strip = np.pad(mask, 6)[:, x : x + 13]
    windows = np.lib.stride_tricks.sliding_window_view(strip, (13, 13))[top : bottom + 1, 0]
    scores = np.einsum("ijk,jk->i", windows, weights)
    return int(np.argmax(scores)) + top, float(scores.max())


def budget_table(pdf) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain explicit gaps whenever a marker is hidden under another series."""
    # Figure 2 reuses the names of Figure 1 images on the very same page.
    images = pdf.pages[3]["/Resources"]["/XObject"]["/Im1"]["/Resources"]["/XObject"]
    records, checks = [], []
    for k, (x0, x1, top, bottom, low, fractions) in GEOM.items():
        item = images[f"/Image{k}"]
        h, w = int(item["/Height"]), int(item["/Width"])
        data = item.get_data()
        require(
            h > bottom and w > x1 and len(data) == 3 * h * w and item["/BitsPerComponent"] == 8,
            "Unexpected Figure 1 color depth or geometry",
        )
        im = np.frombuffer(data, np.uint8).reshape(h, w, 3).astype(int)
        model = "3D U-Net" if k in (10, 7) else "DeepMedic"
        name, target, counts = TASKS[k]
        masks = [(np.abs(im - c) <= 34).all(axis=2) for c in COLORS]
        for f, count in zip(fractions, counts, strict=True):
            x = round(x0 + (100 - f) * (x1 - x0) / (75 if len(fractions) == 2 else 100))
            values = []
            for field, mask in zip(SCORES, masks):
                y, score = marker_center(mask, x, top, bottom, field == "train_dsc")
                # At a few settings the blue line passes under another
                # marker; a line alone is not a reliable point estimate.
                value = 1 - (y - top) * (1 - low) / (bottom - top) if score >= 10 else None
                values.append("occluded" if value is None else value)
                checks.append((k, name, model, target, f, field, score, value))
            records.append((name, model, target, "digitized", f / 100, count, *values))
    return (
        pd.DataFrame(
            records, columns="dataset model target protocol fraction n_train".split() + SCORES
        ),
        pd.DataFrame(
            checks, columns="panel dataset model target pct metric support reading".split()
        ),
    )


def comparison_rows(text: str) -> list:
    """Separate the vanilla rows from methods and sensitivity studies."""
    result = []
    for line in text.splitlines():
        if re.match(r"\s*Vanilla\s*-\s*(?:CE|w/ augmentation)\s*\[(?:18|20)\]", line):
            values = [float(x) for x in re.findall(r"\b\d+\.\d+\b", line)]
            require(len(values) in (12, 16), "Unexpected baseline columns")
            result.append(np.array(values).reshape(-1, 4))
    require(len(result) == 2, "Expected two baseline rows on this page")
    return result


def reference_check(raw: bytes, readings: pd.DataFrame) -> pd.DataFrame:
    """Compare with and without post-processing without using tables as replacements."""
    rows = []
    for origin, p1, p2 in [("post", 9, 10), ("raw", 17, 18)]:
        baseline = comparison_rows(pdf_page(raw, p1, "-layout")) + comparison_rows(
            pdf_page(raw, p2, "-layout")
        )
        for k, amounts, points in zip(
            [8, 9, 10, 7], [[5, 10, 20, 50], [30, 50, 100], [10, 50, 100], [10, 50, 100]], baseline
        ):
            for pct, values in zip(amounts, points, strict=True):
                for metric, value in zip(SCORES[:3], values[:3]):
                    row = readings[
                        (readings.panel == k) & (readings.pct == pct) & (readings.metric == metric)
                    ]
                    require(len(row) == 1, "Missing expected figure column")
                    read = row.reading.iloc[0] * 100
                    rows.append((origin, k, pct, metric, read, value, read - value))
    return pd.DataFrame(
        rows, columns="protocol panel pct metric read_pct table_pct delta_pp".split()
    )


def displacement(pdf) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Digitize right curves and independently read the binary panels' mean caps."""
    settings = [
        ("BRATS", 5, 309, 455, "Im3", [100, 50, 20, 10, 5], 40, 279, 34, 404, 2, -10),
        ("KiTS", 5, 328, 766, "Im3", [100, 50, 20, 10, 5], 43, 296, 57, 681, 5, -35),
        ("ATLAS", 6, 345, 785, "Im2", [100, 50, 40, 30], 45, 311, 59, 698, 0, -9),
    ]
    rows, checks = [], []
    for name, page, w, h, tag, fractions, x0, x1, y0, y1, top, bottom in settings:
        image = panel_pixels(pdf, page, w, h, tag)
        labels = ["BG", "Kidney", "Tumor"] if name == "KiTS" else ["BG", "FG"]
        channel = [0, 2, 1] if name == "KiTS" else [0, 1]
        if name != "KiTS":
            ww, hh = (1684, 592) if name == "BRATS" else (651, 580)
            source = panel_pixels(pdf, page, ww, hh, "Im1")
        for j, f in enumerate(fractions):
            x = round(x0 + (x1 - x0) * (100 - f) / (80 if name == "ATLAS" else 100))
            for label, color in enumerate(channel):
                r = 6 if name == "ATLAS" else 5
                profile = (
                    (np.abs(image[:, x - r : x + r + 1] - COLORS[color]) <= 32).all(axis=2).sum(1)
                )
                ys = np.flatnonzero(profile >= profile.max() - 1)
                require(profile.max() >= 7 and len(ys) <= 22, "Ambiguous shift marker")
                value = top - (np.median(ys) - y0) * (top - bottom) / (y1 - y0)
                rows.append((name, f / 100, label, labels[label], value))
                if color != 1 or name == "KiTS":
                    continue
                if name == "BRATS":
                    xc, yc, step = [248, 523, 796, 1071, 1345][j], 145, 70 / 201
                else:
                    xc, yc, step = [106, 392][j % 2], 142 if j < 2 else 417, 26 / 197
                ends = []
                for rgb in [(77, 190, 238), (162, 20, 47)]:
                    local = source[yc - 68 : yc + 68, xc - 7 : xc + 8]
                    positions = np.where((local == rgb).all(axis=2))[0]
                    require(len(positions) > 0, "Missing mean cap")
                    ends.append((68 - np.median(positions)) * step)
                train, test = ends
                signed, absolute = test - train, abs(test) - abs(train)
                checks.append(
                    (
                        name,
                        f,
                        train,
                        test,
                        signed,
                        absolute,
                        value,
                        abs(signed - value),
                        abs(absolute - value),
                    )
                )
    return (
        pd.DataFrame(rows, columns="dataset fraction label class_name shift".split()),
        pd.DataFrame(
            checks,
            columns=(
                "dataset pct train_cap test_cap signed absolute right signed_error absolute_error"
            ).split(),
        ),
    )


def abdomen_table(page: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute class means from Table IX; AVG and AVGr are not separate classes."""
    blocks = {}
    for row in page.splitlines():
        for metric in ["DSC", "Sensitivity", "Precision"]:
            if not row.strip().startswith(metric + " "):
                continue
            nums = re.findall(r"\b\d+\.\d+\b", row)
            if len(nums) == 15:
                blocks.setdefault(metric, []).extend(map(float, nums))
    require(len(blocks) == 3 and all(len(v) == 45 for v in blocks.values()), "Incomplete Table IX")
    records, checks = [], []
    for metric, values in blocks.items():
        array = np.array(values).reshape(15, 3)
        for j, method in enumerate(["Vanilla", "Symmetric", "Asymmetric"]):
            for k, score in enumerate(array[:13, j], start=1):
                records.append((metric, method, k, int(k in RARE), score))
            for title, ids, index in [("all", range(13), 13), ("rare", [k - 1 for k in RARE], 14)]:
                mean = float(np.mean(array[list(ids), j]))
                checks.append(
                    (metric, method, title, mean, array[index, j], mean - array[index, j])
                )
    return (
        pd.DataFrame(records, columns="metric method index rare value_pct".split()),
        pd.DataFrame(checks, columns="metric method group mean_pct printed_pct delta_pp".split()),
    )


def inventory(raw: bytes) -> pd.DataFrame:
    """Transcribe Figure 11 labels, not heights or implied unrounded counts."""
    page = pdf_page(raw, 16, "-layout")
    require("26304.8" in page and "Fig. 11." in page, "Unexpected Figure 11 edition")
    ticks = [26304.8, 127.5, 59.9, 60.2, 10.1, 6.4, 654.3, 176.8, 38.3, 33.7, 13.8, 31.8, 1.8, 2.1]
    return pd.DataFrame(
        [
            (k, f"c{k}" if k else "BG", round(n * 10000), int(k in RARE))
            for k, n in enumerate(ticks)
        ],
        columns="index label count rare".split(),
    )


def focal_audit(image: np.ndarray) -> dict:
    """Compare RGB ink to Eqs. (10) and (12), without fitting loss parameters."""
    p = np.unique(np.r_[np.geomspace(0.0001, 0.1, 2001), np.linspace(0.1, 1.0, 24001)])
    result = {}
    for color, gamma in zip(COLORS[:3] + [(126, 47, 142)], [0, 1, 2, 4]):
        y, x = np.where((np.abs(image - color) < 20).all(axis=2))
        for j, (values, origin) in enumerate(zip(focal_shapes(p, gamma), [194, 850])):
            keep = (x >= origin) & (x <= origin + 497) & (y >= 49) & (y <= 547)
            keep &= ~((y < 224) & (x > origin + (202 if j == 0 else 361)))
            require(keep.sum() > 50, "Expected a visible focal curve")
            pts = np.c_[x[keep], y[keep]]
            path = np.c_[origin + 497 * p, 547 - 498 * values / (10 if j == 0 else 1)]
            dist = cKDTree(path).query(pts)[0]
            result[f"{'ce' if j == 0 else 'dsc'}_{gamma}"] = {
                "count": len(pts),
                "median_px": float(np.median(dist)),
                "p95_px": float(np.quantile(dist, 0.95)),
            }
    return result


def convert(source: Path, out: Path) -> dict:
    """Publish four recoverable input views and separate diagnostic tables."""
    raw = verified_bytes(source, DIGEST)
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf for the figure checks") from exc
    pdf = pypdf.PdfReader(BytesIO(raw))
    budget, marks = budget_table(pdf)
    comparison = reference_check(raw, marks)
    shift, sign = displacement(pdf)
    classes, avg = abdomen_table(pdf_page(raw, 17, "-layout"))
    rare = avg[(avg.metric == "DSC") & (avg.group == "rare")].set_index("method").mean_pct
    audit = focal_audit(panel_pixels(pdf, 14, 1490, 649, "Im1"))
    table = inventory(raw)
    weak = comparison.groupby("protocol").delta_pp.agg(lambda s: float(s.abs().mean())).to_dict()
    return publish(
        out,
        {
            "voxel_budget": budget,
            "marker_check": marks,
            "protocol_check": comparison,
            "voxel_delta": shift,
            "sign_check": sign,
            "voxel_counts": table,
            "rare_table": classes,
            "rare_check": avg,
            "voxel_focal": pd.DataFrame(
                {
                    "probability": np.unique(
                        np.r_[np.geomspace(0.0001, 0.05, 91), np.linspace(0.05, 1.0, 951)]
                    )
                }
            ),
        },
        {
            "paper": "voxelbias",
            "source": PDF,
            "sha256": DIGEST,
            "pypdf": pypdf.__version__,
            "scope": "Figures 1, 3-5: approximate raster readings. No logits recovered. "
            "Fig. 9: positive summands. Fig. 11: manual labels in units of 10000, rounded to 1000. "
            "Table IX: printed scores, not patient-level records.",
            "fraction": "Nominal amounts from panels plus case counts from Section V. "
            "KiTS uses the same stated case counts at each reported fraction.",
            "occluded": int(marks.reading.isna().sum()),
            "locations": len(marks),
            "protocol_mae_pp": weak,
            "protocol_limit": "Only visible entries; proximity does not identify post-processing.",
            "max_signed_residual": float(sign.signed_error.max()),
            "max_absolute_residual": float(sign.absolute_error.max()),
            "focal_pixel_distances": audit,
            "rare_mean_change_pp": float(rare.Asymmetric - rare.Vanilla),
            "table_ix_max_residual_pp": float(avg.delta_pp.abs().max()),
        },
    )


def main() -> None:
    """Use the exact author edition only."""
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
