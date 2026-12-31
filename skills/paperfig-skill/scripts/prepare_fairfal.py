"""Recover the published FairFAL vector panels, not unreported per-seed logs."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.fal_compare import METHODS, compare_curves
from paperfig.fal_panels import client_grid
from paperfig.fal_statistics import acquisition_curves, selector_curves
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://arxiv.org/pdf/2603.10341"
DIGEST = "0a55debaece7f4aafb12a7219ba2953c06830c0ae7372bcf739b475183e612cb"
IMPLEMENTATION = (
    "https://github.com/chenchenzong/FairFAL/tree/ca14e07bad60c1d1d29a5cb1d6bc8ff81269e87e"
)
DATASETS = ("FMNIST", "CIFAR-10", "CIFAR-100")
CONFIGS = ((0.1, 1), (100.0, 1), (0.1, 20), (100.0, 20))
SHARED = {"Ours", "IFAL", "LoGo", "KAFAL", "Random"}
# First tick and step in percentage points for each printed panel, by PDF Form.
TICKS = {
    1: [(55, 5), (60, 5), (40, 5), (40, 5)],
    2: [(20, 10), (20, 10), (10, 10), (10, 10)],
    3: [(80, 2), (40, 5), (10, 5)],
    4: [(78, 2), (40, 5), (15, 5)],
    11: [(40, 5), (40, 5)],
    12: [(35, 10), (40, 10)],
    15: [(40, 5), (40, 5)],
    16: [(35, 5), (35, 5)],
}
LINE = re.compile(r"^([0-9.+-]+) ([0-9.+-]+) ([ml])$")


def path_segments(lines: list[str]) -> Iterator[tuple[int, np.ndarray]]:
    """Read only contiguous move and line commands in the pinned matplotlib forms."""
    i = 0
    while i < len(lines):
        first = LINE.fullmatch(lines[i])
        if first is None or first[3] != "m":
            i += 1
            continue
        start = i
        vertices = [(float(first[1]), float(first[2]))]
        i += 1
        while i < len(lines) and (item := LINE.fullmatch(lines[i])) and item[3] == "l":
            vertices.append((float(item[1]), float(item[2])))
            i += 1
        yield start, np.array(vertices)


def read_form(doc, number: int) -> list[str]:
    """Read one original vector form, not the surrounding page or table text."""
    page = next(p for n, p in [(1, 3), (2, 4), (6, 7), (10, 13), (14, 16), (18, 17)] if number <= n)
    obj = doc.pages[page - 1]["/Resources"]["/XObject"][f"/Im{number}"]
    require(obj["/Subtype"] == "/Form", "Expected a vector graphic")
    return obj.get_data().decode("latin1").splitlines()


def line_panels(doc, number: int) -> np.ndarray:
    """Calibrate every ordinate against its own grid, keeping unlabelled envelopes."""
    lines = read_form(doc, number)
    grid = {}
    curves = []
    bands = []
    for start, path in path_segments(lines):
        if (
            len(path) == 2
            and path[1, 0] - path[0, 0] > 160
            and path[0, 0] > 44
            and lines[start + 3] == "S"
        ):
            grid.setdefault(round(path[0, 0]), []).append(path[0, 1])
        elif len(path) == 9:
            curves.append(path)
        elif len(path) == 20:
            bands.append(path)
    settings = TICKS[number if number in TICKS else number - 2]
    count = 4 if number == 1 else 6 if number == 2 else 12 if number < 7 else 10
    require(
        len(grid) == len(settings) and len(curves) == len(settings) * count, "Unexpected curves"
    )
    mean = np.stack(curves).reshape(len(grid), count, 9, 2)
    values = mean[..., None, :]
    if number != 2:
        require(len(bands) == len(curves), "Missing printed uncertainty bands")
        # A polygon starts at upper[0], follows low[0:9], doubles back on high[8:0].
        areas = np.stack(bands).reshape(len(grid), count, 20, 2)
        values = np.stack([mean, areas[:, :, 1:10], areas[:, :, 19:10:-1]], axis=3)
    for j, ((first, step), (origin, ticks)) in enumerate(zip(settings, grid.items(), strict=True)):
        # The last two horizontal strokes are the bottom and top spines.
        y = np.array(ticks[:-2])
        require(len(y) >= 3 and np.ptp(np.diff(y)) < 0.0001, "Uneven y ticks")
        x = values[j, 0, :, 0, 0]
        require(
            x[0] > origin and np.all(np.diff(x) > 0) and np.ptp(np.diff(x)) < 0.0001,
            "Unexpected budget axis",
        )
        require(np.max(np.abs(x[:, None] - values[j, ..., 0])) < 0.0001, "Mismatched x coordinates")
        values[j, ..., 1] = first + (values[j, ..., 1] - y[0]) * step / np.diff(y).mean()
    output = values[..., 1]
    if number != 2:
        require(
            np.max(np.abs(output[..., 0] - output[..., 1:].mean(axis=-1))) < 2e-6,
            "Mismatched mean and printed envelope",
        )
    return output


def _bubble_counts(lines: list[str], rho: int) -> tuple[np.ndarray, float]:
    """Map rendered circle centers to ticks and calibrate area using total training size."""
    paths = list(path_segments(lines))
    axes = np.array([v[0] for _, v in paths if len(v) == 2])
    require(axes.shape == (24, 2), "Unexpected tick layout")
    x, y = axes[:10, 0], axes[10:20, 1]
    area = np.zeros((10, 10))
    for start, point in paths:
        if len(point) != 1:
            continue
        require(
            all(s.endswith(" c") for s in lines[start + 1 : start + 9]), "Expected circular marker"
        )
        cx, by = point[0]
        rx, cy = map(float, lines[start + 2].split()[-3:-1])
        row, col = int(np.argmin(abs(x - cx))), int(np.argmin(abs(y - cy)))
        require(
            abs(x[row] - cx) < 0.0001 and abs(y[col] - cy) < 0.0001 and not area[row, col],
            "Off-grid or duplicate client label",
        )
        require(rx > cx and abs((rx - cx) - (cy - by)) < 0.0001, "Noncircular marker")
        area[row, col] = 4 * (rx - cx) ** 2
    totals = class_totals(rho)
    value = area * totals.sum() / area.sum()
    result = np.rint(value).astype(int)
    residual = float(np.max(abs(value - result)))
    require(
        residual < 0.001 and np.array_equal(result.sum(axis=0), totals), "Unexpected class margins"
    )
    require(np.ptp(result.sum(axis=1)) <= 1, "Client quotas differ")
    return result, residual


def class_totals(rho: int) -> np.ndarray:
    """Use CIFAR-10 training counts and the author's per-class truncation rule."""
    return np.array([int(5000 * (1 / rho) ** (k / 9)) for k in range(10)])


def client_tables(doc, verify: bool) -> tuple:
    """Record all zero cells and optionally check independently generated margins."""
    rows = []
    checks = []
    for j, (a, r) in enumerate(CONFIGS):
        matrix, residual = _bubble_counts(read_form(doc, 7 + j), r)
        check = {
            "alpha": a,
            "rho": r,
            "calibration_residual": residual,
            "total": int(matrix.sum()),
            "nonzero": int(np.count_nonzero(matrix)),
        }
        if verify:
            from fairfal_partition import allocate

            for warmup, name in [(True, "with_flip"), (False, "without_flip")]:
                other = allocate(class_totals(r), a, warmup=warmup)
                delta = np.abs(matrix - other)
                check[name] = {
                    "matching": int((delta == 0).sum()),
                    "max_gap": int(delta.max()),
                    "sum_absolute": int(delta.sum()),
                }
        checks.append(check)
        for (client, label), count in np.ndenumerate(matrix):
            rows.append((a, r, client, label, count))
    data = pd.DataFrame(rows, columns="alpha rho client label count".split())
    client_grid(data)
    return data, checks


def read_strategy(doc, raw: bytes) -> tuple:
    """Compare Fig. 1 directions, not mean curve areas against seed-level HL estimates."""
    data = []
    for (a, r), curves in zip(CONFIGS, line_panels(doc, 1)):
        for j, curve in enumerate(curves):
            for k, (value, lo, hi) in enumerate(curve):
                data.append(
                    (
                        a,
                        r,
                        ["Entropy", "Coreset"][j // 2],
                        "GL"[j % 2],
                        "digitized",
                        (k + 1) / 20,
                        value / 100,
                        lo / 100,
                        hi / 100,
                    )
                )
    frame = pd.DataFrame(
        data, columns="alpha rho strategy selector seed fraction accuracy low high".split()
    )
    _, _, stats = selector_curves(frame)
    pairs = {
        (p["alpha"], p["rho"], p["strategy"]): p["mean_local_minus_global"] for p in stats["pairs"]
    }
    lines = pdf_page(raw, 3, "-layout").splitlines()
    pattern = r"\(([GL]),\s+(\d\.\d),\s+(\d\.\d+),\s+(\d+) pp\)"
    checks = []
    for line in lines:
        fixed = " ".join(line.split())
        cells = re.findall(pattern, fixed)
        if not cells:
            continue
        hit = re.search(r"\((0\.1|100), (1|20)\)", fixed)
        require(hit is not None and len(cells) == 2, "Invalid Table 1 cell")
        a, r = float(hit[1]), int(hit[2])
        for method, (winner, share, p, hl) in zip(["Entropy", "Coreset"], cells):
            gap = pairs[a, r, method]
            checks.append(
                (
                    a,
                    r,
                    method,
                    winner,
                    float(share),
                    float(p),
                    float(hl),
                    gap,
                    (gap > 0) == (winner == "L"),
                )
            )
    require(len(checks) == 8, "Missing Table 1 rows")
    return frame, pd.DataFrame(
        checks,
        columns="alpha rho strategy printed_winner printed_positive printed_p printed_hl mean_area_delta_L_minus_G direction_agrees".split(),
    )


def read_groups(doc) -> tuple:
    """Keep Figure 2 cumulative proportions, without asserting their first-cycle origin."""
    data = []
    for (a, r), curves in zip(CONFIGS, line_panels(doc, 2)):
        for j, curve in enumerate(curves):
            for k, (value,) in enumerate(curve):
                data.append(
                    (
                        a,
                        r,
                        "GL"[j % 2],
                        "digitized",
                        k + 1,
                        ["Majority", "Intermediate", "Minority"][j // 2],
                        "cumulative_share",
                        value / 100,
                    )
                )
    frame = pd.DataFrame(data, columns="alpha rho selector seed cycle group basis value".split())
    _, _, report = acquisition_curves(frame)
    return frame, report


def comparison_grid(doc, start: int, axis: str, levels: tuple) -> tuple:
    """Fold common G/L references only after verifying equality of all three paths."""
    rows = []
    repeat_residuals = []
    names = METHODS if axis == "dataset" else tuple(m for m in METHODS if m not in ("LC", "Margin"))
    for i in range(2):
        upper = line_panels(doc, start + i)
        lower = line_panels(doc, start + i + 2)
        for j, (group_g, group_l) in enumerate(zip(upper, lower, strict=True)):
            a, level = (
                ((0.1, 100.0)[i], levels[j]) if axis == "dataset" else ((0.1, 100.0)[j], levels[i])
            )
            for name, global_curve, local_curve in zip(names, group_g, group_l, strict=True):
                series = (("G", global_curve), ("L", local_curve))
                if name in SHARED:
                    repeat_residuals.append(float(np.max(np.abs(global_curve - local_curve))))
                    series = (("shared", global_curve),)
                for selector, curve in series:
                    for k, (value, lo, hi) in enumerate(curve):
                        rows.append(
                            (
                                a,
                                20,
                                level,
                                name,
                                selector,
                                "digitized",
                                (k + 1) / 20,
                                value / 100,
                                lo / 100,
                                hi / 100,
                            )
                        )
    require(max(repeat_residuals) < 2e-6, "Do not collapse distinct reference series")
    return pd.DataFrame(
        rows,
        columns=("alpha rho " + axis + " method selector seed fraction accuracy low high").split(),
    ), max(repeat_residuals)


def printed_table(raw: bytes, curves: pd.DataFrame) -> pd.DataFrame:
    """Cross-check all 456 values in Tables 5 and 6 at their four printed budgets."""
    table = curves.set_index(["alpha", "dataset", "method", "selector", "fraction"]).accuracy
    keys = [("Random", "shared")]
    keys.extend(
        (k, s)
        for k in ("Entropy", "Margin", "LC", "Coreset", "BADGE", "GCNAL", "ALFA-Mix")
        for s in "GL"
    )
    keys.extend((k, "shared") for k in ("KAFAL", "LoGo", "IFAL", "Ours"))
    checks = []
    for page, alpha in [(14, 0.1), (15, 100.0)]:
        text = pdf_page(raw, page, "-layout").split(f"Table {page - 9}.")[0]
        rows = [re.findall(r"\b[0-9]{2}\.[0-9]{2}\b", line) for line in text.splitlines()]
        cells = [row for row in rows if len(row) == 12]
        require(
            len(cells) == len(keys) and "FairFAL" in text and "ALFA-Mix" in text,
            "Unexpected appendix table",
        )
        for (name, selector), values in zip(keys, cells):
            for j, value in enumerate(values):
                dataset = DATASETS[j // 4]
                f = (15, 25, 35, 45)[j % 4] / 100
                v = float(table.loc[alpha, dataset, name, selector, f]) * 100
                delta = v - float(value)
                checks.append(
                    (
                        page - 9,
                        alpha,
                        dataset,
                        name,
                        selector,
                        f,
                        v,
                        float(value),
                        delta,
                        abs(delta) < 0.005001,
                    )
                )
    return pd.DataFrame(
        checks,
        columns="table alpha dataset method selector fraction figure_pct printed_pct gap_pp rounding_compatible".split(),
    )


def cross_figure(selectors: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Test whether nominally identical CIFAR-10 series in Figs. 1 and 3 coincide."""
    keys = ["alpha", "rho", "method", "selector", "fraction"]
    columns = [*keys, "accuracy", "low", "high"]
    left = selectors.loc[selectors.rho == 20].rename(columns={"strategy": "method"})
    right = benchmark.loc[
        (benchmark.dataset == "CIFAR-10") & benchmark.method.isin(["Entropy", "Coreset"])
    ]
    matched = left[columns].merge(
        right[columns], on=keys, how="outer", validate="one_to_one", suffixes=("_one", "_three")
    )
    require(len(matched) == 72 and not matched.isna().any().any(), "Missing matching curves")
    for key in ("accuracy", "low", "high"):
        matched[key + "_gap_pp"] = 100 * (matched[key + "_one"] - matched[key + "_three"])
    return matched


def convert(source: Path, out: Path, *, replay: bool = False) -> dict:
    """Write six plotting inputs and keep comparisons distinct from observations."""
    raw = verified_bytes(source, DIGEST)
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf to inspect vector panels") from exc
    doc = pypdf.PdfReader(BytesIO(raw))
    selectors, auc = read_strategy(doc, raw)
    groups, composition = read_groups(doc)
    clients, counts = client_tables(doc, replay)
    tables = {
        "fal_selectors": selectors,
        "fal_groups": groups,
        "fal_clients": clients,
        "direction_check": auc,
    }
    repeated = {}
    for name, start, axis, levels in [
        ("fal_benchmark", 3, "dataset", DATASETS),
        ("fal_optimizer", 11, "optimizer", ("FedProx", "SCAFFOLD")),
        ("fal_population", 15, "clients", (5, 20)),
    ]:
        data, residual = comparison_grid(doc, start, axis, levels)
        compare_curves(data, name)
        tables[name] = data
        repeated[name] = residual
    cross = printed_table(raw, tables["fal_benchmark"])
    tables["benchmark_check"] = cross
    contrast = cross_figure(selectors, tables["fal_benchmark"])
    tables["cross_figure"] = contrast
    runtime = None
    if replay:
        import torch

        runtime = torch.__version__
    return publish(
        out,
        tables,
        {
            "paper": "factive",
            "source": PDF,
            "sha256": DIGEST,
            "pypdf": pypdf.__version__,
            "implementation": IMPLEMENTATION,
            "torch": runtime,
            "numpy": np.__version__,
            "scope": "Vector marks in Figures 1-6. Individual accuracies, sample identities and repeated runs were not recovered.",
            "band": "Printed coordinates only. No SD, SEM or confidence level assumed.",
            "area": "Accuracy percentage points times labeled-data percentage points. Compare only the direction against Table 1, not its HL effect.",
            "direction_matches": int(auc.direction_agrees.sum()),
            "composition": composition,
            "counts": counts,
            "partition": "Calibrated from area and CIFAR-10 training size. Optional replay uses seed 0, with and without per-image RandomHorizontalFlip draws.",
            "repeated_band_max_gap_pp": repeated,
            "table_matches": int(cross.rounding_compatible.sum()),
            "table_rows": len(cross),
            "table_max_gap_pp": float(cross.gap_pp.abs().max()),
            "fig1_vs_fig3_max_gap_pp": contrast.groupby("method")
            .accuracy_gap_pp.agg(lambda values: float(values.abs().max()))
            .to_dict(),
            "cross_figure_limit": "Identical panel labels do not guarantee identical training runs.",
        },
    )


def main() -> None:
    """Use exactly the author edition and an unused output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also check Fig. 4 using an optional CPU torch installation",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.pdf, args.out, replay=args.replay), indent=2))
    except (ValueError, OSError, KeyError, IndexError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
