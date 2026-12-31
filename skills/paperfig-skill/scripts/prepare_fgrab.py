"""Read calibrated vector paths from the pinned NeurIPS 2023 Fed-GraB main paper.

This is deliberately not a general PDF data extractor. The coordinate anchors, PDF
forms and trace order below apply only to the verified publication. No network I/O.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.grab_statistics import PID
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf"
DIGEST = "ed0f1310d26b800f90e2fb00ffa5025b3d7c71dbb61522aa58992c3fd85c5fb5"


@dataclass(frozen=True)
class PathMark:
    """One painted path in the Form's coordinate frame, after nested transforms."""

    index: int
    op: bytes
    color: tuple
    xy: np.ndarray


class Artwork:
    """Use the exact XObject topology of the verified main paper."""

    def __init__(self, payload: bytes):
        try:
            import pypdf
        except ImportError as exc:
            raise ValueError("The optional importer needs pypdf (tested with 7.4.2)") from exc
        self.version = pypdf.__version__
        self.reader = pypdf.PdfReader(BytesIO(payload))
        self.content = pypdf.generic.ContentStream

    def form(self, number: int) -> Any:
        """Locate a numbered figure form on physical pages 2, 8 or 9."""
        page = 2 if number < 3 else 8 if number < 10 else 9
        return self.reader.pages[page - 1]["/Resources"]["/XObject"][f"/Im{number}"].get_object()

    def marks(self, number: int) -> Iterator[PathMark]:
        """Track affine transforms, RGB states and endpoints for these particular paths."""
        matrix, stroke, fill = np.eye(3), (), ()
        stack, coords = [], []
        for j, (args, op) in enumerate(self.content(self.form(number), self.reader).operations):
            if op == b"q":
                stack.append((matrix, stroke, fill))
            elif op == b"Q":
                matrix, stroke, fill = stack.pop()
            elif op == b"cm":
                a, b, c, d, x, y = map(float, args)
                matrix = matrix @ np.array([[a, c, x], [b, d, y], [0, 0, 1]])
            elif op in (b"RG", b"SC"):
                stroke = tuple(map(float, args))
            elif op in (b"rg", b"sc"):
                fill = tuple(map(float, args))
            elif op in (b"m", b"l", b"c", b"re"):
                x, y = map(float, args[:2] if op == b"re" else args[-2:])
                coords.append((matrix @ [x, y, 1])[:2])
                if op == b"re":
                    w, h = map(float, args[2:])
                    coords.append((matrix @ [x + w, y + h, 1])[:2])
            elif op in (b"S", b"f", b"n", b"f*", b"B", b"s"):
                if coords and op != b"n":
                    yield PathMark(j, op, stroke if op == b"S" else fill, np.asarray(coords))
                coords = []

    def joined(self, number: int) -> list[np.ndarray]:
        """Rejoin contiguous pieces split by the PDF exporter at shared endpoints."""
        grouped = {}
        for mark in self.marks(number):
            if len(mark.xy) > 15:
                grouped.setdefault(mark.color, []).append(mark.xy)
        paths = []
        for segments in grouped.values():
            for a, b in zip(segments, segments[1:]):
                require(np.max(np.abs(a[-1] - b[0])) < 0.0002, "Discontinuous PDF path")
            paths.append(np.concatenate([segments[0], *(s[1:] for s in segments[1:])]))
        return paths

    def band_edges(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """The reverse halves of the two clipping polygons are the visible SD envelopes."""
        layer = self.form(4)["/Resources"]["/XObject"][f"/Fm{index}"]
        paths = []
        for args, op in self.content(layer, self.reader).operations:
            if op == b"m":
                paths.append([])
            if op in (b"m", b"l"):
                paths[-1].append(list(map(float, args)))
        upper, lower = [np.asarray(p[1507:3014][::-1])[:1502] for p in paths[::2]]
        return upper, lower


def _grid(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Only map to the discrete axis when each mark is close and distinctly ordered."""
    rounded = np.rint(values)
    require(
        np.max(np.abs(values - rounded)) <= tolerance and (np.diff(rounded) > 0).all(),
        "Ambiguous or repeated x coordinate",
    )
    return rounded.astype(int)


def _frame(rows: list, columns: str) -> pd.DataFrame:
    """Label the provenance of every exported row."""
    return pd.DataFrame(rows, columns=columns.split()).assign(basis="digitized")


def differences(art: Artwork) -> tuple[dict, dict]:
    """Extract Figure 1(b), Figure 4(a) and Figure 6(b) without filling iterations."""
    paths = [m.xy for m in art.marks(1) if len(m.xy) == 95]
    rows = []
    for name, p in zip(("Softmax", "Eqlv2-FL", "Ours"), paths, strict=True):
        x = (p[:, 0] - 236.697) * 1500 / (335.989 - 236.697)
        # Tick positions above and below zero are slightly asymmetric in this drawing.
        y = p[:, 1] - 134.874
        y = y * 2 / np.where(y >= 0, 158.390 - 134.874, 134.874 - 112.228)
        rows.extend((name, t, v) for t, v in zip(x, y) if 0 <= t <= 1500)
    trace = _frame(rows, "method iteration delta")
    rows, errors = [], {}
    for j, (name, path) in enumerate(zip(("Ours", "Eqlv2"), art.joined(4), strict=True), 1):
        v = path[1:]
        upper, lower = art.band_edges(j)
        require(len(v) == 1502 and np.allclose(path[0], path[1]), "Unexpected SD support")
        error = np.max(np.abs((upper + lower) / 2 - v))
        require(
            error < 0.0002 and np.max(np.abs(upper[:, 0] - lower[:, 0])) < 0.0003,
            "Band does not agree with mean",
        )
        errors[name] = float(error)
        x = (v[:, 0] - 30.80663) * 1500 / 215.2719
        y = (v[:, 1] - 134.361) / 35.8786
        sd = (upper[:, 1] - lower[:, 1]) / (2 * 35.8786)
        require((sd >= 0).all(), "Inverted standard deviation band")
        rows.extend((name, t, m, s) for t, m, s in zip(x, y, sd) if 0 <= t <= 1500.0001)
    band = _frame(rows, "method iteration delta sd")
    rows = []
    offsets = [288.1439, 231.3153, 174.4868, 117.6582, 60.8297]
    for name, z, p in zip(PID, offsets, art.joined(11), strict=True):
        require(np.allclose(p[-1], p[-2]), "Unexpected endpoint")
        x = _grid((p[:-1, 0] - 57.83273) / 0.324979, 0.002)
        y = (p[:-1, 1] - z) / 8.192
        rows.extend((name, t, v) for t, v in zip(x, y))
    pid = _frame(rows, "method iteration delta")
    return {"grab_trace": trace, "grab_clients": band, "grab_pid": pid}, {
        "band_max_abs_midpoint_error_form_units": errors,
        "pid_retained_vertices": pid.groupby("method").size().to_dict(),
        "support": "Figures 1(b) and 4(a) use calibrated x positions within 0 to 1500, not log IDs. Figure 6(b) omits simplified path points.",
    }


def diagnostics(art: Artwork) -> tuple[dict, dict]:
    """Keep separate axes, their actual support and the original distance scale."""
    rows = []
    paths = [m.xy for m in art.marks(5) if len(m.xy) > 12]
    for i, (r, p) in enumerate(zip((100, 50, 10) * 2, paths, strict=True)):
        metric = "recall" if i < 3 else "distance"
        x = _grid((p[1:, 0] - 29.341) / 1.0514, 0.112)
        y = (p[1:, 1] - 27.166) / 143.691
        if metric == "distance":
            y = y * 5
        else:
            require(y.max() <= 1.000004 and y.min() >= 0, "Unexpected tail axis")
            y = np.minimum(y, 1)
        rows.extend((r, t, metric, v) for t, v in zip(x, y))
    prior = _frame(rows, "ratio round metric value")
    rows = []
    for name, p in zip(("Global-SGB", "Local-SGB"), art.joined(6), strict=True):
        # The first endpoint hits the lower clipping boundary, not a measured round.
        require(abs(p[0, 1] - 31.486) < 0.001, "Unexpected clip boundary")
        x = _grid((p[1:, 0] - 38.723) / 0.430826, 0.223)
        y = 0.2 + (p[1:, 1] - 41.744) * 0.2 / 41.031
        rows.extend((name, t, v, 10) for t, v in zip(x, y))
    scope = _frame(rows, "method round accuracy ratio")
    ends = prior.groupby(["metric", "ratio"])["round"].max()
    last = scope.pivot(index="round", columns="method", values="accuracy").dropna().iloc[-1]
    return {"grab_prior": prior, "grab_scope": scope}, {
        "prior_last_round": {f"{k}_{r}": int(t) for (k, r), t in ends.items()},
        "max_distance_published_scale": float(prior.loc[prior.metric == "distance", "value"].max()),
        "recall_roundoff": "Only axis overshoot <= 0.000004 at one is clipped.",
        "scope_last_round": int(last.name),
        "scope_accuracies": last.to_dict(),
    }


def mounting(art: Artwork) -> tuple[dict, dict]:
    """Use approximate stroke heights, not invented integer training counts."""
    marks = list(art.marks(7))
    columns = [m.xy for m in marks if m.op == b"S" and m.color == (0.6, 0.4, 0.2)]
    base, ours = [m.xy[1:] for m in marks if len(m.xy) == 11]
    require(len(columns) == 10 and np.allclose(base[:, 0], ours[:, 0]), "Unaligned classes")
    centers = np.array([a[:, 0].mean() for a in columns])
    require(np.allclose(centers, base[:, 0], atol=0.02), "Bars do not match class marks")
    counts = [(c[:, 1].max() - 23.912) * 250 / 143.8915 for c in columns]
    a, b = [(p[:, 1] - 23.912) / 143.8915 for p in (base, ours)]
    labels = _frame(list(zip(range(10), counts, a, b)), "label count baseline proposed")
    marks = list(art.marks(8))
    centers = [
        m.xy.mean(axis=0) for m in marks if m.op == b"f" and len(m.xy) == 4 and m.index != 475
    ]
    (reference,) = [m.xy[0, 1] for m in marks if m.index == 535]
    require(
        len(centers) == 10 and np.allclose(np.diff(np.array(centers)[:, 0]), 20.8208, atol=0.002),
        "Check the suffix positions",
    )
    dpa = 0.7 + (reference - 37.9923) * 0.08 / 143.5911
    rows = [(i, 9, 0.7 + (y - 37.9923) * 0.08 / 143.5911, dpa) for i, (_, y) in enumerate(centers)]
    suffix = _frame(rows, "first last accuracy dpa")
    return {"grab_class": labels, "grab_suffix": suffix}, {
        "bar_caution": "Stroke tops calibrated to the zero tick. Border widths and small strokes preclude exact counts.",
        "dpa": float(dpa),
        "max_static_suffix": float(suffix.accuracy.max()),
        "max_static_first": int(suffix.accuracy.idxmax()),
    }


def ablations(art: Artwork) -> dict:
    """Keep signed targets and the actual uneven imbalance grid, never interpolating."""
    marks = list(art.marks(10))
    (baseline,) = [m.xy[0, 1] for m in marks if m.index == 180]
    (path,) = [m.xy[1:] for m in marks if len(m.xy) == 14]
    targets = _grid((path[:, 0] - 129.219) / 5.3921, 0.001)
    reference = 0.8 + (baseline - 82.684) * 0.05 / 47.93
    rows = [(t, 0.8 + (v - 82.684) * 0.05 / 47.93, reference) for t, v in zip(targets, path[:, 1])]
    target = _frame(rows, "target accuracy fedavg")
    rows = []
    paths = [m.xy[1:] for m in art.marks(12) if len(m.xy) == 14]
    for name, p in zip(("Fed-GraB", "FedNova", "FedAvg"), paths, strict=True):
        x = _grid((p[:, 0] - 74.405) / 4.4924 + 10, 0.028)
        y = 0.8 + (p[:, 1] - 55.193) * 0.05 / 51.342
        rows.extend((name, t, v) for t, v in zip(x, y))
    return {"grab_target": target, "grab_sweep": _frame(rows, "method ratio accuracy")}


def candidates(pdf: bytes, sweep: pd.DataFrame) -> pd.DataFrame:
    """Show all Table 1 candidates, not a post-hoc choice of concentration."""
    page = pdf_page(pdf, 7, "-layout").split("Table 1:")[0]
    common = sorted(set(sweep.ratio) & {10, 50, 100})
    require(common == [50], "Unexpected overlap with Table 1")
    rows = []
    for method in ("FedAvg", "FedNova", "Fed-GraB"):
        curves = sweep[(sweep.ratio == 50) & (sweep.method == method)]
        require(len(curves) == 1, "Missing imbalance setting")
        estimate = float(curves.accuracy.iloc[0])
        lines = [s for s in page.splitlines() if s.strip().startswith(method + " ")]
        for concentration, line in zip([1.0, 0.5], lines, strict=True):
            scores = re.findall(r"(\d\.\d{3})\s*±\s*(\d\.\d{3})", line)
            require(len(scores) == 3, "Unexpected Table 1 format")
            value, spread = map(float, scores[1])
            rows.append(
                (
                    method,
                    50,
                    concentration,
                    estimate,
                    value,
                    spread,
                    100 * (estimate - value),
                    "unconfirmed",
                )
            )
    return pd.DataFrame(
        rows,
        columns="method ratio alpha_candidate digitized table_mean table_plus_minus difference_pp matched_protocol".split(),
    )


def convert(source: Path, out: Path) -> dict:
    """Write the nine quantitative panels and an explicitly conditional table check."""
    payload = verified_bytes(source, DIGEST)
    art = Artwork(payload)
    tables, report = differences(art)
    for extractor in (diagnostics, mounting):
        more, metadata = extractor(art)
        tables.update(more)
        report.update(metadata)
    tables.update(ablations(art))
    tables["table_candidates"] = candidates(payload, tables["grab_sweep"])
    report.update(
        url=PDF,
        source_sha256=DIGEST,
        pypdf=art.version,
        kind="Published vector coordinates, not raw logs or new training",
        excluded="Figure 2: no quantitative color scale. Figure 5(c): conceptual illustration.",
        ratios=tables["grab_sweep"].ratio.unique().tolist(),
        candidate_limit="Table 1 and Figure 6(c) share IF=50 only; the concentration is not established.",
    )
    return publish(out, tables, report)


def main() -> None:
    """Require an existing, verified local PDF and a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        report = convert(args.pdf, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
