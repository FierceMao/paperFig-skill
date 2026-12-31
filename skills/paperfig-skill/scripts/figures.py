"""Render one experiment table with a project style or named presets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from paperfig.atlas import STYLE_FILE, load_atlas
from paperfig.comparison import plot_ablation, plot_ranks
from paperfig.compare import write_comparison
from paperfig.data import load_csv, require
from paperfig.sources import SOURCE_PLOTS
from paperfig.predictions import plot_predictions
from paperfig.spatial import plot_overlap, plot_spatial
from paperfig.style import PRESETS, Look, add_style_args, read_style, resolve
from paperfig.tail import plot_tail
from paperfig.trends import plot_trends


PLOTS = {
    key: fn
    for fn, keys in [
        (plot_spatial, ("samples", "marginal", "boundary")),
        (plot_overlap, ("overlap",)),
        (plot_ablation, ("ablation",)),
        (plot_ranks, ("rankmap", "cd", "holm")),
        (plot_trends, ("learning", "sensitivity", "budget")),
        (plot_predictions, ("pr", "roc", "confusion", "calibration")),
        (plot_tail, ("tail", "shot")),
    ]
    for key in keys
}
PLOTS.update(SOURCE_PLOTS)


def render(
    kind: str,
    source: Path,
    out: Path,
    context: str,
    ref: str = "",
    demo: bool = False,
    formats: tuple = ("svg", "pdf", "png"),
    *,
    look: Look | None = None,
    preview: bool = False,
) -> None:
    """Validate a table and isolate the caller's figures and Matplotlib settings."""
    require(kind in PLOTS, f"Unknown figure type: {kind}")
    if kind not in (
        "pblo_significance",
        "pairwise",
        "climb_runtime",
        "diversity",
        "phoneme_diversity",
        "climb_fone_time",
        "climb_bac_time",
        "sensitivity",
        "holm",
        "ablation",
        "posthoc_pair",
        "type_ranks",
        "nb_outcomes",
    ):
        require(not ref, f"{kind} uses a fixed design; omit --reference")
    require(bool(context.strip()), "Identify dataset, split and measurement unit")
    require(not out.exists(), f"Use a new output directory, already exists: {out}")
    require(set(formats) <= {"svg", "pdf", "png"} and bool(formats), "Invalid formats")
    data = load_csv(source, kind, demo)
    look = look or resolve(kind)
    atlas = load_atlas(STYLE_FILE)
    meta = atlas["styles"][kind]
    before = set(plt.get_fignums())
    with mpl.rc_context(look.rc()):
        try:
            fig, note, stats = PLOTS[kind](data, kind, ref, look)
            fig.set_size_inches(fig.get_size_inches() * look.spec["scale"])
            if demo:
                fig.text(
                    0.99,
                    1.015,
                    "DEMO",
                    ha="right",
                    va="bottom",
                    color=look.spec["ink"],
                    fontsize="small",
                    weight="bold",
                )
            out.mkdir(exist_ok=False, parents=True)
            for fmt in formats:
                fig.savefig(
                    out / f"{kind}.{fmt}",
                    dpi=look.spec["dpi"],
                    bbox_inches="tight",
                    pad_inches=0.055,
                )
            if preview:
                width, height = fig.get_size_inches()
                fig.savefig(
                    out / "preview.png",
                    dpi=min(1060 / width, 660 / height, 165),
                    bbox_inches="tight",
                    pad_inches=0.055,
                )
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
    settings = json.dumps(look.spec, ensure_ascii=False, indent=2)
    (out / "style.json").write_text(settings + "\n", encoding="utf-8")
    caption = (
        "【模拟数据，仅供选图】" if demo else ""
    ) + f"图 1. {meta['name']}。{context}。{note}"
    (out / "caption.md").write_text(caption + "\n", encoding="utf-8")
    record = {
        "kind": kind,
        "demo": demo,
        "palette_mode": "source"
        if look.source_colors(kind) and not look.spec["roles"] and not look.spec["series"]
        else "restyled"
        if kind in SOURCE_PLOTS
        else "general",
        "context": context,
        "source": source.name,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rows": len(data),
        "reference": ref,
        "font": look.family,
        "statistics": stats,
        "style": meta,
        "appearance": look.spec,
        "formats": list(formats),
        "python": sys.version.split()[0],
        "matplotlib": mpl.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "papers": {key: atlas["papers"][key] for key, _ in meta["sources"]},
    }
    (out / "audit.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def main() -> None:
    """Render one table without changing any source files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=sorted(PLOTS))
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--context", required=True, help="Data source, evaluation split, metric and unit"
    )
    parser.add_argument(
        "--reference", default="", help="Control method, full variant, baseline x, or a documented distance convention"
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--compare",
        choices=["palettes", "themes"],
        help="Render an offline side-by-side preset comparison",
    )
    add_style_args(parser)
    args = parser.parse_args()
    try:
        config = read_style(args.style, PLOTS)
        options = {"theme": args.theme, "palette": args.palette}
        if args.compare:
            axis = args.compare[:-1]
            require(not options[axis], f"Remove --{axis} when comparing {args.compare}")
            require(not args.out.exists(), f"Use a new output directory: {args.out}")
            names = list(PRESETS[args.compare])
            for name in names:
                options[axis] = name
                look = resolve(args.kind, config, **options)
                render(
                    args.kind,
                    args.csv,
                    args.out / name,
                    args.context,
                    args.reference,
                    args.demo,
                    look=look,
                )
            write_comparison(args.out, args.compare, names)
        else:
            look = resolve(args.kind, config, **options)
            render(
                args.kind, args.csv, args.out, args.context, args.reference, args.demo, look=look
            )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print((args.out / "index.html" if args.compare else args.out).resolve())


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
