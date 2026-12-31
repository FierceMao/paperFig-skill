"""Run the section 3.3 simulation or the Appendix B.2 Phoneme study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.diversity_study import (
    COLUMNS,
    DISTANCE_GRID,
    RATIO_GRID,
    REAL_GRID,
    phoneme_trial,
    uniform_task,
)
from source_inputs import publish, verified_bytes

SOURCE = "https://github.com/artefactory/smote_strategies_study/blob/476f902a7aafbea99432d0ac5de95509e2ff275a/validation/distances_experiments.py"
DATA = "https://raw.githubusercontent.com/jbrownlee/Datasets/d20fcb6402ae34e653d4513b00f39257bb37ed7f/phoneme.csv"
PHONEME = "eacbb9f7a2b2135d067bff28ed7b9adb760f61f5e91f375f91e22e7e42ace24d"


def observed(path: Path, seed: int) -> tuple[dict, dict]:
    """Recreate the equal split before any interpolation or measurement."""
    raw = pd.read_csv(BytesIO(verified_bytes(path, PHONEME, csv=True)), header=None)
    positive = raw.loc[raw[5] == 1, :4].to_numpy(float)
    require(raw.shape == (5404, 6) and positive.shape == (1586, 5), "Unexpected Phoneme version")
    rows = [
        row for n in REAL_GRID for i in range(100) for row in phoneme_trial(positive, seed, n, i)
    ]
    table = pd.DataFrame(rows, columns=COLUMNS)
    return {"phoneme_diversity": table}, {
        "dataset": DATA,
        "sha256_lf": PHONEME,
        "observed_rows": len(raw),
        "positive_rows": len(positive),
        "repeated_vectors": len(positive) - len(np.unique(positive, axis=0)),
        "protocol": "Figure 2: raw five features, label 1; 100 disjoint-half trials per size. n is the half size, m=n.",
        "ties": "Exclude center ID only. Resolve distance ties by position in the shuffled half.",
        "estimands": "The author script averages per-repeat ratios. Appendix B refers back to the ratio of means. Retain both distances.",
    }


def simulation(seed: int, jobs: int) -> tuple[dict, dict]:
    """Recreate both source settings and the explicit two-dimensional control."""
    grid = sorted(set(DISTANCE_GRID) | set(RATIO_GRID), reverse=True)
    tasks = [(seed, n, i, 2) for n in grid for i in range(75)]
    tasks.extend((seed, n, i, 1) for n in DISTANCE_GRID for i in range(100))
    split = len(grid) * 75
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            trials = list(pool.map(uniform_task, tasks, chunksize=2))
    else:
        trials = list(map(uniform_task, tasks))
    square = pd.DataFrame(itertools.chain.from_iterable(trials[:split]), columns=COLUMNS)
    line = pd.DataFrame(itertools.chain.from_iterable(trials[split:]), columns=COLUMNS)
    tables = {
        "diversity": square[square.n.isin(RATIO_GRID)].sort_values("n", kind="stable"),
        "absolute_distance": line,
        "absolute_distance_control": square[square.n.isin(DISTANCE_GRID)].sort_values(
            "n", kind="stable"
        ),
    }
    return tables, {
        "protocol": "Figure 1: uniform square [-3,3]^2, 75 repeats; Figure 3 author code: uniform line [-3,3], 100 repeats. m=1000.",
        "control": "Additional Figure 3 grid evaluated under section 3.3 in 2D, 75 repeats; never pool with the author-code series.",
        "design": "Within each trial, share originals and reference across rules but sample centers, neighbor IDs and weights independently. In 1D the extra independent reference is not part of the absolute-distance estimand.",
    }


def main() -> None:
    """Validate explicit input and publish a complete, self-describing run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--uniform", action="store_true", help="Full simulation; may take several minutes."
    )
    mode.add_argument(
        "--phoneme", type=Path, help="Pinned phoneme.csv, not a user-supplied dataset."
    )
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument(
        "--jobs", type=int, default=1, choices=range(1, 9), help="Workers for --uniform only."
    )
    args = parser.parse_args()
    try:
        require(args.seed >= 0, "Seed must be nonnegative")
        require(not args.out.exists(), "Choose a new directory for this run")
        require(args.uniform or args.jobs == 1, "Only --uniform uses --jobs")
        tables, report = (
            simulation(args.seed, args.jobs) if args.uniform else observed(args.phoneme, args.seed)
        )
        report.update(
            {
                "paper": "sakho",
                "author_code": SOURCE,
                "seed": args.seed,
                "numpy": np.__version__,
                "scope": "Independent implementation. K truncated, min 1. Grid read from PDF, not the example notebook. No original RNG state.",
            }
        )
        print(json.dumps(publish(args.out, tables, report), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
