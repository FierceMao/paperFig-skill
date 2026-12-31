"""Generate transparent per-trial inputs for LVIS Figure 13a (Gaussian scores)."""

from __future__ import annotations

import argparse
from pathlib import Path

from paperfig.lvis_simulation import DESIGNS, gaussian_trials


def main() -> None:
    """Run a fresh Gaussian simulation, never overwrite a previous experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New trial CSV, e.g. gaussian.csv")
    parser.add_argument("--design", choices=DESIGNS, default="fixed")
    parser.add_argument("--seed", type=int, default=173)
    args = parser.parse_args()
    if args.output.exists() or args.seed < 0:
        parser.error("Use a new CSV path and a nonnegative seed")
    result = gaussian_trials(args.seed, args.design)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode="x")
    print(f"{len(result)} simulated trials; undefined AP: {result.ap.eq('undefined').sum()}")


if __name__ == "__main__":
    main()
