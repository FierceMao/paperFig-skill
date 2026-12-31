"""Package de-identified, aligned PNG cases for the mask_overlay renderer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from paperfig.data import require, validate
from paperfig.region_overlay import MAX_BYTES, decode_png, encode_png, inspect_cases
from source_inputs import publish


def convert(manifest: Path, out: Path) -> dict:
    """Load relative local PNGs and publish stripped pixels, not source paths."""
    require(
        manifest.is_file() and manifest.stat().st_size <= 160_000, "Small CSV manifest required"
    )
    require(not out.exists(), "Choose a new output directory")
    base = manifest.parent.resolve()
    frame = pd.read_csv(manifest, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d = validate(frame, "case label display role method file", "case role method")
    require(
        len(d) <= 35 and set(d.columns) == set("case label display role method file".split()),
        "Only the six manifest columns and up to 35 input files are allowed",
    )
    packed = []
    digests = []
    total = 0
    for row in d.itertuples():
        relative = Path(row.file)
        require(
            not relative.anchor
            and ".." not in relative.parts
            and ":" not in row.file
            and relative.suffix.lower() == ".png",
            "Use relative PNG paths within manifest directory",
        )
        path = (base / relative).resolve()
        require(
            path.is_relative_to(base) and path.is_file() and path.stat().st_size <= MAX_BYTES,
            "Missing, external, or oversized PNG",
        )
        raw = path.read_bytes()
        arr = decode_png(raw, row.role != "image")
        total += arr.shape[0] * arr.shape[1]
        require(total <= 32_000_000, "Split high-resolution cases into separate figures")
        packed.append(encode_png(arr))
        digests.append(hashlib.sha256(raw).hexdigest())
    records = d.drop(columns="file").assign(png=packed)
    methods, cases = inspect_cases(records)
    return publish(
        out,
        {"mask_overlay": records},
        {
            "scope": "Embedded copies of pixels; no resizing or automatic registration. "
            "Check de-identification, permission, alignment, and selection protocol before sharing.",
            "files_sha256_in_row_order": digests,
            "methods": methods,
            "cases": len(cases),
        },
    )


def main() -> None:
    """Convert local files; never resolve remote links from a results table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.manifest, args.out), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
