"""File integrity and atomic publication for the paper-specific importers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import pandas as pd

from paperfig.data import require


def verified_bytes(
    source: Path, expected: str, *, csv: bool = False, max_bytes: int = 16_000_000
) -> bytes:
    """Verify the exact public artifact before parsing; permit Windows CSV newlines."""
    require(source.is_file() and source.stat().st_size <= max_bytes, "Missing or oversized source")
    payload = source.read_bytes()
    if csv:
        payload = payload.replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(payload).hexdigest() == expected,
        "Source SHA-256 mismatch. Use the pinned source file, not a different version or your own results.",
    )
    return payload


def pdf_page(pdf: bytes, number: int, layout: str) -> str:
    """Extract a specific table from verified bytes, not an arbitrary path."""
    args = ["pdftotext", "-f", str(number), "-l", str(number), layout, "-enc", "UTF-8", "-", "-"]
    try:
        result = subprocess.run(args, input=pdf, capture_output=True, timeout=45, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            "Cannot extract this page; check Poppler pdftotext and PDF version"
        ) from exc
    return result.stdout.decode("utf-8")


def publish(out: Path, tables: dict[str, pd.DataFrame], report: dict) -> dict:
    """Write all CSVs and their digests together, or leave no partial results."""
    require(not out.exists(), "Choose a new directory for the converted tables")
    report = dict(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".paperfig-") as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        outputs = {}
        for key, table in tables.items():
            raw = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
            (stage / (key + ".csv")).write_bytes(raw)
            outputs[key] = {"rows": len(table), "sha256": hashlib.sha256(raw).hexdigest()}
        report["outputs"] = outputs
        (stage / "provenance.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        require(not out.exists(), "Destination appeared; choose a new directory")
        stage.rename(out)
    return report
