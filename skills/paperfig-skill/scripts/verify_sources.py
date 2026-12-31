"""Check physical PDF locators against local copies, without retrieving or quoting papers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from paperfig.atlas import figure_pages, load_atlas
from paperfig.data import require
from paperfig.style import unique_keys


def classify(text: str, number: int, *, extended: bool = False, prefix: str = "") -> str:
    """Distinguish captions from mentions and extended data from main figures."""
    token = (
        rf"\b(extended\s+data\s+)?fig(?:ures?|s)?\.?\s*{re.escape(prefix)}{number}(?![0-9]|\.\d)"
    )
    status = "not_found"
    for match in re.finditer(token, text, flags=re.IGNORECASE):
        if bool(match[1]) != extended:
            continue
        if re.match(r"\s*[:.|](?!\d)", text[match.end() :]):
            return "caption_pattern"
        status = "mention_only"
    return status


def pdf_text(path: Path, page: int) -> str:
    """Extract exactly one physical page, independent of printed page labels."""
    args = [
        "pdftotext",
        "-f",
        str(page),
        "-l",
        str(page),
        "-layout",
        "-enc",
        "UTF-8",
        str(path.resolve()),
        "-",
    ]
    try:
        result = subprocess.run(args, capture_output=True, check=True, timeout=45)
    except FileNotFoundError as exc:
        raise ValueError("Install Poppler and add pdftotext to PATH") from exc
    return result.stdout.decode("utf-8", errors="replace")


def file_hash(path: Path) -> str:
    """Fingerprint the chosen public version without buffering an entire book."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_files(location: Path, keys: list[str]) -> dict[str, Path]:
    """Resolve either an ID-named directory or an explicit private JSON path map."""
    if location.is_dir():
        return {key: location / f"{key}.pdf" for key in keys}
    require(location.is_file(), "Provide a PDF directory or a local JSON path map")
    mapping = json.loads(location.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    require(
        isinstance(mapping, dict)
        and all(
            isinstance(value, str) and value.strip() and Path(value).suffix.lower() == ".pdf"
            for value in mapping.values()
        ),
        "Expected an object mapping paper IDs to local PDF paths",
    )
    return {k: location.parent / mapping[k] for k in keys if k in mapping}


def verify(atlas: dict, location: Path, keys: list[str] | None = None) -> dict:
    """Check all public primary plots by default, excluding private manuscripts."""
    papers = atlas["papers"]
    if keys:
        require(
            set(keys) <= papers.keys(), f"Unknown paper IDs: {sorted(set(keys) - papers.keys())}"
        )
        keys = list(dict.fromkeys(keys))
    else:
        keys = [key for key, paper in papers.items() if paper["url"]]
    files = local_files(location, keys)
    identities, entries = {}, []
    for key in keys:
        paper = papers[key]
        meta = {"title": paper["title"], "url": paper["url"]}
        identities[key] = meta
        path = files.get(key)
        failure = ""
        if path is None or not path.is_file():
            failure = "missing_pdf"
        elif paper["url"]:
            try:
                meta["pdf_sha256"] = file_hash(path)
            except OSError:
                failure = "read_error"
        cache: dict[int, str | None] = {}
        for kind, style in atlas["styles"].items():
            if style["mode"] == "adapted" or style["sources"][0][0] != key:
                continue
            for number, page in figure_pages(style).items():
                status = failure
                if not failure:
                    if page not in cache:
                        try:
                            cache[page] = pdf_text(path, page)
                        except (OSError, subprocess.SubprocessError):
                            cache[page] = None
                    page_text = cache[page]
                    extended = style["sources"][0][1].startswith("Extended Data ")
                    letter = re.search(r"Figs?\. ([A-Z]\.)\d+", style["sources"][0][1])
                    status = (
                        "read_error"
                        if page_text is None
                        else classify(
                            page_text, number, extended=extended, prefix=letter[1] if letter else ""
                        )
                    )
                entries.append(
                    {
                        "paper": key,
                        "plot": kind,
                        "locator": style["sources"][0][1],
                        "figure": number,
                        "page": page,
                        "status": status,
                    }
                )
    require(entries, "No primary figures in the selected scope")
    return {
        "scope": "Text locators only; inspect the version, figure, caption and method manually.",
        "counts": {
            "papers": len(identities),
            "plots": len({entry["plot"] for entry in entries}),
            "locators": len(entries),
            "status": dict(Counter(entry["status"] for entry in entries)),
        },
        "papers": identities,
        "locators": entries,
    }


def write_report(report: dict, destination: Path | None) -> None:
    """Do not overwrite a previous report or copy local paths into it."""
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if destination is None:
        print(serialized)
    else:
        with destination.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized + "\n")
        print(json.dumps(report["counts"], ensure_ascii=False))


def main() -> int:
    """Return a nonzero status for any missing or ambiguous locator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("location", type=Path, help="PDF directory (<ID>.pdf) or private JSON map")
    parser.add_argument("--paper", nargs="+", metavar="ID", help="Check only these source IDs")
    parser.add_argument("--output", type=Path, help="Write a new JSON file instead of stdout")
    args = parser.parse_args()
    try:
        report = verify(load_atlas(), args.location, args.paper)
        write_report(report, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return int(set(report["counts"]["status"]) != {"caption_pattern"})


if __name__ == "__main__":
    raise SystemExit(main())
