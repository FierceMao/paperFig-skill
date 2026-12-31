"""Resumable synthetic galleries; never overwrite a researcher's edited files."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .data import require
from .style import Look, unique_keys

MANIFEST = "manifest.json"


def digest(data: bytes) -> str:
    """Identify exact contents, not dates or sizes."""
    return hashlib.sha256(data).hexdigest()


def signature(records: dict, looks: dict[str, Look], sources: dict) -> str:
    """Bind generation to the data, code, papers, effective settings and runtime."""
    scripts = Path(__file__).resolve().parents[1]
    paths = [
        scripts / "figures.py",
        scripts / "gallery.py",
        scripts.parent / "references" / "gallery.html",
    ]
    paths.extend(sorted((scripts / "paperfig").glob("*.py")))
    inputs = {
        "software": [
            platform.python_version(),
            matplotlib.__version__,
            np.__version__,
            pd.__version__,
            scipy.__version__,
            sklearn.__version__,
        ],
        "code": {p.name: digest(p.read_text(encoding="utf-8").encode()) for p in paths},
        "sources": sources,
        "plots": [
            (k, digest(csv), context, ref, looks[k].spec, looks[k].family)
            for k, (csv, context, ref) in records.items()
        ],
    }
    return digest(json.dumps(inputs, sort_keys=True, allow_nan=False).encode())


def bundle(kind: str) -> list[str]:
    """Only these eight paths may be published per validated plot ID."""
    names = ["preview.png", "caption.md", "style.json", "audit.json"]
    names.extend(f"{kind}.{ext}" for ext in ("svg", "pdf", "png"))
    return [f"{kind}.csv"] + [f"{kind}/{name}" for name in names]


class Progress:
    """Validate the entire previous run before publishing any missing artifacts."""

    def __init__(self, out: Path, kinds: list[str], identity: str, resume: bool) -> None:
        """Accept only matching runs with intact, unmodified existing files."""
        self.root = out
        self.identity = identity
        self.path = out / MANIFEST
        self.hashes: dict[str, str] = {}
        self.present: set[str] = set()
        if not resume:
            out.mkdir(parents=True, exist_ok=False)
            self._save()
            return
        require(
            out.is_dir()
            and not out.is_symlink()
            and self.path.is_file()
            and not self.path.is_symlink(),
            "Resume requires an existing paperFig manifest",
        )
        state = json.loads(self.path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        require(
            isinstance(state, dict) and state.get("identity") == identity,
            "Gallery configuration or code changed; use a new output directory",
        )
        self.hashes = state.get("files")
        allowed = {name for k in kinds for name in bundle(k)} | {"index.html"}
        require(
            isinstance(self.hashes, dict) and set(self.hashes) <= allowed,
            "Invalid file list in gallery manifest",
        )
        for name in sorted(allowed):
            path = out / name
            require(
                path.resolve() == out.resolve() / name and not path.is_symlink(),
                f"Unexpected linked output: {name}",
            )
            if path.exists():
                require(
                    path.is_file() and self.hashes.get(name) == digest(path.read_bytes()),
                    f"Modified or untracked gallery file: {name}. Use a new directory.",
                )
                self.present.add(name)
        for kind in kinds:
            folder = out / kind
            if folder.exists():
                require(
                    folder.is_dir()
                    and all(
                        str(p.relative_to(out).as_posix()) in allowed for p in folder.iterdir()
                    ),
                    f"Unexpected file or directory in {kind}",
                )

    def _save(self) -> None:
        """Atomically record expected content before moving its generated files."""
        state = {"identity": self.identity, "files": self.hashes}
        with tempfile.NamedTemporaryFile(
            "w", dir=self.root, encoding="utf-8", delete=False, prefix=".paperfig-"
        ) as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(handle.name, self.path)

    def publish(self, stage: Path, names: list[str]) -> None:
        """Move only missing artifacts generated in an isolated temporary folder."""
        missing = [name for name in names if name not in self.present]
        if not missing:
            return
        for name in missing:
            self.hashes[name] = digest((stage / name).read_bytes())
        self._save()
        for name in missing:
            target = self.root / name
            target.parent.mkdir(exist_ok=True)
            require(not target.exists() and not target.is_symlink(), f"Output appeared: {name}")
            (stage / name).rename(target)
            self.present.add(name)
