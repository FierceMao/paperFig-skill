"""Stream pinned LVIS v0.5 annotations into plotting tables without loading images."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Iterator
from zipfile import ZipFile, BadZipFile

from paperfig.data import require
from source_inputs import verified_bytes


ANNOTATIONS = "https://dl.fbaipublicfiles.com/LVIS/"
MAPPING = (
    "https://raw.githubusercontent.com/CASIA-IVA-Lab/ACSL/"
    "dd84144a7200f2d755e506d45ee53901f471baa7/lvis-api/data/coco_to_synset.json"
)
DIGESTS = {
    "train": "5153d6cdfa00d58c0504e889e64009ef139338f6422f6443a66546a90a6bde71",
    "val": "bf7bd3a9ff8283991f6ac09c9a70b0a68e6a576e3e9e39588c1e3277ebf6d8ad",
    "coco_to_synset.json": "e6d4a9ae5c5af4f7ce1258f8a0d65b7409cab832955f1aaa8b21bf80b62f9b40",
}


def sha256(path: Path) -> str:
    """Compute the fingerprint in chunks; the uncompressed train JSON is much larger."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def rows(archive: ZipFile, name: str, field: str) -> Iterator[dict]:
    """Iterate one JSON array using an optional, importer-only dependency."""
    try:
        import ijson
    except ImportError as exc:
        raise ValueError(
            "Install ijson to stream the LVIS archives: python -m pip install ijson"
        ) from exc
    with archive.open(name) as src:
        yield from ijson.items(src, field + ".item", use_float=True)


def write_table(path: Path, columns: str, records: Iterator[tuple]) -> None:
    """Write a new UTF-8 table without echoing private image filenames."""
    with path.open("x", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(records)


def extract(root: Path, stage: Path, split: str, shared: set[str]) -> tuple:
    """Count distinct image-category associations and instances independently."""
    name = f"lvis_v0.5_{split}.json"
    src = root / (name + ".zip")
    require(sha256(src) == DIGESTS[split], f"Unexpected {split} archive. Use LVIS v0.5.")
    with ZipFile(src) as archive:
        images = {r["id"]: (r["width"], r["height"]) for r in rows(archive, name, "images")}
        categories = {r["id"]: r for r in rows(archive, name, "categories")}
        seen = {i: set() for i in images}
        counts = Counter()
        zeros = 0
        empty_boxes = 0
        size_path = stage / f"{split}-mask_scale.csv"
        center_path = stage / f"{split}-object_centers.csv"
        with (
            size_path.open("x", newline="", encoding="utf-8") as sizes,
            center_path.open("x", newline="", encoding="utf-8") as centers,
        ):
            size = csv.writer(sizes, lineterminator="\n").writerow
            center = csv.writer(centers, lineterminator="\n").writerow
            size(["dataset", "id", "mask_area", "image_area"])
            center(["dataset", "id", "center_x", "center_y"])
            for row in rows(archive, name, "annotations"):
                i, k = row["image_id"], row["category_id"]
                w, h = images[i]
                seen[i].add(k)
                counts[k] += 1
                area = row["area"]
                require(0 <= area <= w * h, "Annotation outside the image area")
                zeros += int(area == 0)
                size([split, row["id"], area, w * h])
                x, y, bw, bh = row["bbox"]
                empty_boxes += int(bw == 0 or bh == 0)
                u, v = (x + bw / 2) / w, (y + bh / 2) / h
                require(0 <= u <= 1 and 0 <= v <= 1, "Box midpoint outside the image")
                center([split, row["id"], round(u, 10), round(v, 10)])
    n = Counter(k for labels in seen.values() for k in labels)
    require(set(counts) <= set(categories), "Unexpected category ID")
    for k, c in categories.items():
        require(
            c["image_count"] == n[k] and c["instance_count"] == counts[k],
            f"{split} category {k}: inconsistent released totals",
        )
        if split == "train":
            expected = "r" if n[k] <= 10 else ("c" if n[k] <= 100 else "f")
            require(n[k] > 0 and c["frequency"] == expected, "Unexpected v0.5 frequency code")
    write_table(
        stage / f"{split}-inventory.csv",
        "image classes",
        ((i, json.dumps(sorted(v), separators=(",", ":"))) for i, v in seen.items()),
    )
    write_table(
        stage / f"{split}-image_cardinality.csv",
        "dataset image classes",
        ((split, i, json.dumps(sorted(v), separators=(",", ":"))) for i, v in seen.items()),
    )
    write_table(
        stage / f"{split}-instance_ranks.csv",
        "class instances shared",
        ((k, counts[k], int(c["synset"] in shared)) for k, c in categories.items()),
    )
    if split == "train":
        write_table(
            stage / "train-image_tail.csv",
            "class train_images head_min",
            ((k, n[k], 101) for k in categories),
        )
    metadata = {
        "url": ANNOTATIONS + src.name,
        "sha256": DIGESTS[split],
        "images": len(images),
        "instances": sum(counts.values()),
        "positive_classes": len(counts),
        "vocabulary": len(categories),
        "image_class_pairs": sum(n.values()),
        "positive_shared": sum(categories[k]["synset"] in shared for k in counts),
        "empty_images": sum(not v for v in seen.values()),
        "zero_area": zeros,
        "degenerate_boxes": empty_boxes,
        "verified_class_counts": len(categories),
        "by_training_frequency": dict(Counter(categories[k]["frequency"] for k in counts)),
    }
    vocabulary = {k: (c["synset"], c["frequency"]) for k, c in categories.items()}
    return metadata, vocabulary, set(images)


def prepare(root: Path, out: Path) -> dict:
    """Verify both splits and the COCO synset map before publishing any tables."""
    require(not out.exists(), "Use a new output path")
    key = "coco_to_synset.json"
    mapping = json.loads(verified_bytes(root / key, DIGESTS[key]))
    shared = {record["synset"] for record in mapping.values()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paperfig-", dir=out.parent) as temp:
        stage = Path(temp) / "tables"
        stage.mkdir()
        val, vocab, held = extract(root, stage, "val", shared)
        train, other, fitted = extract(root, stage, "train", shared)
        require(
            vocab == other and held.isdisjoint(fitted), "Incompatible vocabulary or split leakage"
        )
        report = {
            "train": train,
            "val": val,
            "shared_images": 0,
            "mapping": {"url": MAPPING, "sha256": DIGESTS[key]},
            "centers": "bbox midpoint divided by width and height, including degenerate boxes",
            "head_min": 101,
            "head_boundary": "training image convention, not an ACSL parameter",
            "csv_sha256": {p.name: sha256(p) for p in sorted(stage.glob("*.csv"))},
        }
        (stage / "provenance.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        require(not out.exists(), "Output path appeared during conversion")
        stage.rename(out)
        return report


def main() -> None:
    """Run the verified, local-only LVIS v0.5 converter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory containing train/val ZIPs and coco_to_synset.json"
    )
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        report = prepare(args.root, args.out)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps({k: report[k] for k in ("train", "val", "shared_images")}, indent=2))


if __name__ == "__main__":
    main()
