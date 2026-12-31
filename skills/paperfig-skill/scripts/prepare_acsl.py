"""Prepare ACSL Fig. 2 from the two official training vocabularies, never from AP."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from paperfig.data import require
from prepare_lvis import DIGESTS, sha256
from source_inputs import publish, verified_bytes

BASE = "https://storage.googleapis.com/openimages/"
BOXES = "2018_04/train/train-annotations-bbox.csv"
NAMES = "v5/class-descriptions-boxable.csv"
BOX_SHA = "0646f6a18872519da5eb89a6420d23c1202bfb44c62f89bea8d1621817234309"
NAME_SHA = "2fa47fb1b87e71c90b9fbee2dc1184eb8c59601bb811ea4424b200653cedff8e"


def box_totals(path: Path, labels: dict[str, str]) -> tuple[pd.DataFrame, int]:
    """Stream the sorted CSV, counting boxes, group flags and positive images separately."""
    instances, images, groups = Counter(), Counter(), Counter()
    previous = ""
    unique = 0
    present = set()
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        fields = next(reader, [])
        require(
            len(fields) == 13
            and fields[0] == "ImageID"
            and fields[2] == "LabelName"
            and fields[10] == "IsGroupOf",
            "Expected the Open Images V5 box schema",
        )
        for row in reader:
            require(len(row) == len(fields), "Truncated bounding box record")
            image, label = row[0], row[2]
            if image != previous:
                require(image > previous, "Expected contiguous images in ascending ImageID order")
                unique += 1
                present.clear()
                previous = image
            instances[label] += 1
            if row[10] == "1":
                groups[label] += 1
            if label not in present:
                present.add(label)
                images[label] += 1
    require(set(instances) <= set(labels), "Unexpected category absent from the class mapping")
    data = [(k, name, instances[k], images[k], groups[k]) for k, name in labels.items()]
    return pd.DataFrame(
        data, columns="class name train_instances train_images group_boxes".split()
    ), unique


def convert(lvis: Path, boxes: Path, names: Path, out: Path) -> dict:
    """Validate upstream fingerprints, then publish separate inputs and count diagnostics."""
    require(not out.exists(), "Choose a new output directory")
    raw = verified_bytes(names, NAME_SHA).decode("utf-8")
    labels = dict(csv.reader(raw.splitlines()))
    # The linked map has 601 entries, not the nominal benchmark size of 600.
    require(len(labels) == 601 and sha256(boxes) == BOX_SHA, "Use the original V5 train box file")
    path = lvis / "train-instance_ranks.csv"
    provenance = json.loads((lvis / "provenance.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(
        provenance["train"]["sha256"] == DIGESTS["train"]
        and provenance["csv_sha256"][path.name] == digest,
        "Regenerate the LVIS v0.5 tables",
    )
    lv = pd.read_csv(path, dtype={"class": str}).rename(columns={"instances": "train_instances"})
    require(
        len(lv) == lv["class"].nunique() == 1230 and lv.train_instances.sum() == 693958,
        "Unexpected training counts for LVIS v0.5",
    )
    oi, count = box_totals(boxes, labels)
    absent = oi.loc[oi.train_instances == 0, "class"].tolist()
    require(
        count == 1743042
        and oi.train_instances.sum() == 14610229
        and set(absent) == {"/m/03_wxk", "/m/011q46kg"},
        "Unexpected Open Images V5 train totals",
    )
    columns = ["class", "train_instances"]
    result = pd.concat(
        [lv[columns].assign(dataset="LVIS v0.5"), oi[columns].assign(dataset="Open Images V5")],
        ignore_index=True,
    )
    metadata = {
        "paper": "https://arxiv.org/pdf/2104.00885#page=4",
        "boxes": BASE + BOXES,
        "box_sha256": BOX_SHA,
        "class_names": BASE + NAMES,
        "names_sha256": NAME_SHA,
        "lvis_table_sha256": digest,
        "lvis_archive_sha256": DIGESTS["train"],
        "open_images_train_images": count,
        "group_flags": int(oi.group_boxes.sum()),
        "mapping_rows": len(labels),
        "no_training_boxes": absent,
        "convention": "One released training box row per observation, including IsGroupOf. No hierarchy expansion. A box need not represent a single object.",
    }
    return publish(
        out,
        {"instance_thresholds": result[["dataset", *columns]], "open_images_counts": oi},
        metadata,
    )


def main() -> None:
    """Validate local annotations and convert to a new directory only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lvis", type=Path, help="Output of prepare_lvis.py")
    parser.add_argument("boxes", type=Path, help="Original train-annotations-bbox.csv")
    parser.add_argument("names", type=Path, help="Original class-descriptions-boxable.csv")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        report = convert(args.lvis, args.boxes, args.names, args.out)
    except (KeyError, OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report["outputs"], indent=2))


if __name__ == "__main__":
    main()
