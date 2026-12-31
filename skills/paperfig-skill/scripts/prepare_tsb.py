"""Import the NeurIPS 2024 TSB-AD score tables, file lists and optional examples."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.event_ranges import intervals
from source_inputs import publish, verified_bytes

COMMIT = "82484f04427cb1a6f9265063a7a81594310d5d8a"
SOURCE = f"https://github.com/TheDatumOrg/TSB-AD/tree/{COMMIT}"
HASHES = {
    "TSB-AD-M-Eva.csv": "ef6353b5aad8519fb2e5ff366ae21cf626ecd56d1a05942ac3b5c02d9e4b32a4",
    "TSB-AD-M-Tuning.csv": "b388541efcd8972cb2084f0aabe7c36bcf0e1ecd52adc6d0ef874afec335fa51",
    "TSB-AD-U-Eva.csv": "6f4e1d4ddbde195f9687f2c5a951b51faff54dda4b658d85f0c07e3e2879615a",
    "TSB-AD-U-Tuning.csv": "7bf24d2ef834bb39ddd1c8c2b02c177339921dce694354e258ed2b77d8d5cd1c",
    "multi_mergedTable_VUS-PR.csv": "5854717b5baf31e792225a43e0650a4d887fe30cf3bdb3b7498faee493f03c31",
    "uni_mergedTable_VUS-PR.csv": "f96bb428532cb4421094636461b6abb497c60d2c695c558b494f02f48778dd0d",
    "057_SMD_id_1_Facility_tr_4529_1st_4629.csv": "1679708d35fe5fae0d3592b429c0f0970ef36f3e95e686e0a2dda03f619dcc75",
    "001_NAB_id_1_Facility_tr_1007_1st_2014.csv": "e3e67660bbaa840ef24e70b38f0b384d41c7e2bce71bf0edbab65565a40a7584",
}
EXAMPLES = {
    "U": ("001_NAB_id_1_Facility_tr_1007_1st_2014.csv", "NAB", "Data"),
    "M": ("057_SMD_id_1_Facility_tr_4529_1st_4629.csv", "SMD", "0"),
}
DESIGN = {"U": ("uni", 350, 32, 48), "M": ("multi", 180, 23, 20)}
METADATA = (
    "ts_len anomaly_len num_anomaly avg_anomaly_len anomaly_ratio point_anomaly seq_anomaly"
).split()


def _read(folder: Path, name: str, inputs: dict) -> pd.DataFrame:
    """Parse pinned bytes, recording source-relative paths and the normalized digest."""
    digest = HASHES[name]
    payload = verified_bytes(folder / name, digest, csv=True)
    if "mergedTable" in name:
        prefix = "benchmark_exp/benchmark_eval_results"
    elif name.startswith("TSB-AD-"):
        prefix = "Datasets/File_List"
    else:
        tag = next(key for key, item in EXAMPLES.items() if item[0] == name)
        prefix = "Datasets/TSB-AD-" + tag
    inputs[name] = {"sha256_lf": digest, "path": f"{prefix}/{name}"}
    return pd.read_csv(BytesIO(payload), float_precision="round_trip")


def _scores(folder: Path, tag: str, inputs: dict) -> tuple[pd.DataFrame, list[str]]:
    """Confirm complete observations on the same held-out pool as the published list."""
    prefix, size, count, tuning_size = DESIGN[tag]
    data = _read(folder, f"{prefix}_mergedTable_VUS-PR.csv", inputs)
    eva = _read(folder, f"TSB-AD-{tag}-Eva.csv", inputs).file_name
    tuning = _read(folder, f"TSB-AD-{tag}-Tuning.csv", inputs).file_name
    require(
        len(data) == len(eva) == eva.nunique() == size
        and set(data.file) == set(eva)
        and len(tuning) == tuning.nunique() == tuning_size
        and not set(eva).intersection(tuning),
        "Scores must cover the evaluation files once and exclude tuning files",
    )
    names = list(data.columns[1 : -len(METADATA)])
    require(
        data.columns.tolist() == ["file", *names, *METADATA]
        and len(names) == count
        and not data.isna().any().any()
        and data[names].ge(0).all().all()
        and data[names].le(1).all().all(),
        "Incomplete TSB-AD score table",
    )
    require(
        (data.anomaly_len > 0).all()
        and (data.anomaly_len < data.ts_len).all()
        and np.allclose(data.anomaly_ratio, data.anomaly_len / data.ts_len, atol=1e-14, rtol=0),
        "The published anomaly fractions and counts do not agree",
    )
    return data.set_index("file"), names


def _example(folder: Path, tag: str, source: pd.DataFrame, inputs: dict) -> pd.DataFrame:
    """Check fixed examples against their score-table lengths and labels, not their scores."""
    name, dataset, channel = EXAMPLES[tag]
    raw = _read(folder, name, inputs)
    record = source.loc[name]
    require(
        len(raw) == record.ts_len
        and raw.Label.sum() == record.anomaly_len
        and len(intervals(raw.Label.to_numpy())) == record.num_anomaly
        and np.isfinite(raw[channel]).all(),
        "Example and evaluation table do not match",
    )
    return pd.DataFrame(
        {
            "dataset": dataset,
            "series": name,
            "channel": channel,
            "step": np.arange(len(raw)),
            "value": raw[channel],
            "truth": raw.Label,
        }
    )


def convert(folder: Path, out: Path, examples: bool = False) -> dict:
    """Convert the published VUS-PR values, without retraining or computing a new VUS."""
    inputs, tables, design = {}, {}, {}
    ranks, signals = [], []
    for tag in DESIGN:
        data, names = _scores(folder, tag, inputs)
        tidy = (
            data[names]
            .rename_axis("series")
            .reset_index()
            .melt(id_vars="series", var_name="method", value_name="vus_pr")
        )
        tidy.insert(0, "dataset", "TSB-AD-" + tag)
        ranks.append(tidy)
        design[tag] = {
            "series": len(data),
            "methods": len(names),
            "tuning_excluded": DESIGN[tag][-1],
        }
        working = tidy.drop(columns="dataset")
        counts = data[["ts_len", "anomaly_len"]].rename(
            columns={"ts_len": "steps", "anomaly_len": "anomaly_steps"}
        )
        tables["anomaly_ratio_" + tag.lower()] = working.join(counts, on="series", validate="m:1")
        if tag == "U":
            flags = data[["point_anomaly", "seq_anomaly", "num_anomaly"]].rename(
                columns={
                    "point_anomaly": "point_event",
                    "seq_anomaly": "sequence_event",
                    "num_anomaly": "events",
                }
            )
            tables["series_groups"] = working.join(flags, on="series", validate="m:1")
            base, candidate = "MOMENT (ZS)", "MOMENT (FT)"
            tables["vus_pair"] = pd.DataFrame(
                {
                    "series": data.index,
                    "baseline": base,
                    "candidate": candidate,
                    "baseline_vus": data[base].to_numpy(),
                    "candidate_vus": data[candidate].to_numpy(),
                }
            )
        if examples:
            signals.append(_example(folder, tag, data, inputs))
    tables["series_ranks"] = pd.concat(ranks, ignore_index=True)
    if examples:
        tables["series_examples"] = pd.concat(signals, ignore_index=True)
    return publish(
        out,
        tables,
        {
            "paper": "tsbad",
            "source": SOURCE,
            "inputs": inputs,
            "design": design,
            "reuse": {"series_leaders": "series_ranks.csv"},
            "scope": "Paired, precomputed scores. U and M stay separate. No refit, VUS recomputation or timing logs.",
            "examples": "First signal channel of two released sequences, not confirmed Figure 9 traces."
            if examples
            else None,
        },
    )


def main() -> None:
    """Process a flat directory of verified files; no network access is needed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Two score tables, two evaluation and two tuning lists"
    )
    parser.add_argument("out", type=Path, help="New directory for tables and provenance")
    parser.add_argument(
        "--examples", action="store_true", help="Also import the checked NAB and SMD files"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.folder, args.out, args.examples), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
