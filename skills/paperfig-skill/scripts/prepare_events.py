"""Convert KDD 2022 released event tracks and optionally align the raw taxi signal."""

from __future__ import annotations

import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate

from paperfig.data import require
from paperfig.event_affiliation import timeline_summary
from paperfig.event_ranges import intervals
from source_inputs import publish, verified_bytes

SOURCE = "https://github.com/ahstat/affiliation-metrics-py/tree/8d8449858096bbade6a6e70848d05c9cc9b846fe/data"
TAXI = "https://raw.githubusercontent.com/numenta/NAB/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/nyc_taxi.csv"
HASHES = {
    "machinetemp_adversary.gz": "b189e50722184cc24df0989c5041c89ff1d02caed993efe831fbbbbe8e9227b8",
    "machinetemp_greenhouse.gz": "441a391fa640fc73cf2b8cae58f33d883742f5b4b5c79a6da2d25a7f7038a912",
    "machinetemp_groundtruth.gz": "4a82887fbb5340bc71a25e79fcc02a11bc20db651938d89f8a3f1733b6133141",
    "machinetemp_lstmad.gz": "76a0946c0a2fe9d5f54ba62f672f65301818150229ac1a5f5237bb4535b10038",
    "machinetemp_luminol.gz": "dbef6e01e70f39e971332ea98429085ea689373c55da708cce1926cd9e3bf9e9",
    "machinetemp_trivial.gz": "17dc45a6776d3490dd24bf3122ba405bf90f21c8df176e33a879c715e28c8010",
    "nyctaxi_adversary.gz": "db899522cfe4a38ede0905983b26065fd28866e9668e3d13e08ae8ecd3dcb167",
    "nyctaxi_greenhouse.gz": "22b0a805d5729d2d862079312156d21296a2038d84594e37a5ac1b750ddc912c",
    "nyctaxi_groundtruth.gz": "098a186305b15e52b7427d3fc825026e3e4951ac2131713b52b6dc2df62d9e07",
    "nyctaxi_lstmad.gz": "6c4d5adb09dda020ef3c91d6253f9630c16597e72e35517d5464a7a58d0b5459",
    "nyctaxi_luminol.gz": "6b4b2fb7cc1c6df2f4d8e6e169da9b03faa189d62909c2ca1ed44be937f1a144",
    "nyctaxi_trivial.gz": "c9ff2bd23ee6874bd05ddf10dcf80dc1400b63b8b661a9fcde8c3ed6b610efa8",
    "twitteraapl_adversary.gz": "aaf4dbcd1ac7b85e38aa60cb1cf5b4f24d506cb2a4ee72d587cd7175288b4a1d",
    "twitteraapl_greenhouse.gz": "f4f859a9f262d39b730d42f1fd3d440991352465e4d0b8a842c659334220a240",
    "twitteraapl_groundtruth.gz": "3e7c64dcc0e6d5a4956c6282f11aea4ee072ffc23b12607a00f6a97276b5d65f",
    "twitteraapl_lstmad.gz": "7a0dcc539e3dc1fd0ae791811d8023abe45fe1f1121cd4237c108359e17d9d25",
    "twitteraapl_luminol.gz": "46ec7d8ebded2f19280767187e64291a4266cf901184089ae48fd73377e6ba4b",
    "twitteraapl_trivial.gz": "d5078004aae7407e695f6ed431e0277d47aacd572586d5a92938ed711703b0bc",
    "nyc_taxi.csv": "d8fa6f7f0734bf5c8be12c52a94e20a82664c397d9dec4449156bd453d32856d",
}
DATASETS = {
    "machinetemp": ("Machine-Temp", 17682),
    "nyctaxi": ("NYC-Taxi", 2307),
    "twitteraapl": ("Twitter-AAPL", 11889),
}
METHODS = {
    "trivial": "Trivial",
    "adversary": "Adversary",
    "greenhouse": "Greenhouse",
    "lstmad": "LSTM-AD",
    "luminol": "Luminol TSB",
}


def _track(folder: Path, stem: str, key: str, size: int) -> np.ndarray:
    """Accept only the original compressed bytes and binary time series."""
    name = stem + "_" + key + ".gz"
    rows = gzip.decompress(verified_bytes(folder / name, HASHES[name])).splitlines()
    require(len(rows) == size and set(rows) == {b"0", b"1"}, "Unexpected binary event track")
    return np.fromiter((row == b"1" for row in rows), dtype=np.int64, count=size)


def unique_offset(low: np.ndarray, rule: np.ndarray) -> int:
    """Find a unique exact contiguous match, without looking at labels or predictions."""
    intervals(low)
    intervals(rule)
    n = len(rule)
    require(len(low) >= n > 0, "Rule longer than raw signal or empty")
    low = np.asarray(low, dtype=np.int64)
    rule = np.asarray(rule, dtype=np.int64)
    prefix = np.r_[0, low.cumsum()]
    # Hamming distance for all candidate unresampled windows.
    mismatch = prefix[n:] - prefix[:-n] + rule.sum() - 2 * correlate(low, rule, mode="valid")
    matches = np.flatnonzero(mismatch == 0)
    require(len(matches) == 1, "No unique alignment to the published rule")
    start = int(matches[0])
    require(np.array_equal(low[start : start + n], rule), "Alignment failed direct comparison")
    return start


def _timeline(folder: Path, tracks: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    """Use the paper's 1,250 threshold and preserve the released adversary vector."""
    raw = verified_bytes(folder / "nyc_taxi.csv", HASHES["nyc_taxi.csv"], csv=True)
    data = pd.read_csv(BytesIO(raw))
    times = pd.to_datetime(data.timestamp)
    require(times.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all(), "Unexpected timestamp gap")
    n = len(tracks["trivial"])
    start = unique_offset((data.value < 1250).to_numpy(), tracks["trivial"])
    stop = start + n
    table = pd.DataFrame(
        {
            "step": np.arange(n),
            "value": data.value.to_numpy()[start:stop],
            "truth": tracks["groundtruth"],
            "trivial": tracks["trivial"],
            "prediction": tracks["adversary"],
            "threshold": 1250,
            "zoom_start": 2060,
            "zoom_stop": 2090,
        }
    )
    timeline_summary(table)
    return table, {
        "raw": TAXI,
        "raw_sha256_lf": HASHES["nyc_taxi.csv"],
        "inference": "Unique contiguous match to value < 1250 without resampling. Not an author-confirmed offset.",
        "raw_window_half_open": [start, stop],
        "first_sample": data.timestamp.iloc[start],
        "last_sample": data.timestamp.iloc[stop - 1],
        "interval_minutes": 30,
    }


def convert(folder: Path, out: Path, taxi: bool = False) -> dict:
    """Publish three independent series together per method, and keep the timeline separate."""
    parts = {key: [] for key in METHODS}
    tables, counts = {}, {}
    report = {
        "paper": "affiliation",
        "source": SOURCE,
        "gzip_sha256": {key: value for key, value in HASHES.items() if key.endswith(".gz")},
        "scope": (
            "Released labels and predictions. Point metrics are comparable to Table 5 Classical. "
            "The range_scores recipe uses the NeurIPS 2018 Figure 3 convention, not the KDD RP/RR protocol."
        ),
    }
    for stem, (name, size) in DATASETS.items():
        tracks = {key: _track(folder, stem, key, size) for key in ("groundtruth", *METHODS)}
        counts[name] = {
            key: {"positives": int(v.sum()), "events": len(intervals(v))}
            for key, v in tracks.items()
        }
        for key, label in METHODS.items():
            parts[key].append(
                pd.DataFrame(
                    {
                        "dataset": name,
                        "method": label,
                        "step": np.arange(size),
                        "truth": tracks["groundtruth"],
                        "prediction": tracks[key],
                    }
                )
            )
        if taxi and stem == "nyctaxi":
            tables["event_timeline"], report["alignment"] = _timeline(folder, tracks)
    for key, frames in parts.items():
        tables["range_scores_" + key] = pd.concat(frames, ignore_index=True)
    report["counts"] = counts
    return publish(out, tables, report)


def main() -> None:
    """Import local files from the pinned release without running any author code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local folder with three sets of six .gz files")
    parser.add_argument("out", type=Path, help="New directory for tables and provenance")
    parser.add_argument(
        "--taxi", action="store_true", help="Also match NYC-Taxi to the local nyc_taxi.csv"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.folder, args.out, args.taxi), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
