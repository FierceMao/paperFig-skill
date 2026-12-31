"""Read the fixed MC-CCR paper's vector marks and optional KEEL-format inventory."""

from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from paperfig.data import require
from paperfig.mc_noise import CLASSIFIERS, METHODS, METRICS, NOISE
from source_inputs import pdf_page, publish, verified_bytes

PDF = "https://arxiv.org/pdf/2004.03406"
DIGEST = "256f40c98aabb732e5b65f27da914b8b049dd178294cbedee1315ffe4f31f457"
SOURCE = "https://github.com/michalkoziarski/MC-CCR/tree/94f9395ceec18738a538f21c7ecd8b120661bf4a/data/original"
DATA = {
    "automobile": "5176609e97a54bc363e8db96e164dca82e52a0382a5d89e6562d9fc78dfef43b",
    "balance": "f4750e81c93c11766f2d2f6d85a253c2236d3f84824e1957179232d34b92ada3",
    "car": "3fcbfe2f1c5557fcf5fd9a178e93b8662412888b9e8b00502b951ce0c35958c7",
    "cleveland": "8cb192adffb57108ccb0d5c07933ce5c620a808d662cb1089254420a119ac69c",
    "contraceptive": "7230da42571681070709e14e4044be9a7816f683fd23674a40bd55756d2fad4e",
    "dermatology": "e2b076fac10d3ecf0dc69a269435cc84fda11d7f002f9f27473c4fc8aaae2643",
    "ecoli": "8030307632ee209ccf46a70ead0a4d639ee966b0f62c6a1bab537632f5ea0304",
    "flare": "6e41c604665df05dda30dc3764b53cb9d2305f0a3137132b60e95ca8d4b4bf89",
    "glass": "98045d6bd344f7bc07e5273862d6c97f86a969201cd533063a07a4f0af6efb9c",
    "hayes-roth": "3c6b4d7bea39e621d41ebdc880a8986027aa999d5e6a2075ba69e6ea67a6266b",
    "led7digit": "366690191ee2d83961a2c55c683e1089a0d3e4f2384171690fc846a3bf695378",
    "lymphography": "877fe694a79645ec8607fcf266d8e125fdbdb502a49c82c6b55920892d8334df",
    "newthyroid": "2236b9c8418948a8293491e5f212fb83183ce752486198a60cd3f2877cb8adc3",
    "pageblocks": "8bb5894b843c8f5f37b48571966b0450afe6612834d2a40ebbc408e7b480693b",
    "thyroid": "4d03d16249c942dbf0d6c4e4a9be2b0ef99eec3935a630090435631b17674e3a",
    "vehicle": "84282edb5bdabfea68b16f0d1a101e293f77db9e6dbc44b8739545cb9efda24c",
    "wine": "a731888e4153b43e3b4d17fcf014e9b6c1355547303dc6c4c412107950a20427",
    "winequality-red": "92264e430af7008c11cf2d1c6f988b6c9d94d04ee1f9c7432bf70e067480d3df",
    "yeast": "feeee1fe5abfce39669d937f1e19e3b5636e62cdef04eed28ff6dc85b3a923ca",
    "zoo": "d7c7c414f0dec6cc2978f3f16cd6a71455f418111d87d900d56e7be7523ff6e8",
}


def inventory(text: str, folder: Path | None) -> pd.DataFrame:
    """Audit the PDF as printed; never silently repair a class-count sequence."""
    rows = []
    for line in text.partition("Class distribution")[2].partition("Table 2:")[0].splitlines():
        items = line.split()
        if len(items) != 6 or "/" not in items[-1]:
            continue
        task = items[0]
        name = {"New-thyroid": "newthyroid", "Page-blocks": "pageblocks"}.get(task, task.lower())
        require(name in DATA, "Unknown Table 1 task")
        counts = [int(s) for s in items[5].split("/")]
        n, features, k = map(int, items[1:4])
        row = {
            "dataset": name,
            "printed_name": task,
            "samples": n,
            "features": features,
            "classes": k,
            "ir": float(items[4]),
            "counts": items[5],
            "sum_counts": sum(counts),
            "consistent": len(counts) == k and sum(counts) == n,
        }
        if folder is not None:
            b = verified_bytes(folder / (name + "-full.dat"), DATA[name], csv=True)
            lines = [
                line.strip()
                for line in b.decode("latin1").splitlines()
                if line.strip() and not line.startswith(("@", "%"))
            ]
            labels = Counter(s.rsplit(",", 1)[-1].strip() for s in lines)
            widths = {s.count(",") for s in lines}
            require(len(widths) == 1 and len(labels) > 1, "Malformed benchmark")
            observed = sorted(labels.values())
            row.update(
                {
                    "observed_n": len(lines),
                    "observed_features": next(iter(widths)),
                    "observed_classes": len(labels),
                    "observed_sizes_sorted": "/".join(map(str, observed)),
                    "observed_ir": max(observed) / min(observed),
                    "sample_match": len(lines) == n,
                    "label_multiset_match": observed == sorted(counts),
                    "feature_match": next(iter(widths)) == features,
                }
            )
        rows.append(row)
    result = pd.DataFrame(rows)
    require(len(result) == 20 and result.dataset.tolist() == list(DATA), "Table 1 order differs")
    return result


def bars(form: str, total: int) -> np.ndarray:
    """Recover five triplets including zero-width paths from a stacked panel."""
    blocks = re.split(r"^(?:[\d.]+ ){3}rg$", form, flags=re.M)[1:]
    require(len(blocks) == 15, "Missing stacked segment")
    sizes = []
    for block in blocks:
        shape = block.partition("\nf\n")[0].strip()
        rect = re.fullmatch(r"[\d.]+ [\d.]+ ([\d.]+) [\d.]+ re", shape)
        if rect:
            sizes.append(float(rect[1]))
        else:
            xs = re.findall(r"^([\d.]+) [\d.]+ [ml]$", shape, re.M)
            require(len(xs) == 3 and len(set(xs)) == 1, "Unexpected zero segment")
            sizes.append(0.0)
    w = np.asarray(sizes).reshape(5, 3)[::-1]
    require(w.sum(axis=1).min() > 0 and np.ptp(w.sum(axis=1)) < 1.0, "Inconsistent bar extents")
    fractions = w / w.sum(axis=1, keepdims=True) * total
    rounded = np.rint(fractions).astype(int)
    require(
        np.max(abs(fractions - rounded)) < 0.01 and (rounded.sum(axis=1) == total).all(),
        "Ambiguous count at this resolution",
    )
    return rounded


def counts(forms: dict[int, str], start: int, total: int) -> pd.DataFrame:
    """Map panel order and bottom-up PDF bars to the paper's top-down legend."""
    rows = []
    for i, clf in enumerate(CLASSIFIERS):
        for j, metric in enumerate(METRICS):
            values = bars(forms[start + 4 * i + j], total)
            rows.extend((clf, metric, m, *line) for m, line in zip(METHODS[1:], values))
    return pd.DataFrame(rows, columns="classifier metric baseline better unresolved worse".split())


def markers(block: str, marker: int, count: int) -> np.ndarray:
    """Read hollow shapes by their centers, not the endpoints of broken lines."""
    parts = [p for p in block.split("\nS\n") if re.search(r" [ml]$| re$", p, re.M)]
    if marker == 1:
        # Car at 25% has no horizontal arm: its center lies below the clip.
        vertical = re.findall(r"^([\d.]+) ([\d.]+) m\n\1 ([\d.]+) l$", block, re.M)
        require(len(vertical) == count, "Missing plus marker")
        return np.array([(float(x), (float(a) + float(b)) / 2) for x, a, b in vertical])
    n = 2 if marker == 5 else 1
    require(len(parts) == count - 1 + n * count, "Missing polyline segment or marker")
    paths = parts[count - 1 :]
    centers = []
    for i in range(0, len(paths), n):
        raw = "\n".join(paths[i : i + n])
        if marker == 0:
            shape = re.search(r"^([\d.]+) ([\d.]+) 81 81 re$", raw, re.M)
            require(shape is not None, "Unexpected square marker")
            xy = np.asarray(shape.groups(), float) + 40.5
        else:
            points = np.array(re.findall(r"^([\d.]+) ([\d.]+) [ml]$", raw, re.M), float)
            require(points.shape == ((5 if marker == 3 else 4), 2), "Unexpected marker path")
            if n == 1:
                points = points[:-1]
            xy = points.mean(axis=0)
        centers.append(xy)
    return np.array(centers)


def curves(form: str, count: int) -> np.ndarray:
    """Fit the physical ordinate to every labeled y tick, checking x alignment."""
    ticks = np.array(re.findall(r"^792 ([\d.]+) m\n720 [\d.]+ l$", form, re.M), float)
    caption = re.search(r"\[(.*?)\]TJ", form)
    require(caption is not None, "Missing ordinate labels")
    values = np.array(re.findall(r"\(([\d.]+)\)", caption[1]), float)
    ticks_x = np.array(
        re.findall(r"^([\d.]+) (?:719.398|720) m\n\1 (?:647.398|648) l$", form, re.M), float
    )
    require(len(ticks_x) == count and len(ticks) == len(values) >= 3, "Unexpected axis ticks")
    fit = np.polyfit(ticks, values, 1)
    require(np.max(abs(np.polyval(fit, ticks) - values)) < 0.002, "Nonlinear or misread y axis")
    body = form[form.index("0 0.804688 0 RG") :]
    blocks = re.split(r"^(?:[0-9.]+ ){3}RG$|^0 G$", body, flags=re.M)[1:7]
    points = np.array([markers(v, i, count) for i, v in enumerate(blocks)])
    require(
        points.shape == (6, count, 2) and np.max(abs(points[:, :, 0] - ticks_x)) < 0.2,
        "Mismatched symbol x position",
    )
    return np.polyval(fit, points[:, :, 1])


def make_tables(forms: dict[int, str], tasks: pd.DataFrame, page: str) -> dict:
    """Compare the zero-noise markers with the independent printed Table 5."""
    table = page.partition("Table 5:")[2].partition("Avg. rank")[0]
    lines = [
        s.split() for s in table.splitlines() if len(s.split()) == 7 and s.split()[1][0].isdigit()
    ]
    require(len(lines) == 20 and " ".join(METHODS) in table, "Unexpected Table 5")
    noise = []
    checks = []
    for i, (task, line) in enumerate(zip(tasks.dataset, lines)):
        require(line[0].lower() == task, "Task labels disagree between tables")
        series = curves(forms[33 + i], 6)
        for method, vec, entry in zip(METHODS, series, line[1:]):
            noise.extend((line[0], method, n, v / 100) for n, v in zip(NOISE, vec))
            checks.append((line[0], method, float(entry), vec[0], abs(float(entry) - vec[0])))
    averaged = []
    for i, metric in enumerate(METRICS):
        for method, vec in zip(METHODS, curves(forms[69 + i], 10)):
            scale = 1.0 if metric == "CEN" else 100.0
            averaged.extend(
                (method, metric, x, "mean_5_25", v / scale) for x, v in enumerate(vec, 1)
            )
    return {
        "inventory": tasks,
        "mc_clean_counts": counts(forms, 17, 20),
        "mc_noisy_counts": counts(forms, 53, 100),
        "mc_noise": pd.DataFrame(noise, columns="dataset method noise_pct cba".split()),
        "mc_affected": pd.DataFrame(
            averaged, columns="method metric affected noise_pct value".split()
        ),
        "table_five_check": pd.DataFrame(
            checks, columns="dataset method table_pct vector_pct error_pp".split()
        ),
    }


def direction_check(page: str, outcomes: pd.DataFrame, task_names: set[str]) -> pd.DataFrame:
    """Bound possible signs from Tables 4–7 without inferring individual p-values."""
    rows = []
    for number, metric in enumerate(METRICS, 4):
        body = page.partition(f"Table {number}:")[2].partition("Avg. rank")[0]
        # A space splits the final decimal on Lymphography in Table 7.
        if number == 7:
            body = re.sub(r"(?m)^(Lymphography .*?)0\. 40\r?$", r"\g<1>0.40", body)
        records = [s.split() for s in body.splitlines() if s.split() and s.split()[0] in task_names]
        missing = task_names - {r[0] for r in records}
        require(
            len(records) + len(missing) == 20
            and all(len(r) == 7 for r in records)
            and missing == ({"Glass"} if number == 4 else set())
            and " ".join(METHODS) in body,
            f"Table {number}: unexpected rows or order",
        )
        values = np.array([r[1:] for r in records], float)
        for i, method in enumerate(METHODS[1:], 1):
            delta = (values[:, 0] - values[:, i]) * (-1 if metric == "CEN" else 1)
            counts = outcomes[
                (outcomes.classifier == "C5.0")
                & (outcomes.metric == metric)
                & (outcomes.baseline == method)
            ].iloc[0]
            # A printed tie could be broken in either direction by rounding.
            better = int((delta >= 0).sum()) + len(missing)
            worse = int((delta <= 0).sum()) + len(missing)
            rows.append(
                (
                    metric,
                    method,
                    ",".join(sorted(missing)),
                    counts.better,
                    counts.worse,
                    better,
                    worse,
                    counts.better <= better and counts.worse <= worse,
                )
            )
    return pd.DataFrame(
        rows,
        columns="metric baseline missing_tasks figure_better figure_worse possible_better possible_worse compatible_signs".split(),
    )


def convert(path: Path, out: Path, folder: Path | None = None) -> dict:
    """Read only a pinned PDF, using its known, fixed vector object layout."""
    raw = verified_bytes(path, DIGEST)
    try:
        import pypdf
    except ImportError as exc:
        raise ValueError("Install pypdf for MC-CCR vector extraction") from exc
    pdf = pypdf.PdfReader(BytesIO(raw))
    forms = {}
    for page in (11, 14, 15):
        for name, item in pdf.pages[page - 1]["/Resources"]["/XObject"].items():
            forms[int(name[3:])] = item.get_object().get_data().decode("latin1")
    require(sorted(forms) == list(range(17, 73)), "Unexpected PDF version or form decoding")
    tasks = inventory(pdf_page(raw, 10, "-raw"), folder)
    page = pdf_page(raw, 12, "-raw")
    tables = make_tables(forms, tasks, page)
    signs = direction_check(page, tables["mc_clean_counts"], set(tables["mc_noise"].dataset))
    tables["direction_check"] = signs
    checks = tables["table_five_check"]
    report = {
        "paper": "mcccr",
        "source": PDF,
        "sha256": DIGEST,
        "pypdf": pypdf.__version__,
        "scope": "Vector readings, not unrounded results. Figures 5 and 7: reported counts only. Figure 8: positive-level averages only. No F-test or fold data reconstructed.",
        "noise": "Percent units for noise. Input metrics are proportions except unscaled CEN.",
        "clipped": "Figure 6 Car, SMOTE-all at 25%: center below frame. Read the vertical arm, not an interpolated value.",
        "table_five": {
            "within_001_pp": int(checks.error_pp.le(0.01).sum()),
            "max_error_pp": float(checks.error_pp.max()),
        },
        "signs": {
            "scope": "Conditional on directions following the same reported means. Table 4 lacks Glass; allow either sign for it and for all printed ties.",
            "compatible": int(signs.compatible_signs.sum()),
            "contrasts": len(signs),
        },
        "inconsistent_table_one": tasks.loc[~tasks.consistent, "dataset"].tolist(),
    }
    if folder is not None:
        report["inventory"] = {
            "source": SOURCE,
            "sha256_lf": DATA,
            "different": {
                c: tasks.loc[~tasks[c], "dataset"].tolist()
                for c in ("sample_match", "label_multiset_match", "feature_match")
            },
        }
    return publish(out, tables, report)


def main() -> None:
    """Extract figures and optionally compare checked raw-file inventories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--original", type=Path, help="Directory of twenty author *-full.dat files")
    args = parser.parse_args()
    try:
        print(json.dumps(convert(args.pdf, args.out, args.original), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
