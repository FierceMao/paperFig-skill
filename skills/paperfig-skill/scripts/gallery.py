"""Create a local, searchable catalogue from the source atlas and synthetic CSVs."""

from __future__ import annotations

import argparse
import tempfile
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from figures import PLOTS, STYLE_FILE, render
from paperfig.atlas import (
    evidence,
    load_atlas,
    paper_url,
    search_terms,
    select,
    source_locations,
    validate_atlas,
)
from paperfig.checkpoint import Progress, bundle, signature
from paperfig.sources import SOURCE_PLOTS
from paperfig.data import require
from paperfig.domain_examples import domain_examples
from paperfig.classic_examples import classic_examples
from paperfig.profile_examples import profile_examples
from paperfig.protocol_examples import protocol_examples
from paperfig.acquisition_examples import acquisition_examples
from paperfig.longitudinal_examples import longitudinal_examples, quality_examples
from paperfig.further_examples import further_examples
from paperfig.source_examples import paper_examples
from paperfig.sampling_examples import budget_examples
from paperfig.cost_examples import cost_examples
from paperfig.diagnostic_examples import diagnostic_examples
from paperfig.vision_examples import vision_specific_examples
from paperfig.series_examples import time_series_examples
from paperfig.tabular_examples import tabular_examples
from paperfig.simplicial_examples import simplicial_examples
from paperfig.mc_examples import mc_examples
from paperfig.imaging_examples import imaging_examples
from paperfig.region_examples import region_examples
from paperfig.voxel_examples import voxel_examples
from paperfig.fal_examples import fal_examples
from paperfig.grab_examples import grab_examples
from paperfig.style import add_style_args, download_href, read_style, resolve

SEED = 173
REFERENCES = {
    "sensitivity": "1",
    "holm": "Full",
    "ablation": "Full",
    "pairwise": "Full",
    "climb_runtime": "Base",
    "climb_fone_time": "Base",
    "climb_bac_time": "Base",
    "posthoc_pair": "Control",
    "type_ranks": "RBU",
    "nb_outcomes": "RBU",
}


def spatial(rng: np.random.Generator) -> dict:
    """Supply example observations and real model scores on a common grid."""
    major = rng.multivariate_normal([-0.65, 0], [[0.78, 0.31], [0.31, 0.7]], 150)
    minor = rng.normal([0.95, 0.4], [0.63, 0.67], (24, 2))
    extra = rng.normal([1.03, 0.5], [0.47, 0.53], (50, 2))
    xx, yy = np.meshgrid(np.linspace(-3.8, 3.4, 55), np.linspace(-3, 3, 48))
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    samples, scores = [], []
    for name, generated in [("Original", extra[:0]), ("Augmented", extra)]:
        for role, points in [("majority", major), ("minority", minor), ("synthetic", generated)]:
            samples.extend((name, role, *point) for point in points)
        train = np.vstack([major, minor, generated])
        model = LogisticRegression().fit(train, np.arange(len(train)) >= len(major))
        scores.extend(
            (name, "grid", *point, p) for point, p in zip(coords, model.predict_proba(coords)[:, 1])
        )
    fields = ["method", "role", "x", "y"]
    dots = pd.DataFrame(samples, columns=fields)
    surface = pd.DataFrame(scores, columns=fields + ["score"])
    return {
        "samples": (dots, "二维高斯样本，右图额外生成 50 个点"),
        "marginal": (dots, "二维高斯样本的联合分布与分组密度"),
        "boundary": (
            pd.concat([dots, surface]),
            "分别用图中训练点拟合逻辑回归，网格为正类预测概率",
        ),
    }


def general_examples(seed: int) -> dict:
    """Use a fixed stream for the original general recipes."""
    rng = np.random.default_rng(seed)
    result = spatial(rng)
    names = [f"D{i:02d}" for i in range(1, 19)]
    result["overlap"] = (
        pd.DataFrame(
            {
                "dataset": names[:7],
                "ir_before": [4, 30, 8, 60, 2, 18, 9],
                "ir_after": [2, 4, 1, 5, 1, 3, 3],
                "r_before": [0.66, 0.76, 0.36, 0.47, 0.31, 0.14, 0.82],
                "r_after": [0.38, 0.25, 0.4, 0.15, 0.12, 0.09, 0.57],
            }
        ),
        "七组假设的前后观测值",
    )
    methods = ["Full", "Variant A", "Variant B", "Model C", "Model D", "Model E", "Model F"]
    table = pd.DataFrame(
        [
            (ds, m, v)
            for ds in names
            for m, v in zip(
                methods,
                rng.uniform(0.61, 0.78) + rng.normal(0, 0.039, 7) + np.linspace(0.095, -0.056, 7),
            )
        ],
        columns=["dataset", "method", "value"],
    )
    for kind in ("cd", "holm", "rankmap"):
        result[kind] = (table, "每个模拟数据集与方法对应一个 G-mean 汇总值")
    rows = [
        (ds, m, met, base + rng.normal(0, 0.019) + shift)
        for ds, base in zip(names[:9], rng.uniform(0.51, 0.81, 9))
        for met in ("AUC", "G-mean", "F1")
        for m, shift in zip(methods, [0.035, 0.025, -0.015])
    ]
    result["ablation"] = (
        pd.DataFrame(rows, columns=["dataset", "method", "metric", "value"]),
        "两个模拟消融版本，共用同一批数据集",
    )
    for kind, labels, xs, context in [
        ("learning", ["Training", "Validation"], range(1, 32), "5 次模拟重复的训练与验证 G-mean"),
        ("budget", ["Model A", "Model B"], range(1000, 16001, 1000), "5 次模拟重复的验证 AP"),
        (
            "sensitivity",
            ["AUC", "G-mean", "F1"],
            [1, 3, 5, 10],
            "18 个模拟数据集，目标 IR 为 1、3、5 和 10",
        ),
    ]:
        values = []
        for j, label in enumerate(labels):
            for u in names if kind == "sensitivity" else names[:5]:
                offset = rng.normal(0, 0.024)
                for i, x in enumerate(xs):
                    if kind == "sensitivity":
                        y = 0.85 - j * 0.093 - 0.0006 * (x - 2 - j) ** 2 + 0.008 * j * i
                    else:
                        y = 0.47 + (0.414 - 0.08 * j) * (1 - np.exp(-i / (len(xs) * 0.19)))
                    values.append((u, label, x, y + offset + rng.normal(0, 0.008)))
        result[kind] = (pd.DataFrame(values, columns=["unit", "series", "x", "value"]), context)
    truth = rng.binomial(1, 0.13, size=950)
    rows = [
        (m, i, t, expit(-3.25 + t * b + eps))
        for m, b in [("Model A", 3.1), ("Model B", 2.45)]
        for i, (t, eps) in enumerate(zip(truth, rng.normal(0, 1.45, len(truth))))
    ]
    pred = pd.DataFrame(rows, columns=["method", "id", "truth", "score"])
    for kind in ("pr", "roc", "calibration"):
        result[kind] = (pred, "同一批二分类模拟测试样本，少数类为正类")
    result["confusion"] = (
        pred.drop(columns="score").assign(pred=(pred.score >= 0.5).astype(int)),
        "二分类模拟测试样本，判定阈值为 0.5",
    )
    rows = [
        (m, f"C{i + 1:02d}", n, 80, rng.binomial(80, 0.91 - i * slope))
        for m, slope in [("Model A", 0.023), ("Model B", 0.014)]
        for i, n in enumerate(np.geomspace(1600, 5, 24).astype(int))
    ]
    freq = pd.DataFrame(rows, columns=["method", "group", "train_n", "test_n", "correct"])
    result["tail"] = (freq, "24 个模拟类别，每类测试样本数为 80")
    grouped = freq.assign(
        group=np.select([freq.train_n > 100, freq.train_n >= 20], ["Many", "Medium"], default="Few")
    )
    result["shot"] = (
        grouped.groupby(["method", "group"], sort=False, as_index=False).sum(),
        "按每类训练样本数分组，依次为超过 100、20 至 100、低于 20",
    )
    return result


def examples(selected: set[str] | None = None) -> dict:
    """Skip unrelated fixture families without reseeding any requested family."""
    # Match renderer modules, not atlas positions or display names. The streams
    # module has both the original online examples and the later fading protocol.
    groups = {
        tabular_examples: "rb_scores rb_space climb",
        simplicial_examples: "simplicial",
        mc_examples: "mc_geometry mc_noise",
        imaging_examples: "mask_checks patient_checks metric_conventions",
        region_examples: "region_terms region_compare region_overlay",
        voxel_examples: "voxel_metrics voxel_logits",
        fal_examples: "fal_panels fal_compare",
        grab_examples: "grab_dynamics grab_comparison",
        general_examples: "spatial comparison trends predictions tail",
        paper_examples: "resampling benchmark robustness diagnostics recognition factorial",
        domain_examples: "multilabel evaluation vision shift regression streams",
        further_examples: "locality incremental generation",
        classic_examples: "classic_sampling posthoc semi_tail",
        profile_examples: "graph_experiments open_world frequency_profiles",
        protocol_examples: "federated group_trajectories pu_trials disjuncts",
        acquisition_examples: "active_queries self_paced optimization",
        longitudinal_examples: "recommendation rare_labels fading",
        quality_examples: "generation_quality",
        budget_examples: "neighborhood sampling_budget",
        cost_examples: "cost_envelopes cost_intervals",
        diagnostic_examples: "subpopulation zero_targets rank_matrices continual",
        time_series_examples: (
            "event_ranges point_adjustment event_affiliation series_benchmark series_ranks rank_entropy"
        ),
        vision_specific_examples: (
            "lvis_inventory lvis_growth lvis_eval object_centers "
            "lvis_simulation acsl detector_profiles segmentation_profiles"
        ),
    }
    needed = set(PLOTS) if selected is None else selected
    require(needed <= PLOTS.keys(), "Unknown example ID")
    modules = {
        k: {
            "decayed_gmean": "fading",
            "minority_field": "evaluation",
            "climb_fone_time": "climb",
            "climb_bac_time": "climb",
        }.get(k, fn.__module__.rsplit(".", 1)[-1])
        for k, fn in PLOTS.items()
    }
    result = {}
    for factory, families in groups.items():
        kinds = {k for k, module in modules.items() if module in families.split()}
        if not needed.intersection(kinds):
            continue
        batch = factory(SEED)
        require(set(batch) == kinds, f"Unexpected examples from {factory.__name__}")
        result.update({k: demo for k, demo in batch.items() if k in needed})
    require(set(result) == needed, "Missing example generator")
    return result


def citation(paper: dict, loc: str, page: int | None) -> str:
    """Link to the checked version and page, keeping private manuscripts offline."""
    if not paper["url"]:
        return f"<li>{escape(paper['title'])} · {escape(loc)} · PDF p. {page}<br><small>{escape(paper['check'])}</small></li>"
    label = f"{paper['author']} · {paper['venue']} {paper['year']} · {loc}"
    url = paper_url(paper, page)
    if page:
        label += f" · PDF p. {page}"
    alternate = (
        f' · <a href="{escape(paper["alternate"])}" target="_blank" rel="noopener">相关版本或出版信息</a>'
        if "alternate" in paper
        else ""
    )
    if "implementation" in paper:
        alternate += f' · <a href="{escape(paper["implementation"])}" target="_blank" rel="noopener">作者代码与结果</a>'
    version = " · " + paper["version"] if "version" in paper else ""
    return (
        f'<li><a href="{escape(url)}" target="_blank" rel="noopener">{escape(label)}</a>{alternate}<br>'
        f"{escape(paper['title'])}<br><small>已核对{escape(paper['check'] + version)}</small></li>"
    )


def card(kind: str, style: dict, papers: dict, index: int, href: str) -> str:
    """Show a question, preview and provenance for one plot type."""
    urls = "".join(citation(papers[k], loc, page) for k, loc, page in source_locations(style))
    files = "".join(
        f'<a href="{kind}/{kind}.{ext}" download>{ext.upper()}</a>' for ext in ("pdf", "svg", "png")
    )
    name, group, question, basis, mapping, risk = [
        escape(style[s]) for s in ("name", "group", "question", "basis", "mapping", "risk")
    ]
    ref = f" --reference {REFERENCES[kind]}" if kind in REFERENCES else ""
    evidence_html = ""
    decision = ""
    if style.get("mode") != "adapted":
        evidence_html = (
            f"<p><b>原文定位</b>　{escape(style['section'])}</p>"
            f"<p><b>图形结构</b>　{escape(style['visual'])}</p>"
        )
        decision = f"<p><b>实现约定</b>　{escape(style['convention'])}</p>"
    fields = style["fields"]
    first, location = style["sources"][0]
    paper = papers[first]
    short = (
        f"{paper['author']} · 本地稿"
        if not paper["url"]
        else f"{paper['author']} · {paper['venue']} {paper['year']}"
    )
    kind_mode = evidence(style, papers)
    if kind_mode == "workshop":
        basis = "研讨会补充"
    domains = escape("|".join(style["domains"]))
    paper_ids = escape("|".join(k for k, _ in style["sources"]))
    terms = escape(search_terms(kind, style, papers))
    return f"""<article id="{kind}" data-group="{group}" data-domains="{domains}" data-papers="{paper_ids}" data-mode="{kind_mode}" data-terms="{terms}">
    <div class="tag"><span>{index:02d} &nbsp; {group} &nbsp; <kbd>{kind}</kbd></span><span>{basis}</span></div>
    <h2>{name}</h2><p class="question">{question}</p>
    <div class="source">{escape(short)} · {escape(location)} · <kbd>{escape(first)}</kbd></div>
    <a class="preview" href="{kind}/{kind}.svg" title="查看矢量图">
    <img src="{kind}/preview.png" decoding="async" loading="lazy" alt="{name}，模拟数据"></a>
    <nav>{files}<a href="{kind}.csv" download>示例 CSV</a>
    <a href="{href}" download="{kind}-style.json">样式 JSON</a><a href="{kind}/caption.md">图注</a><a href="{kind}/audit.json">记录</a></nav>
    <details><summary>论文出处与绘制方法</summary>
    <p><b>方向</b>　{escape(" · ".join(style["domains"]))}</p>
    <ul>{urls}</ul>{evidence_html}<p><b>绘图逻辑</b>　{mapping}</p>{decision}<p class="risk">读图提醒　{risk}</p>
    <p>输入字段</p><code>{escape(fields)}</code>
    <p>模拟数据重绘命令（在技能根目录运行，替换文件路径）</p>
    <code>python scripts/figures.py {kind} {kind}.csv out/{kind}{ref} --style {kind}-style.json --context "模拟数据" --demo</code>
    </details></article>"""


def describe_plot(atlas: dict, kind: str) -> str:
    """Explain a figure without loading experiment data or creating any files."""
    item = select(atlas, only=[kind])[kind]
    mode = evidence(item, atlas["papers"])
    lines = [
        f"{kind} · {item['name']} · {mode}",
        item["question"],
        "方向：" + " / ".join(item["domains"]),
    ]
    for key, loc, page in source_locations(item):
        p = atlas["papers"][key]
        label = f"{p['author']} · {p['venue']} {p['year']}" if p["url"] else p["venue"]
        lines.append(f"[{key}] {label} · {p['title']} · {loc}")
        if page:
            lines.append(f"PDF p. {page}")
        if p["url"]:
            lines.append(paper_url(p, page))
        if "alternate" in p:
            lines.append(p["alternate"])
        if "implementation" in p:
            lines.append("作者代码与结果：" + p["implementation"])
        if "version" in p:
            lines.append(p["version"])
    for key, label in (
        ("section", "定位"),
        ("visual", "版式"),
        ("mapping", "绘制"),
        ("convention", "约定"),
        ("risk", "边界"),
        ("fields", "CSV"),
    ):
        if key in item:
            lines.append(f"{label}：{item[key]}")
    if kind in REFERENCES:
        lines.append(f"示例参照参数：--reference {REFERENCES[kind]}（按实际输入核实）")
    return "\n".join(lines)


def build(
    out: Path | None,
    style: Path | None = None,
    theme: str | None = None,
    palette: str | None = None,
    *,
    only: list[str] | None = None,
    domain: str = "",
    query: str = "",
    mode: str = "",
    paper: str = "",
    resume: bool = False,
    list_only: bool = False,
    check: bool = False,
    describe: str = "",
) -> None:
    """Build a filtered offline gallery, list matches or validate all bindings."""
    require(
        not resume or (out is not None and not (check or list_only or describe)),
        "Resume requires an output directory, not an inspection command",
    )
    atlas = load_atlas()
    if describe:
        print(describe_plot(atlas, describe))
        return
    styles = select(atlas, only, domain, query, mode, paper)
    papers = {key: atlas["papers"][key] for item in styles.values() for key, _ in item["sources"]}
    domains = sorted({t for item in styles.values() for t in item["domains"]})
    public = sum(bool(p["url"]) for p in papers.values())
    workshop = sum(p.get("kind") == "workshop" for p in papers.values())
    summary = (
        f"{len(styles)} 种画法 · {public} 篇公开论文"
        + (f"（含 {workshop} 篇研讨会补充）" if workshop else "")
        + (f" · {len(papers) - public} 份本地稿" if len(papers) > public else "")
    )
    if list_only:
        print(summary + "\n方向：" + " / ".join(domains))
        for kind, item in styles.items():
            refs = "; ".join(
                f"[{k}] {papers[k]['author']} {papers[k]['venue']} {papers[k]['year'] or ''} {loc}"
                for k, loc in item["sources"]
            )
            print(f"{kind:<20} {item['name']} | {refs} | {item['fields']}")
        return
    if not check:
        require(out is not None and (resume or not out.exists()), "Choose a new output directory")
    selected = set(styles)
    data = examples(selected)
    validate_atlas(atlas, PLOTS, SOURCE_PLOTS, {k: data[k] for k in styles}, selected=selected)
    config = read_style(style, PLOTS)
    looks = {k: resolve(k, config, theme=theme, palette=palette) for k in styles}
    if check:
        print("图源、模板、配色、示例字段与绘图入口一致：" + summary)
        return
    records = {}
    for kind in styles:
        frame, context = data[kind]
        raw = frame.assign(demo=SEED).to_csv(index=False).encode("utf-8")
        records[kind] = (raw, context, REFERENCES.get(kind, ""))
    identity = signature(records, looks, {"styles": styles, "papers": papers})
    progress = Progress(out, list(styles), identity, resume)
    reused = 0
    for kind, (raw, context, ref) in records.items():
        files = bundle(kind)
        if progress.present.issuperset(files):
            reused += 1
            continue
        with tempfile.TemporaryDirectory(dir=out, prefix=".paperfig-") as work:
            stage = Path(work)
            source = stage / f"{kind}.csv"
            source.write_bytes(raw)
            render(
                kind,
                source,
                stage / kind,
                context,
                ref=ref,
                demo=True,
                look=looks[kind],
                preview=True,
            )
            progress.publish(stage, files)
    if "index.html" not in progress.present:
        with tempfile.TemporaryDirectory(dir=out, prefix=".paperfig-") as work:
            write_index(out, styles, papers, summary, Path(work))
            progress.publish(Path(work), ["index.html"])
    if resume:
        print(f"已复用 {reused} 种，补绘 {len(styles) - reused} 种")
    print((out / "index.html").resolve())


def write_index(out: Path, styles: dict, papers: dict, summary: str, stage: Path) -> None:
    """Assemble a standalone page from the rendered bundles and checked sources."""
    domains = sorted({t for item in styles.values() for t in item["domains"]})
    cards = [
        card(kind, item, papers, index, download_href(out / kind / "style.json"))
        for index, (kind, item) in enumerate(styles.items(), start=1)
    ]
    groups = sorted({item["group"] for item in styles.values()})
    template = (STYLE_FILE.parent / "gallery.html").read_text(encoding="utf-8")
    filters = {
        "MANUSCRIPTS": (
            '<option value="manuscript">本地稿件对照</option>'
            if any(item["mode"] == "manuscript" for item in styles.values())
            else ""
        ),
        "PAPERS": "".join(
            f'<option value="{escape(key)}">{escape(key)} · {p["year"] or "本地稿"} · '
            f"{escape(p['title'])}</option>"
            for key, p in sorted(papers.items())
        ),
        "DOMAINS": "".join(f"<option>{escape(t)}</option>" for t in domains),
        "GROUPS": "".join(f"<option>{escape(g)}</option>" for g in groups),
        "SUMMARY": summary,
        "CARDS": "\n".join(cards),
    }
    for key, value in filters.items():
        template = template.replace(f"@@{key}@@", value)
    (stage / "index.html").write_text(template, encoding="utf-8")


def main() -> None:
    """Expose the same plot IDs and source filters in batch mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="List IDs, sources and fields; no rendering",
    )
    action.add_argument(
        "--check", action="store_true", help="Validate the local atlas; no rendering"
    )
    action.add_argument(
        "--describe",
        default="",
        metavar="ID",
        help="Explain the figure and its source without rendering",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="Build just the selected templates")
    parser.add_argument("--domain", default="", help="Exact domain name from --list")
    parser.add_argument("--paper", default="", help="Exact source ID from --list, e.g. galaxy")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Verify a matching demo gallery and fill only missing outputs",
    )
    parser.add_argument("--query", default="", help="Search source titles and figure recipes")
    parser.add_argument(
        "--mode", choices=("source", "workshop", "manuscript", "adapted"), default=""
    )
    add_style_args(parser)
    args = parser.parse_args()
    if not (args.out or args.list_only or args.check or args.describe):
        parser.error("Supply an output folder, --list, --describe or --check")
    if args.out and (args.list_only or args.check or args.describe):
        parser.error("Inspection commands do not write files; omit the output folder")
    if (args.check or args.describe) and (
        args.only or args.domain or args.query or args.mode or args.paper
    ):
        parser.error("Use filters with --list or an output folder")
    try:
        build(**vars(args))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
