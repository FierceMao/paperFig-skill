"""Export a GitHub-friendly index of synthetic gallery previews only."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import tempfile

from gallery import SEED, examples
from paperfig.atlas import load_atlas, paper_url, source_locations
from paperfig.checkpoint import digest
from paperfig.data import require

GROUPS = {
    "采样与重叠": "Sampling and overlap",
    "跨数据集比较": "Across datasets",
    "消融与参数": "Ablations",
    "噪声与稳健性": "Robustness",
    "训练与成本": "Training cost",
    "预测与误差": "Predictions and errors",
    "长尾分布": "Long tails",
    "图与文本": "Graphs and text",
    "代价与评估": "Costs and metrics",
    "多标签与文本": "Multi-label data",
    "半监督与偏移": "Semi-supervision and shift",
    "开放集与异常": "Open sets and anomalies",
    "联邦与群体": "Federation and groups",
    "不平衡回归": "Regression",
    "数据流与漂移": "Data streams",
    "局部失败与集成": "Local errors and ensembles",
    "长尾生成": "Long-tailed generation",
    "推荐与曝光": "Recommendation",
    "主动学习": "Active learning",
    "文本与长尾": "Rare text labels",
    "长尾生成与评估": "Generative evaluation",
    "子群偏移": "Subpopulation shift",
    "检测与分割": "Detection and segmentation",
    "时序异常": "Time-series anomalies",
}


def cell(kind: str, record: dict, papers: dict) -> str:
    """Make a self-contained cell linking to the full preview and its source."""
    name = escape(record["name"])
    locators = []
    for key, loc, page in source_locations(record):
        paper = papers[key]
        label = escape(f"{key} · {loc}")
        if paper["url"]:
            url = escape(paper_url(paper, page), quote=True)
            locators.append(f'<a href="{url}">{label}</a>')
        else:
            locators.append("Local layout / 本地模板")
    links = " · ".join(locators)
    return (
        f'<td width="50%" align="center" valign="top"><a href="{kind}.png">'
        f'<img src="{kind}.png" alt="{name}" width="100%"></a><br>'
        f"<strong>{name}</strong><br><code>{kind}</code><br><sub>{links}</sub></td>"
    )


def index(atlas: dict) -> str:
    """Keep an ID-searchable, bilingual Markdown sheet for every recipe family."""
    styles = atlas["styles"]
    groups = list(dict.fromkeys(style["group"] for style in styles.values()))
    groups.sort(key=lambda group: list(GROUPS).index(group) if group in GROUPS else len(GROUPS))
    lines = [
        "# paperFig · Preview index / 全部图例",
        "",
        "[English](../../README.md) · [简体中文](../../README.zh-CN.md)",
        "",
        f"**{len(styles)} DEMOs.** All values are synthetic. Choose a question, open the preview at full size, then use its ID to generate a local CSV, caption and editable figure.",
        "",
        "所有预览使用模拟数据，不能当作论文结果。点击图片放大，点击出处核对原文。将命令中的图型编号换成任一缩略图下的编号。在仓库根目录运行：",
        "",
        "```bash",
        "python skills/paperfig-skill/scripts/gallery.py --describe minority_types",
        "python skills/paperfig-skill/scripts/gallery.py out/demo --only minority_types",
        "```",
        "",
        "[Catalogue / 图号与字段](../../skills/paperfig-skill/references/catalogue.md) · [Input guide / 数据口径](../../skills/paperfig-skill/references/guide.md)",
        "",
    ]
    for i, group in enumerate(groups):
        ids = [k for k, s in styles.items() if s["group"] == group]
        title = f"{GROUPS.get(group, 'Figures')} / {group} ({len(ids)})"
        lines.extend(
            [
                ("<details open>" if not i else "<details>"),
                f"<summary><strong>{escape(title)}</strong></summary>",
                "",
                '<table width="100%">',
            ]
        )
        for start in range(0, len(ids), 2):
            lines.append("<tr>")
            for k in ids[start : start + 2]:
                lines.append(cell(k, styles[k], atlas["papers"]))
            if start + 1 >= len(ids):
                lines.append('<td width="50%"></td>')
            lines.append("</tr>")
        lines.extend(["</table>", "", "</details>", ""])
    return "\n".join(lines)


def export(gallery: Path, out: Path) -> int:
    """Accept only a complete default gallery with regenerated fixture digests."""
    require(not out.exists(), "Choose a new preview directory")
    atlas = load_atlas()
    data = examples()
    manifest = json.loads((gallery / "manifest.json").read_text(encoding="utf-8"))["files"]
    require("index.html" in manifest, "Need a complete gallery")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".previews-") as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        for kind, style in atlas["styles"].items():
            folder = gallery / kind
            audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
            fixture, _ = data[kind]
            raw = fixture.assign(demo=SEED).to_csv(index=False).encode("utf-8")
            require(
                audit["kind"] == kind
                and audit["demo"] is True
                and audit["style"] == style
                and audit["sha256"] == digest(raw)
                and (gallery / (kind + ".csv")).read_bytes() == raw,
                f"Unexpected example or source metadata: {kind}",
            )
            png = (folder / "preview.png").read_bytes()
            require(
                png.startswith(b"\x89PNG\r\n\x1a\n")
                and digest(png) == manifest[kind + "/preview.png"]
                and digest((folder / "audit.json").read_bytes()) == manifest[kind + "/audit.json"],
                f"Invalid or modified preview: {kind}",
            )
            (stage / (kind + ".png")).write_bytes(png)
        (stage / "README.md").write_text(index(atlas), encoding="utf-8", newline="\n")
        require(not out.exists(), "Destination appeared during export")
        stage.rename(out)
    return len(data)


def main() -> None:
    """Keep data tables, raw evidence and local research files out of the public index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        count = export(args.gallery, args.out)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Exported {count} synthetic previews")


if __name__ == "__main__":
    main()
