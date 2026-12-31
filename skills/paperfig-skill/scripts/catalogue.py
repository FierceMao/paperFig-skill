"""Generate the readable Markdown figure index from the checked local atlas."""

from __future__ import annotations

import argparse
from pathlib import Path

from paperfig.atlas import STYLE_FILE, evidence, load_atlas, paper_url, source_locations

LABELS = {
    "source": "正式论文对照",
    "workshop": "研讨会补充",
    "adapted": "通用改编",
    "manuscript": "本地稿件",
}


def _source(paper: dict, loc: str, page: int | None) -> str:
    """Keep private sources local and public URLs tied to the correct version."""
    suffix = f" · PDF p. {page}" if page else ""
    if paper["url"] is None:
        return f"{paper['author']} · {loc}{suffix}"
    label = f"{paper['author']} · {paper['venue']} {paper['year']} · {loc}{suffix}"
    url = paper_url(paper, page)
    return f"[{label}]({url})"


def markdown(atlas: dict) -> str:
    """Render one table per question family, listing each figure exactly once."""
    papers, styles = atlas["papers"], atlas["styles"]
    domains = sorted({domain for style in styles.values() for domain in style["domains"]})
    groups = list(dict.fromkeys(style["group"] for style in styles.values()))
    public = sum(bool(p["url"]) for p in papers.values())
    lines = [
        "# 从实验问题选图",
        "",
        f"{len(styles)} 种画法，{len(domains)} 个可交叉筛选的方向，{public} 篇公开来源。"
        "研讨会、改编和原图对照分别标注。公开来源包括通用统计方法论文。",
        "",
        "先按问题找模板，再在技能根目录运行 `python scripts/gallery.py --describe 图型`"
        " 查看版本、计算、近似和限制。用 `python scripts/gallery.py out/sample --only 图型`"
        " 查看模拟 CSV 和绘图示例。方括号表示可选字段。页码按核对的 PDF 版本从 1 起计，"
        "链接可能指向出版页。不同协议不能直接比较。",
        "",
        "[字段与统计口径](guide.md) · [样式与配色](styling.md) · [完整图源记录](atlas.json)",
        "",
        "## 研究方向",
        "",
        "用 `--list --domain 方向名` 精确筛选；同一图可以属于多个方向。"
        "按文献查图见下方[论文索引](#论文索引)。",
        "",
    ]
    for domain in domains:
        matches = [f"`{k}`" for k, s in styles.items() if domain in s["domains"]]
        lines.append(f"- **{domain}**：{'、'.join(matches)}")
    lines.extend(
        [
            "",
            "## 论文索引",
            "",
            "例如 `python scripts/gallery.py --list --paper smote --mode source` 仅列 SMOTE 的正式论文对照。"
            "省略 `--mode` 也会列出明确引用该论文的通用改编。年份按所列出版版本记录。",
            "",
            "| 编号 | 论文与版本 | 直接对照 | 通用改编 |",
            "|---|---|---|---|",
        ]
    )
    for key, paper in sorted(papers.items()):
        direct, adapted = [], []
        for kind, style in styles.items():
            if any(source == key for source, _ in style["sources"]):
                target = adapted if style["mode"] == "adapted" else direct
                target.append(f"`{kind}`")
        title = paper["title"].replace("|", "&#124;")
        if paper["url"]:
            title = f"[{title}]({paper_url(paper)})"
        if "implementation" in paper:
            title += f" · [作者代码与结果]({paper['implementation']})"
        details = f"{paper['author']} · {paper['venue']} {paper['year'] or ''}".rstrip()
        if paper.get("online"):
            details += f"（在线 {paper['online']}）"
        lines.append(
            f"| `{key}` | {title}<br>{details} | {'、'.join(direct)} | {'、'.join(adapted) or '无'} |"
        )
    for group in groups:
        lines.extend(
            [
                "",
                "## " + group,
                "",
                "| 问题与模板 | 依据 | CSV 表头 |",
                "|---|---|---|",
            ]
        )
        for kind, style in styles.items():
            if style["group"] != group:
                continue
            refs = "<br>".join(
                _source(papers[k], loc, page) for k, loc, page in source_locations(style)
            )
            label = LABELS[evidence(style, papers)]
            question = style["question"].replace("|", "&#124;")
            lines.append(f"| {question}<br>`{kind}` | {label}<br>{refs} | `{style['fields']}` |")
    lines.extend(["", "由 `scripts/catalogue.py` 从 atlas.json 生成，修改图源后需同步更新。"])
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write only the derived catalogue, and only upon explicit request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update references/catalogue.md")
    args = parser.parse_args()
    content = markdown(load_atlas())
    if args.write:
        path: Path = STYLE_FILE.with_name("catalogue.md")
        path.write_text(content, encoding="utf-8", newline="\n")
        print(path)
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
