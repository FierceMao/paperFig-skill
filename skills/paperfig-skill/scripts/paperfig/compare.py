"""Build an offline comparison from independently rendered figure bundles."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from .data import require
from .style import download_href


def write_comparison(out: Path, axis: str, names: list[str]) -> None:
    """Verify common data and statistics before advertising interchangeable styles."""
    cards = []
    baseline = None
    for name in names:
        audit = json.loads((out / name / "audit.json").read_text(encoding="utf-8"))
        invariants = {
            k: audit[k]
            for k in ("kind", "sha256", "statistics", "reference", "demo", "context", "rows")
        }
        if baseline is None:
            baseline = invariants
        require(invariants == baseline, f"Experiment changed while rendering {name}")
        kind = audit["kind"]
        appearance = audit["appearance"]
        colors = "".join(
            f'<i style="background:{c}" title="{c}"></i>' for c in appearance["colors"]
        )
        links = "".join(
            f'<a href="{name}/{kind}.{ext}" download>{ext.upper()}</a>'
            for ext in ("pdf", "svg", "png")
        )
        cards.append(f"""<article>
        <header><strong>{escape(name)}</strong><div>{colors}</div></header>
        <a class="plot" href="{name}/{kind}.svg"><img src="{name}/{kind}.svg"
        alt="{escape(name)}"></a>
        <small>{escape(audit["font"])} · {appearance["font_size"]} pt · {appearance["dpi"]} dpi</small>
        <nav>{links}<a href="{download_href(out / name / "style.json")}" download="{name}-style.json">样式 JSON</a>
        <a href="{name}/caption.md">图注</a></nav></article>""")
    title = "调色板对照" if axis == "palettes" else "版式对照"
    label = "模拟数据 · " if audit["demo"] else ""
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PaperFig | {title}</title>
    <style>
    *{{box-sizing:border-box}}body{{max-width:1240px;margin:22px auto;padding:0 16px;background:#f7f8f8;
    font:15px/1.55 "Microsoft YaHei",Arial,sans-serif;color:#192d3f;overflow-wrap:anywhere}}
    h1{{font-size:22px;margin-bottom:4px}}h1 span{{color:#006753;font:700 25px Georgia}}
    p{{margin:6px 0 18px}}main{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
    article{{padding:16px;background:white;border:1px solid #d7e0e3;border-radius:6px}}
    header,nav{{display:flex;flex-wrap:wrap;gap:14px;align-items:center}}
    header{{justify-content:space-between;font-size:18px}}header div{{display:flex;gap:3px}}
    i{{width:19px;height:16px}}.plot{{display:block;margin:12px 0}}
    img{{display:block;width:100%;height:315px;object-fit:contain}}
    small{{color:#576676}}nav{{padding-top:10px}}a{{color:#125789}}
    @media(max-width:780px){{main{{grid-template-columns:1fr}}img{{height:auto}}}}
    </style><h1><span>PaperFig</span>　{title}</h1>
    <p>{label}{escape(audit["style"]["name"])} · 输入与统计记录已核对一致</p>
    <main>{"".join(cards)}</main></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
