# 选版式，换配色

输入数据与图形选择保持独立。给同一篇稿件准备一份可读的 UTF-8 JSON。从 [project-style.json](project-style.json) 起步，或直接复用任意输出目录里的 style.json。使用普通双引号，不能写注释或重复键。

## 最常用的操作

| 需要 | 附加到现有命令的参数 |
|---|---|
| 恢复对应论文或稿件的近似色板 | `--palette source` |
| 保留同一套设计 | `--style path/to/style.json` |
| 不改字体，仅换黑白 | `--style path/to/style.json --palette mono` |
| 固定配色，仅换报告版式 | `--style path/to/style.json --theme talk` |
| 给同一份输入试色 | `--theme paper --compare palettes` |
| 在同一配色下看三套版式 | `--palette ocean --compare themes` |
| 让图册应用项目设计 | `python scripts/gallery.py out/gallery --style my-paper.json` |

`--compare` 仅供 figures.py。不能同时指定正在比较的维度。输出的每一版都能独立使用，index.html 并排显示。图册里的“样式 JSON”下载名带图型前缀，重用时指向实际文件。

原图对照、稿件及研讨会模板默认用 [source 专色表](source-colors.json)，参考所核对版本中的主要色相和系列次序。通用改编没有专色表，指定 source 时会回退到 classic。`--compare palettes` 只比较四种通用配色；要看原色请另输出一份 source。颜色、字体和边距是可重复的近似，不能视为出版方的原始色值或逐像素复刻。

版式有 paper（Times New Roman、8.5 pt）、compact（Times New Roman、8 pt、无网格）与 talk（Arial、11 pt，图例在上）。调色板有 classic（蓝橙绿）、ocean（青紫红）、contrast（深蓝与赭橙）和 mono（灰度）。这些是本项目自定义方案，没有期刊官方认证。版式 scale 是相对原图尺寸的缩放比例，精确印刷栏宽仍需排版后复核。

## 配置字段

- theme 和 palette 选用 [预设表](themes.json)。用 colors 指定 2 至 24 个 #RRGGBB 色值时会替换循环色。颜色不足会循环，检查各方法是否可辨。ink、muted、grid_color 分别控制正文与坐标、参照线和网格。
- font、font_size、line_width、marker_size、scale、dpi、band_alpha 控制字体、字号、线宽、点大小、画布比例、栅格分辨率和标准差带透明度。grid 为布尔值，legend 取 top 或 bottom。字体缺失时会回退，实际字体见 audit.json 的 font。
- series 按表中标签匹配，包括消融变体、趋势序列、预测曲线和长尾方法。属性为 color、marker 和 linestyle。通用图依照排序后的标签分配；原图对照也会使用输入顺序或论文指定的系列顺序。方法集合有变化时，显式固定整个系列的样式。线型仅对连线适用，点型仅对点适用。
- roles 用于 samples、marginal、boundary。键名见 [字段说明](guide.md)，可改 color 与 marker。网格不是样本角色。部分热图另有论文专属渐变，改色后检查图例、单元格文字和背景对比度。排名图、重叠度图使用具有统计含义的固定点形，不按方法名换形。
- plots 的键是图型 ID，例如 pr。值是只对该图型启用的同类字段。单个图号需差异化时，另存一份 style.json。请勿在这里填阈值、指标和训练参数。
- 同一字段优先级为命令行、该图型、项目全局、内置默认。显式指定 --palette 会重置全部颜色，包括方法和角色专色，保留点型和线型。--theme 会重置该版式控制的属性。JSON 内的 palette 与同层专色共存。要保留项目专色并切换其余颜色，直接修改项目的 palette，删除同层自定义 colors。
- 导出的 style.json 是当前图的完整外观快照，包含已解析的设置，不包含其他图型的覆盖规则。整篇论文共用源项目 JSON，精确复用单图用快照。更换电脑时同时核对字体和库版本。

## 换色后的核对

1. 核对审计文件中 `sha256`、`reference` 和 `statistics`。换色前后应相同。检查 `font`、`palette_mode` 和 `appearance` 是否符合要求；source 是保留专色的状态，restyled 是重新设色，general 是通用画法。这与图源证据类型是两套不同字段。
2. 不是所有图都有可替换的 marker、系列或图例。某些面板的位置、符号与线宽按原论文固定；改变主题不会重新安排子图，也不会换掉语义性符号。灰度请复核相邻系列可辨性。重绘后检查截断轴、误差线和图注，避免仍用旧颜色指代方法。
3. 文字标签不解析数学源码。使用文本符号或制图工具的专用处理；对数轴用 `paperfig.layout.log_ticks`，在 PDF 与 SVG 验收刻度，避免公式控制字符直接印出。

## 扩展

共享校验在 scripts/paperfig/data.py，通用布局在 layout.py，原图面板在 panels.py，样式解析在 style.py。查看 sources.py 中的原图映射与 figures.py 中的通用图型。每个渲染器接收数据、图型 ID、参照值和 Look，返回 Matplotlib Figure、图注说明、可序列化的统计记录。禁止通过改颜色调整数据筛选、显著性阈值和参照组。新增预设使用短英文键，保留现有键，运行全部样例及对照测试。
