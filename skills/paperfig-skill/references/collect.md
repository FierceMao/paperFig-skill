# 增补图源

## 选入范围

按研究问题检索。优先在 JMLR、JAIR、IEEE TPAMI、IEEE TNNLS、Pattern Recognition、Machine Learning，以及 NeurIPS、ICML、ICLR、KDD、AAAI、CVPR、ICCV、ECCV 等同行评审期刊与主会寻找直接相关论文。此列表是检索范围，不是分区或等级证明。用户指定 CCF、JCR 等口径时核对所指版本，不自行替换。区分主会、研讨会、补充材料和预印本。除非专门要求，不将只有预印本的文章计入已发表库。

优先找能回答以下问题的图。仅当直接论文没有清晰范例时，再借用通用统计或可视化方法论文，并注明用途。

| 目标 | 英文检索词示例 | 读图时必须确认 |
|---|---|---|
| 过采样与邻域 | synthetic oversampling, class overlap, decision region, minority prototype | 显示的是原始点、生成点、被删点还是预测网格 |
| 局部失败 | small disjunct, borderline, neighborhood hardness, minority recall | 区域定义、划分时间、区域样本数及错误分母 |
| 稳健性与比较 | imbalance ratio, parameter sensitivity, ablation, multiple classifiers | 对照方法、重复单位、检验族、效应方向 |
| 预测质量 | precision recall, calibration, confusion matrix | 正类、得分、阈值、数据划分 |
| 长尾识别 | many-shot, few-shot, class frequency, per-class error | 分组阈值、训练频次、微平均或宏平均 |
| 训练代价 | training budget, training instances, sample efficiency | 横轴为 epoch、处理样本数、耗时还是资源开销 |
| 主动学习与增量回放 | annotation budget, query yield, rehearsal, replay buffer | 样本池与独立测试集、每批与累计量、旧类与新类、训练阶段 |
| 时序异常 | range-based recall, point adjustment, anomaly ratio, VUS-PR | 逐点、逐事件还是逐序列，阈值来源、时间隔离及是否用了测试真值 |
| 医学图像 | lesion detection, region-size bias, small structures, logit shift | 病例与切片是否混用，体素归约、后处理、空掩膜及边界距离的定义 |

## 核对与归档

若核读了论文作者的实现，可在作者稿和正式版之外增加 `implementation`，使用指向具体提交的 HTTPS 链接；说明哪些细节来自源代码、哪些来自正文。不要将运行脚本所用的私有路径、上游项目、数据或原图打包进技能。

1. 记录检索日期、平台、关键词、年份和纳入范围。看会议官网、出版社或作者论文，并在正文、补充材料中核对题名、作者、场合、年份和图号。优先选直达原文的链接。作者版与正式版图号不一致时，注明所用版本。不要声称穷尽顶刊顶会。
2. 定位图注，阅读正文如何解释图形，并实际查看原图。确认面板布局、数据粒度、轴与尺度、颜色映射、图例、统计量和不确定性。若只能核对图注，标成“原文与图注”，不推测未看到的配色、点形或视觉细节。未核实的候选文件单独放用户输出目录，不与已核实图源混排。
3. 每一条都回答“原图画什么、能借用什么、为当前任务改变了什么、结论边界是什么”。同种样式的多个实例合并为多篇来源。同篇论文按 DOI 或规范题名去重。仅保留索引、要点和自绘示例，不打包论文、原图或未公开实验数据。
4. 优先将新候选和预览放在工作目录，用户明确要求扩库时才编辑 skill。同一原图的另一个镜像是版本链接，不作为新论文。原图对照只保留一个直接图源；通用改编可列多篇。跨论文借用设计时逐项交代差异。真实数据重绘、仅按原图逻辑自绘、通用改编和原文截图不可混称。

## 注册及检查

- 在 [atlas.json](atlas.json) 的 papers 中登记唯一短键（小写字母开头，后接小写字母、数字或下划线）、author、venue、year、title、url、check；有需要加 alternate、version。核对预印本与录用版的图号；有在线年和卷期年时注明区别。研讨会使用 kind=workshop，本地稿件 kind=manuscript、url=null、year=null，不存私人路径。
- styles 的必填信息为 name、group、domains、question、mode、basis、sources、mapping、risk、fields。mode 取 source、manuscript 或 adapted。sources 每项为论文键和定位文本。非改编模板另填 PDF 物理页 page、章节 section、图形结构 visual 和实现约定 convention；正式来源、研讨会、本地稿分开统计。
- 实现与绘图函数同签名，复用 scripts/paperfig 下的校验与面板函数。原图模板在 sources.py 注册，配色写入 [source-colors.json](source-colors.json)。通用模板在 figures.py 注册。只在有明确实验设计时放行 data.py 中的跨数据集、重复或折次字段；不能为适应有误输入而关闭校验。
- 给 gallery.py 注册独立固定种子的模拟数据，字段与索引一致，不改变旧示例的随机序列。有必要时向 atlas.py 的 RELATED 加方法常用名。添加独立手算基准、非法输入和换色不改变统计量的测试。不发布未核对原图的候选、外部 PDF、重绘所用私人数据或本机路径。
- 在技能根目录生成只读目录、检查绑定和数值，再渲染新目录。检查布局、单位、条件分母、阴影、单色、全量导出和原文链接。新增来源须至少有一个直接对应画法。用 `--list --paper 编号` 检查论文反查，`--query` 是全文检索，可能包含仅提及该方法的其他论文。图册离线浏览，查阅外部证据才需网络。

```powershell
python -B scripts/catalogue.py --write
python -B scripts/gallery.py --check
python -B -m unittest discover -s scripts
python -B scripts/gallery.py out/check
```

## 用本地 PDF 检查图号

只核对自己持有的版本，不代为下载。需要 Poppler 的 `pdftotext`。在技能根目录运行，第一项参数可为按编号命名的 PDF 目录（如 `papers/mltext.pdf`），或私有的 UTF-8 JSON 路径表（如 `{"mltext":"papers/huang.pdf"}`，相对路径按 JSON 文件所在目录解释）。不要把路径表或论文提交入库。

```powershell
python -B scripts/verify_sources.py papers --paper mltext
python -B scripts/verify_sources.py local.json --paper mltext fedlc --output checked.json
python -B scripts/verify_sources.py papers --output public.json
```

- 默认只查公开论文的直接对照，包含研讨会；不查通用改编。公开图册不收录私稿。若自行在本地扩展，须用 `--paper` 显式指定其编号才会检查私稿。报告不含本机路径或正文，不写入私稿指纹，不覆盖已有文件。
- 图号用 `Fig. 2`、`Fig. 1(a,b)` 或 `Figs. 2–3`。跨页时明确登记 `"page": 2, "figure_pages": {"2": 2, "3": 8}`，逐号填写。未指定时，多图共用同一物理页。页码从 1 开始，版本可能带有额外封面。一个子图编号不代表其所有分面已经核过。
- `caption_pattern` 表示目标页检测到图号及冒号或句点，可能误中正文；`mention_only` 只有图号；`not_found` 无可匹配文字；`missing_pdf`、`read_error` 表示文件缺失或读页失败。全部命中图注格式时退出码 0，有待复核项为 1，参数或依赖错误为 2。扫描件、图注未加标点和多栏排版可能漏检。
- 对照原题名与版本，核实每一页的图像、标签和方法。用公开 PDF 的 SHA-256 比对是否仍为同一文件；同号图可出现在完全不同的论文中。切勿凭该工具宣称已核对配色、实验或结论。例：[Huang 等，图 2](https://aclanthology.org/2021.emnlp-main.643.pdf#page=2) 与[图 3](https://aclanthology.org/2021.emnlp-main.643.pdf#page=8) 的频数轴、热图着色变换均不同。

## 跨领域检索

- 代价与部署：cost curve、ROC convex hull、operating range、paired errors。区分部署先验、训练比例与代价方向；先核对恒定预测是否参与下包络，再解释差值与区间。

- 图学习与半监督：topology imbalance、training-set selection、labeled/unlabeled prior、pseudo-label alignment。确认条件是真类还是预测类、真实标注是否只用于事后诊断。
- 多标签、检测与分割：co-occurrence、positive/negative gradient、rare-category AP、pixel frequency。按样本、标签、目标或像素分别核对分母。
- 连续目标、在线漂移和转移：target density、imbalanced regression、prequential、label shift。确认训练期、窗口、重置规则和样本量轴。
- 子群、联邦、PU 和开放集：worst group、non-IID client、class prior、OOD、false acceptance。分别明确群体、客户端、未标注混合及未知类，不以长尾多分类代替。
- 小析取、推荐和长尾生成：small disjunct、rule coverage、popularity bias、mode coverage。说明覆盖单位，区分累计交互量与物品数量，区分生成质量与类别覆盖。
