---
name: paperfig-skill
description: "为不平衡学习、PBLO、过采样、代价敏感与集成、长尾识别、目标检测、图像分割、图学习、小析取项、主动学习、联邦与子群、多标签、回归、漂移、时序异常事件及分布外检测选择并绘制有论文出处的实验图。按研究问题检索原图与统计逻辑，生成可筛选的离线图册，用 CSV 绘制可编辑图、切换配色与版式、核对分组和误差。Use for literature-grounded experiment figures, event detection metrics, paper figure curation and Matplotlib styling; not manuscript writing or full model reproduction."
---

# PaperFig

先找出读者要判断的事实，再决定图形。用用户的语言解释，默认中文。用户只找样式时给原文和预览，只画图时不扩展成综述或重跑实验。

## 按任务使用

- **选图**。先用 scripts/gallery.py --list --query 关键词 做全文检索，按论文编号精确筛选用 --list --paper 编号。或查 [选图目录](references/catalogue.md)，再用 --describe 图型 获取原始图号、版本、字段、计算、约定与风险。完整机器索引见 [atlas.json](references/atlas.json)。优先给一张主图和必要的互补图，说明比常见画法多看到了什么、不能推断什么。区分 source（期刊或会议原图对照）、workshop（研讨会补充）、manuscript（本地稿件）和 adapted（通用改编）。原图对照不保证像素一致，稿件与通用模板不可当作外部验证。引文给原论文链接、发表场合、年份和图号。
- **收集新样式**。遵循 [收集与扩展规则](references/collect.md)。用户给定论文、期刊、会议或年份时以其范围为准。检索时打开原始来源查看图注和图像，不能凭标题、图片搜索或模型记忆认定某篇论文使用了某种画法。持有对应版本 PDF 时用 scripts/verify_sources.py 检查每个图号的物理页，再逐图对照正文、图注、色值与坐标变换。文字命中不是视觉核验。
- **做图册**。用 scripts/gallery.py 生成离线目录，打开 index.html。用 --only 选择图型，--domain 指定方向，--mode source 排除研讨会、本地稿和改编。只收录模拟样例。正文和补充材料要区分，来源链接需要联网。不要把用户的稿件数值、路径或论文截图放进公共图册。生成中断时，先核对原指令、清单和目标目录，使用原参数加 --resume 续画；校验失败换新目录，不自动覆盖成品。
- **画正式图**。查 [字段与统计口径](references/guide.md)，检查原始表头、数据单位、划分及主张。保留原表，另存规范化 CSV 并记录转换。用 scripts/figures.py 绘制。没有所需数据时列出缺项和最小字段示例，不能造点、补齐基线或倒推每折结果。确实只需示意时开启 --demo。
- **重绘作者结果**。仅在有相应版本的数据时使用专用转换器。RBU 见[可执行核验示例](references/guide.md#近邻采样与训练预算)，可用 scripts/prepare_rbu.py 从作者 CSV 准备图 4、5，另有原论文 PDF 时才生成图 6 和系数对照。不要把整份数据的事后描述送回建模。
- **表格不平衡**。按[输入与证据等级](references/tabular.md)选择 CLIMB、RB-CCR、Simplicial SMOTE、SMOTE 距离实验或 MC-CCR。分开处理原始折记录、印刷值、读图坐标和模拟。复刻原图横线不能替代对自有数据重做检验；先确认硬预测 AUC、比值平均次序和训练标签噪声的分母。
- **检测与分割**。先查[实例、正图与像素统计](references/guide.md#检测与分割)。仅当文件版本匹配时，用 scripts/prepare_lvis.py 和 scripts/prepare_acsl.py 从发布标注整理训练与验证表。scripts/simulate_lvis_ap.py 只做高斯分数模拟，不能当成检测模型的观测结果。
- **时序异常**。按[点、事件与序列](references/guide.md#时序异常检测)选择单位。用 scripts/prepare_tsb.py 核对评估名单、序列分数和配对排名，或用 scripts/prepare_events.py 整理作者标签与预测。按时间划分，验证段固定阈值，点调整仅用于事后评价。不能把 VUS-PR 汇总分倒推成逐点异常分数。
- **只有 PDF 时**。见[原表转换](references/guide.md#没有训练记录时)。核实版本后用 scripts/prepare_tables.py 从 treeprior、fedlc、subpop、rigor 生成可核对的绘图输入。分清逐数据集和已发表组均值、训练零频和测试缺测、方法误差和差值区间。没有逐箱、逐批或配对观测时不能恢复它们。

- **联邦长尾**。按[联邦实验的输入与核验](references/federated.md)区分总体失衡、客户端异质性、标注预算、通信轮次和优化步。FairFAL 用配对种子比较查询器；Fed-GraB 先复核梯度与先验的定义。均值曲线不能恢复逐次检验，矢量路径不能充当逐步日志。
- **医学图像**。先确认评价单位是像素、体素、病灶、图像还是患者，再查[分割输入与核验](references/imaging.md)。只有图表时区分印刷均值、几何读数与公式验证。严禁根据均值生成病例散点。确认切片已获授权、脱敏和配准后才能在本地处理；含内嵌像素的 CSV 与图都属于敏感数据。

## 先确认数据含义

- 记录实验单位、训练与评估范围、对照方法、标签方向、指标单位、类别顺序和不确定性定义。只在训练折拟合预处理、采样、邻域和频数分组。不能把不同数据集、重复划分和时间步混成一组独立重复。
- 不把 KDE 当分类器边界、类内低覆盖当作少数类、分组准确率当作类别宏平均、分布外误收当作已知长尾类错分。按 [字段说明](references/guide.md) 检查任务边界。PR、阈值、校准和代价问题需要不同输入。
- 做[代价比较](references/guide.md#代价部署与配对)时区分训练比例、部署先验和误报与漏报损失。两个分类器的差值区间需要同一测试样本上的联合预测。不能用两张独立混淆矩阵替代，也不能按测试集下包络事后选分类器。
- 当论文只写明部分操作时，列出实现约定，不能用模拟数值、手工常量或猜测的误差棒填补原实验。观察到差异不等于显著、等效或因果。量纲、角色或目标不匹配时改用明确标注的通用模板。

## 换样式

用户要求统一论文风格、单独改一张图或试色时，读 [样式规则](references/styling.md)。优先沿用项目已有的样式文件。项目模板见 [project-style.json](references/project-style.json)，复制到项目再修改。把版式和画法分开，换样式不能重算实验、改阈值、改分母或隐去负值。不要用后期重绘替代原始数值。

- 原图对照默认按各自的 source 色板绘制，通用图默认 classic。专色表是依原图整理的近似色值，非出版商标准。全文统一用 --style 指向同一个 JSON。方法集合不同时在 series 按完整名称绑定。空间图用 roles 配置样本来源。
- 一次比较四套配色用 --compare palettes，比较三种版式用 --compare themes。将输出的 index.html 和各自的 style.json 交给用户。只需要一种时用 --theme 或 --palette，不批量生成。
- 重绘时检查新旧 audit.json 的 sha256、reference、statistics 与数据来源。相同输入若统计结果不同，先定位原因。审阅图注是否还匹配当前图例和符号。

## 快速运行

以下路径相对本 skill 根目录，执行时转换为绝对路径。输出放在用户项目的新目录，不写回 skill。Python 3.10 及以上，环境要求见 [依赖](scripts/requirements.txt)。在 Windows 上可先用 py -3.10 检查所需包。切勿假定默认 Python 有绘图库。

```powershell
py -3.10 -B scripts/gallery.py --list --query "过采样"
py -3.10 -B scripts/gallery.py --list --paper galaxy --mode source
py -3.10 -B scripts/gallery.py --describe pblo_density
py -3.10 -B scripts/gallery.py D:/work/figure-gallery --only pblo_density boundary paired_roc_pr
py -3.10 -B scripts/figures.py ablation D:/work/ablation.csv D:/work/fig-ablation --reference PBLO --context "18 个数据集，每个值为同一评估协议下的测试集均值，指标以比例输入"
py -3.10 -B scripts/figures.py pr D:/work/scores.csv D:/work/fig-pr --context "外部测试集，标签 1 表示少数类，得分为正类概率"
```

将示例路径和说明替换为已核实的实际条件。允许为不同论文调整图宽和标签。改变分组、阈值、权重或检验定义属于改变计算口径，另建定制版并补测试、图注和审计记录。没有同义模板时，明确为定制图，不能把旧模板的统计量换一个轴名就使用。

## 交付前

1. 对照原文、日志或原表抽查数据行、差值方向、误差带、配对数量与类别顺序。区分论文汇总值重绘、自己跑出的数据和模拟示意。只重绘汇总值不能宣称复现了实验。
2. 默认 Times New Roman，优先英文短轴名。图内仅保留坐标、图例、必要标注与子图标识。单独提供正式图注，写明对象、实验条件、统计单位、样本数、颜色或符号、误差含义。未估计的误差或显著性不能补画。
3. 查看 PDF 渲染或 PNG，按目标栏宽检查裁切、字形、重叠、灰度和对数轴。核查 audit.json 中的字体及统计值。提供可编辑 SVG、PDF、PNG（默认 300 dpi）、caption.md、style.json、audit.json 和重绘命令。必要时从索引补全图源链接。
4. 说明最重要的观察与适用边界，保留负结果。服务于论文时只交图和图注，不主动代写论文章节。
