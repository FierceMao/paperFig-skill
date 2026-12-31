# 绘图数据与解释边界

UTF-8 CSV 首行为字段名。命令用法为 `python scripts/figures.py 图型 输入.csv 新目录 --context "核实后的实验说明"`。准确率、概率等通常按 0 到 1 输入；计数、名次、时间、代价和误差按所选模板的定义。通用排名和消融图的得分按越大越好处理，posthoc_pair 输入名次且 1 为最佳。除明示允许的维度外，先固定数据集、分类器、指标、训练协议和划分。脚本会拒绝常见的混合列、空值和重复键，但无法核实样本实际来自哪个划分。输出不覆盖已有目录。

## 先查输入，再决定画法

1. 在 [完整目录](catalogue.md) 按研究问题找图，或运行 `python scripts/gallery.py --list --query "多标签"`。再用 `python scripts/gallery.py --describe 图型` 查看原论文、统计单位、字段、假设和风险；`python scripts/gallery.py out/example --only 图型` 会给出可打开的 CSV 示例和图形。
2. 审核数据来自训练、验证、测试还是正式论文的汇总表。保留样本、划分、数据集和重复 ID，不从均值或图片倒推出虚构的观测值。先固定模型或数据版本、类别编码、估计目标和阈值，不能反复在测试集选图调参。
3. `--context` 写明来源、对象、样本量、版本、单位、评估范围和预先规定的统计协议。输出图注需复核。正式 CSV 不能由示例删去 demo 标志冒充。原图有误差带但新数据没有重复记录时，换用可支持的图，不能补造不确定性。
4. 命令行中只有下列模板接受 `--reference`：sensitivity 用基准 x；ablation、holm、pairwise、pblo_significance、posthoc_pair、nb_outcomes、type_ranks 用完整方法或固定对照；climb_runtime、climb_fone_time、climb_bac_time 用未修改的基准方法（例如 Base）；diversity 的 author-bars 与 phoneme_diversity 的 paper 指定不同的原文对照口径。方法名须与 CSV 对应，示例参数不可直接代入另一项实验。

## 先按论文查，还是按关键词查

- 已知原文时，在[论文索引](catalogue.md#论文索引)查编号。例：`python scripts/gallery.py --list --paper galaxy --mode source` 只返回该文的图 4、5。省略 `--mode` 会保留明确引用这篇论文的改编模板。全文检索 `--query GALAXY` 也包括在实现说明中提到它的其他论文。
- 图册首次生成必须用新目录。若生成被打断，保持选择范围、程序、依赖版本和样式不变，按原命令加 `--resume`。如 `python scripts/gallery.py out/sample --only query_yield hardness_bins --resume`。无清单、现存文件有修改或输入不一致时会停止。正在写入的临时目录不属于成品，不要手动把其中的文件补入图册。请勿同时向同一目录运行两个任务。
- 续画只恢复图册生成，不是模型训练断点，也不能使会话自动启动。全量生成时 `manifest.json` 记录页和文件的 SHA-256，单张图仍以 `audit.json` 说明统计口径。正式实验用 `figures.py`，始终使用新目录。

## PBLO 稿件专用

| 图型 | 必要字段 | 与本地稿的关系 |
|---|---|---|
| pblo_density | method role x y [gmean] | 图 4：双组高斯核密度底色叠加散点，没有分类器。可选 gmean 须来自同一协议，每方法内唯一。 |
| pblo_significance | dataset method value | 图 5：同一测试指标的平均秩与固定对照 Holm 联图。传 `--reference PBLO` 或实际对照名。 |
| pblo_marginal | method role x y | 图 6：图 4 的密度底色加两轴按角色分开的峰值归一化 KDE，峰高不表示样本量。 |
| pblo_sensitivity | dataset target_ir metric value | 图 7：AUC、G-mean、F1 跨数据集等权均值和样本标准差，及相对 target_ir=1 的百分点变化。 |

- 图 4、6 只接受 majority、minority、synthetic。每个方法都要有原始多数、少数两种角色；含合成点的正组和负组各自归一。共享 180×180 网格，局部核 0.135、视觉核 0.19、正组比较除数 0.76、边缘带宽 0.18 是稿件项目的作图约定，**不是**跨数据集可直接解释的算法超参数。每种方法单独做 PCA 会破坏可比性。输入必须已经对齐，对展示块共同投影也不可回流建模。
- 图 5 沿用稿件脚本的未作并列修正的 Friedman 统计量、Iman–Davenport、Nemenyi 和 Holm。通用比较图的并列处理可能不同；posthoc_pair 按 Demšar 原图采用两个检验族与不同演示水平，不能互换。拒绝与未拒绝必须结合预先指定的检验族解释。
- 图 7 的离散程度来自数据集间差异，不是重复实验的标准误或置信区间。图 4、6 的观察只能解释二维投影，不能证明高维边界安全。稿件模板不包含私人数据、图片或路径。

## 通用画法与过采样

| 图型 | 必要字段 | 用途 |
|---|---|---|
| samples | method,role,x,y | 比较原始样本、合成样本、删除点和原型 |
| boundary | method,role,x,y,score | 根据模型在共同网格上的真实分数绘制决策区域，不对应 PBLO 图 4 |
| marginal | method,role,x,y | 二维散点与两轴分组密度直方图，不是稿件图 6 的 KDE |
| overlap | dataset,ir_before,ir_after,r_before,r_after | 对应表 5，IR 为正，增广重叠率以比例输入 |
| sensitivity | unit,series,x,value | 通用参数模板，unit 为数据集，series 为指标，x 为目标 IR。用 --reference 1 指定实测基准 |
| ablation | dataset,metric,method,value | 对应表 6，用 --reference PBLO 指定完整方法，保留 PBLO(O) 和 PBLO(U) |

上述通用图的每个空间面板都需要 majority 和 minority。附加角色可用 synthetic、rejected、removed、majority_proto、minority_proto。被删点与保留点不要重复计数。各方法固定坐标系，预处理、训练投影、邻域、合成、清洗均在训练折内拟合。高维投影要说明方法、随机种子、嵌入的拟合范围与局限。不能把每种方法单独拟合的降维图直接对齐，也不能将二维图上的现象当成原空间证据。

boundary 另加 role 为 grid 的完整矩形网格，每个坐标一个少数类得分，范围 0 到 1，其他行的 score 可空。请用同一网格和同一分类器训练协议。阈值固定为 0.5，若论文采用其他阈值则修改绘图和注释，不能伪造得分。没有分类器输出时选 samples。

表 5 的增广指标与 IR 有数学关联，要说明其定义。表 6 的正值表示完整方法得分更高。以百分数值相减时单位是百分点，不能写成相对提升百分比。原始表只有四舍五入结果时，秩、并列、均值和差值均按显示精度解释。

## 分任务核对

| 研究问题 | 从哪里开始 | 最常见的错误 |
|---|---|---|
| 类重叠、样本难度与噪声 | rbu_field、difficulty、noise_kde、rule_coverage | 规则覆盖量、近邻难度、类频数和噪声不是同一个量；不能用全数据拟合邻域。 |
| 代价、损失与校准 | cost_curve、loss_cdf、reliability、pr_gain | 标清正类、代价、置信度或正类后验；AP、梯形 PR 面积和 PR-Gain 面积不互换。 |
| 长尾与多标签 | head_sampler、class_accuracy、label_sampling、gradient_ratio | 先固定训练频次的定义。多标签各标签累计次数可能超过样本数，检测的梯度比也不是检测 AP。 |
| 图节点与半监督 | topology_sweep、graph_margin、soft_pseudo、ssl_test | 不把节点位置效应混入数量变化。区分软预测质量、硬标签计数与独立测试集混淆。 |
| 漂移与异常 | online_recall、anomaly_labels、ood_errors、ood_adapt | 漂移须保留先预测后更新的次序。分别按真实类计错拒、预测类计误收。不能用 OOD 测试数据优化阈值。 |
| 连续目标与推荐 | label_error、feature_cosine、popularity | 频数按训练期统计。年龄分箱和评分量累计与按类别数分位分组不同，未观测分箱不能填零。 |
| 生成、子群和联邦 | generated_mix、worst_group、federated_mix | 外部特征测得的 FID、最差子群性能和联邦分布估计不可从总准确率还原。 |

数据可视化不会替代上游实验。需外部输入的分类器分数、规则、特征统计、梯度、训练日志和方法专属中间量必须来自对应协议。离线图册的示例仅展示行格式和布局，部分示例规模小于论文。样式保持原图的主要映射，但字体、留白、颜色和面板数未必逐像素相同。

## 容易画错的实验

| 持有的数据和问题 | 优先图型 | 必须核实 |
|---|---|---|
| 规则叶的训练覆盖数与留出错误 | disjunct_bins、error_concentration | 训练正确覆盖量用于排序；两个累计分母分别是正确、错误测试数。邻域簇不自动等同于决策树叶。 |
| 多数类预测难度及三组等预算欠采样掩码 | hardness_bins | 先有训练折难度和入选记录再作图。十箱贡献是难度和，0 不抬为正值；不能用权重预期代替实际入选数。 |
| 保持类比例、改变分布重叠 | overlap_auc | 协方差乘数仅是棋盘格数据的控制量。固定类别数与迭代检查点，面板纵轴独立。 |
| 客户端训练标签和模型聚合 | client_counts、aggregate_accuracy | 零格显式列出；聚合前等权平均客户端逐类准确率，聚合后是全局模型。不能把两者都改成池化均值。 |
| 子群训练和验证轨迹 | group_penalty、group_adjustment | 最差组可能切换，必须按时刻重新取最小值。训练集、验证集各自保留每组支持数，禁止在测试集选超参数。 |
| 正例与未标注实验 | pu_f1、pu_meta_f1 | 未标注不等于负类。每轮每次先算指定正类 F1，再跨十次试验作均值与样本标准差。 |
| 样本池评估与标签收益 | query_accuracy、query_yield | 前者为类别等权平均，后者以每批新增量累计。缺失预算不能前向填补。审计的 raw_mean 是未平滑累计值。 |
| 标签噪声及长尾段 | query_noise、query_tail | 前者四次试验，噪声作用于查询标签；后者用同一训练频次序列，每 100 类一组，不单独按查询结果重排。 |
| 阳性率不同的子群与优化目标 | metric_paths | 观察量始终是组内 AUROC，优化目标可为 AUPRC。阴影为 20 个数据集的第 5 至 95 百分位，不是标准误。 |
| 类增量回放和梯度 | replay_gradients | 输入逐观测的分类头梯度范数；旧类每类 20 个回放样本。梯度大小不是遗忘率。 |
| 长尾文本共现 | text_cooccurrence | 一行一个文档正标签；同一语料的 encoding 固定。linear（默认）用线性频数和原概率；log_root4 用对数频数轴和条件概率的四次方根。二者不能跨图比较颜色深浅。 |
| 标签词表与少样本检索 | label_inventory、fewshot_recall | 词表必须显式列零，1 至 10 次是描述性分段。检索在训练频数 1 至 5 的标签中重新排名，剔除组内无真阳性的文档并报告数量，不能先对全词表截断。 |
| 推荐曝光和热度 | item_drift、recommendation_rate、item_overlap | 十个等时长阶段用 JS 散度而非距离；十个物品组按训练交互量而非按物品数等分。列表比较是逐用户交并比的均值，不是命中率。 |
| 预序列评价 | decayed_gmean | 输入同序真实流，先预测后更新，按事件衰减 0.995，不能删除无少数类的时刻。排除上游预热，首次具备两类支持后再计算，按运行等权。 |
| 长尾生成质量 | fid_gain、fid_by_class、fid_progress | 输入外部算好的 FID，不能由类别计数推算。保留平滑前的负增益。逐类 FID 固定每类各 5000 张真实和生成图片。FID-FS 是尾类子集联合量，横轴为判别器累计看到的真实图片数。 |
| 扩散模型的两种消融 | diffusion_weight、guidance_curve | 每个点生成 10000 张图。正则权重为五个相对倍率；引导强度实际每 0.2 取点，主刻度间隔 0.25 不是实验步长。 |

文本标签数不超过 500 时，审计保留完整条件概率。更大时不抽样、不截尾，使用稀疏文档矩阵，每次处理 32 行标签对。每轴按频数顺序分 500 个区间；格内先逐对变换，再含零求平均，记录各区间边界以及变换前后均值。图上像素只解释区间，不能推断任意单对。时间主要取决于每篇文档正标签数的平方和；内存由正标注数、最多 32 行稀疏共现对、两张显示矩阵及导出对象决定。

## 表格不平衡实验

见[训练点、配对日志与原图的核验步骤](tabular.md)。按需要选一条证据路径：CLIMB 的时间和扰动曲线、RB-CCR 的作用球与平均秩、Simplicial SMOTE 的组间比较、SMOTE 的最近邻距离、MC-CCR 的多类噪声。该页列出原文、作者文件、转换命令、计算口径和未解决的差异。作者记录、印刷汇总、矢量读数和独立模拟要分开标注。

## 近邻、采样与训练预算

| 研究问题 | 模板 | 输入要求与解释 |
|---|---|---|
| 全局比例相似，局部难度是否不同 | minority_types | 图 2 的四个场景按 safe、borderline、rare、outlier 排列。只用原始训练点，原生二维填 space=xy 并留空 same5；投影图填 projected，另给每个少数点在原特征空间的五个非自身近邻中同类数量。 |
| 分别扫描核宽度或欠采样比例 | rbu_sweep | 两种扫描各六个位置。每个位置 5×2 外层分数先在数据集内平均，再按数据集计算均值和逐点自助区间。另一参数在上游训练折内选取，不做事后择优。 |
| 固定 NB，比谁在哪个指标赢得多 | nb_outcomes | 三个指标，指定 --reference。数据集内折均值保留四位小数，严格比较。与 win_stack 的外部判定和推断性检验都不同。 |
| 少数类类型占比与方法排名是否相关 | type_ranks | 原实验为 4 种分类器、3 个指标、4 种类型。指定 --reference。每个数据集先给一份类型百分比。自己的实验用 scope=train，仅以训练折描述汇总；scope=published 仅供事后核对已有汇总表。 |
| 预算相同时，改变训练类比例是否改善表现 | budget_prior | 仅适合附录 B1a 的九档预算与十三种训练类比例；错误率按百分数、AUC 按比例。最大预算不等于全部原数据。上图按来源只画至 80%，审计保留后两列，所有并列极值都保留。 |

**用作者结果核验 RBU。** [论文图 4–6](https://arxiv.org/pdf/1906.00452#page=9) 与[固定版本结果](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/results/results.csv)只作为本地输入。准备脚本核验文件指纹，不下载、不运行上游代码、不重新训练。只提供 CSV 时生成图 4、5 输入；加 `--pdf` 时使用 Poppler 从同版 PDF 第 8 页的表 1 提取类型百分比，并与第 12 页表 3 的 48 个对应系数逐一比较。脚本不从图形像素估计数据；不同版本会停止。自己的方法请按图册字段另行整理 CSV。

```powershell
python scripts/prepare_rbu.py results.csv out/rbu-input --pdf rbu.pdf
python scripts/figures.py rbu_sweep out/rbu-input/rbu_sweep.csv out/rbu-4 --context "RBU 作者预实验，20 个数据集，外层 5×2"
python scripts/figures.py nb_outcomes out/rbu-input/nb_outcomes.csv out/rbu-5 --reference RBU --context "作者最终比较，30 个数据集，NB"
python scripts/figures.py type_ranks out/rbu-input/type_ranks.csv out/rbu-6 --reference RBU --context "作者最终比较，使用表 1 发表的描述值，仅用于事后核验"
```

参见作者的[折均值及四位小数表](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/analyse_final.py)、[逐项比较](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/visualize_win_loss_tie.py)、[回归及相关性](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/analyse_type_impact.py)和[类型提取](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/extract_dataset_info.py)。原作者用整份数据描述分布，不能把这个描述反向用于训练、选样或调参。相关分析只给未校正 p 值，四类构成比例并不相互独立。

## 代价、部署与配对

这里的正类是任务指定的 1，不要求在部署时更少。先定正类、部署环境和误判损失，再核实输入数据。训练采样比例、测试正类占比、部署先验和横轴位置是不同的量。只有两类误判代价相等时，横轴 PC(+) 才等于部署正类先验。以下计数顺序固定为 tp、fn、fp、tn，真类为行、预测为列。由同一测试集产生的候选必须对齐样本；只凭两行总数相同无法证明这一点。

| 输入和问题 | 选哪种 | 统计口径及限制 |
|---|---|---|
| 每种误判代价下已经得到一个实验结果 | cost_curve | [Zhou 与 Liu 图 2](https://www.lamda.nju.edu.cn/publication/tkde06.pdf#page=8)。按显式 cost_fn、cost_fp 和部署先验定位各实测点，不在点外推断性能。 |
| 多个固定决策，错误率如何随正类比例改变 | roc_envelope | [Drummond 与 Holte 图 4](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=12)。同一个 candidate 一行，至少两个候选，自动补齐恒负和恒正。用 ROC 上凸包与错误率下包络对照。 |
| 在不同部署代价下，过采样和欠采样何时优于恒定预测 | sampling_cost | [图 10](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=23)。sampling 用 over 和 under，各至少两个正的训练 ratio；prior 是相同部署先验。箭头只代表误报与漏报代价之比。输出的 operating_range_open 是**严格优于**两种恒定预测的开区间，空数组表示不存在。 |
| 只有一个已固定分类器的混淆矩阵，能否给出区间 | cost_interval | [图 16](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=31)。一行。按两种真类分别二项抽取，固定类内总数。draws=100 仅供示意；正式输入用 500 至 20000 之间 20 的倍数。观察到零次错误会产生退化区间。 |
| 要比较两个分类器的代价差 | cost_difference | [图 19、20](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=35)。每个 scenario 每个 id 一行，truth、first、second 均为 0 或 1。单情景或两个配对情景，图注交代 first 和 second 分别指哪个方法。负值表示第一个方法成本更低。不能用两个独立汇总矩阵重建。 |

**如何解释。** 类条件错误率必须适用于所讨论的部署条件。两种恒定预测的较优代价形成三角形，图 4 将它们加入候选，图 10 仅作为参照。下包络描述已有候选在各位置的事后下界，不保证某条实际部署规则可达到它。先在训练与验证阶段确定采样、阈值和切换规则，再在独立测试集检验。配对区间保留相同样本上的联合误判，要求类内独立观测；不是全范围同时置信带，不涵盖模型重训、重复测量或事后挑选最有利位置的偏差。

对照图 16(a) 可用两行 CSV：第一行为 `tp,fn,fp,tn,draws`，第二行为 `16,4,4,6,100`。这是论文里的教学示例，不是真实数据集。代价线左端 0.40、右端 0.20，竖线在 2/3。抽样区间用本库固定种子重算，不能声称恢复了原图未公开的随机序列。

## 没有训练记录时

下面四个 PDF 适配器只接受已核对的文件版本，读取本地 PDF，不联网、不执行作者代码。需要 Poppler 的 `pdftotext`。相对路径从 skill 根目录开始。先获取下表所列原文，分别放到命令指定的位置。每次使用新输出目录。

| 论文和物理页 | 转换结果 | 不可推断的内容 |
|---|---|---|
| [Weiss 与 Provost，JAIR 2003，附录 B，表 B1a](https://fosterprovost.com/wp-content/uploads/2019/07/Learning-when-training-data-are-costly.pdf#page=32) | `treeprior`：Adult 的 9 种训练预算、13 种少数类比例，共 117 行，每行一对错误率和 AUC，供图 4、5 | 未恢复单棵树或重复预测。图 4 的横轴只到 80%，另有 18 个错误率留在 CSV 和审计中。 |
| [Zhang 等，ICML 2022，图 4](https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=6) | `fedlc`：解码图中两种划分、5 个客户端、10 个类的 100 个整数，保留零格；每种划分每类均为 5,000 例 | 不是用 Dirichlet 分布重新抽样，不能恢复样本身份或模型表现。 |
| [Yang 等，ICML 2023，表 3 与图 3](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6) | `subpop`：按图 1 次序取 10 个数据集、ERM 和 8 种方法，另按图 3 文字坐标提取 36 个组均值，不按颜色反推 | 未恢复种子结果或配对差值误差；图 3 不提供各数据集的九格原始结果。 |
| [Kim 等，AAAI 2022，表 2](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=6) | `rigor`：仅提取第 5.3 节列出的 8 种方法、两个数据集的 F1 和点调整后 F1 | 表格精度不能复原图 4 中的四个相关系数，见[差异说明](#时序异常检测)。 |

```powershell
python scripts/prepare_tables.py treeprior papers/treeprior.pdf out/adult
python scripts/prepare_tables.py fedlc papers/fedlc.pdf out/fedlc
python scripts/prepare_tables.py subpop papers/subpop.pdf out/subpop
python scripts/prepare_tables.py rigor papers/rigor.pdf out/rigor
python scripts/figures.py pa_correlation out/rigor/pa_correlation.csv out/rigor-4 --context "SWaT 与 WADI，表 2 指定的八种方法"
python scripts/figures.py budget_prior out/adult/budget_prior.csv out/adult-45 --context "Adult，原文表 B1a，固定自然测试分布，预算为相对值"
python scripts/figures.py client_counts out/fedlc/client_counts.csv out/fedlc-4 --context "CIFAR-10 训练集，原图 4 标注计数，分片数 4，Dirichlet 参数 0.5"
python scripts/figures.py worst_gain out/subpop/worst_gain.csv out/subpop-1 --context "训练和验证无属性；按表 3 重绘图 1，指标参照作者现有汇总脚本"
python scripts/figures.py stage_balance out/subpop/stage_balance.csv out/subpop-3 --context "原文图 3 的 36 个已发表组均值"
```

转换时先校验 PDF 的 SHA-256，再验证字段、顺序、设计与对应转录数据的摘要。任何一项不符都停止，不保留部分结果。目录内的 `provenance.json` 记录输入版本、页码、输出行数与摘要；不含原文。若出版社更换了版本或 Poppler 输出不同，保留差异，重新核页和转录，不能跳过摘要检查。自己的数据直接走 `figures.py`，不用此转换器。RBU 的逐折结果另见[近邻、采样与训练预算](#近邻采样与训练预算)。

## 子群偏移

[SubpopBench 图 1、2](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5) 和 [图 3](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6) 回答三个问题：数据偏在哪、相对 ERM 有无改善、均衡发生在哪一阶段。SC 为虚假相关，AI 为属性不平衡，CI 为类别不平衡，AG 为属性泛化。一个数据集可同时存在多类偏移，作图分组用预先确定的主导类型。

| 图型与输入 | 如何读 |
|---|---|
| `shift_profile`：dataset, attribute, label, train_n, test_n, unseen | 每个数据集列完整属性与类别组合，包括真实零值。SC 为两倍互信息除以两边熵之和；AI、CI 分别为属性和标签的归一化熵，按训练正频支持数归一化，反向显示。三者只看训练集。AG 为测试有而训练没有的组合是否存在。属性身份不可得时所有行用字面量 NA，另填由协议核实的 unseen=0 或 1；有属性时留空。缺失不等于 0。测试支持仅用于事后描述。 |
| `worst_gain`：dataset, shift, method, measure, score_pct, error_type, error_pp | 每个数据集含 ERM 和相同的 1 到 8 个对照。measure 是 wga（最差联合组准确率）、accuracy 或 min_attr_auroc（最差属性组 AUROC）。0 到 100 输入。相对同数据集、同指标 ERM 作差，单位为百分点。整表统一 sd、se 或 reported。方法本身的误差项移至差值处，既不是差值的置信区间，也不是配对检验。 |
| `stage_balance`：dataset, shift, representation, classifier_rule, wga_pct | 行为表征，列为分类头。每一阶段都用 uniform、sampling、weight。逐数据集给齐 9 格后在偏移类型内等权平均。仅转绘原图 36 个组均值时，删除 dataset 列并填 scope=published_mean。模式不能混合。每幅独立色条，只按数字跨图比较。 |

**论文与代码并不完全一致。** 第 5 页描述了三次训练的标准差，[公开汇总脚本](https://github.com/YyzHarry/SubpopBench/blob/4d3dbbe21029666ef19d040e110ec22908640c5b/subpopbench/scripts/collect_results.py#L12) 计算标准误，且[指标选择](https://github.com/YyzHarry/SubpopBench/blob/4d3dbbe21029666ef19d040e110ec22908640c5b/subpopbench/scripts/collect_results.py#L127)对 Living17、CXRMultisite、MIMICNotes 有例外。不能断言公开脚本就是生成原图的版本。适配器保留 `reported`；按表 3 算得 CivilComments 上 JTT 低于 ERM 12.2 个百分点，超出原纵轴下限。绘图保留完整负值和原表误差，不猜测图内截短规则。

## 不平衡回归

- [DIR 图 7、表 6](https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=7) 的 `dir_zero_gain` 比较 Vanilla 与 LDS + FDS；[RankSim 图 5](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8) 的 `rank_zero_gain` 比较 LDS + FDS 与 RankSim，后两者均用 SQINV。正值都表示后一方法更好，允许负值，不取差的绝对值。两篇均手工构造了训练缺口，不能把公开的完整划分直接当作删减实验。
- 字段 `target,train_n,test_n,baseline_abs,proposed_abs`。一行一等宽目标箱，包含训练数为零的箱。末两列是相同测试样本的**绝对误差总和**，不是均值。上游先按样本 ID 对齐，按训练集冻结分箱。训练数大于 100、20 到 100、1 到 19、0 分四档；零频在训练支持范围内属插值，在范围外属外推。无测试时两列留空并用叉号标明。审计按真实测试数加权。只有表 6 的区域均值无法还原图 7 的逐箱曲线。
- [RankSim 图 3](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8) 的 `rank_matrices` 输入 `regime,model,batch,id,target,vector`，vector 是带 CSV 引号的 JSON 数组。balanced 组提供 Vanilla；imbalanced 组同时提供 Vanilla 和 RankSim。模型内每个 id 只出现一次，同一组各模型使用相同的样本、目标和批次。每批同样大小，论文用 32。按目标升序排列，目标并列按 id；每行名次包含自身，等于 1 加严格更相似的样本数。**先排名再按位置平均**。[附录 C.3](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=14) 的两批第一行均值为 1、2.5、4、2.5。[训练正则代码](https://github.com/BorealisAI/ranksim-imbalanced-regression/blob/9e1c862906e9c4c699803e0fece8b843ba6f3bc2/imdb-wiki-dir/ranking.py) 中的抽样、两次排序和归一化不直接套到测试图。

## 增量学习

- [Liu 等，ECCV 2022，图 7](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=12)：`exemplar_sweep` 需 `scenario,method,variant,exemplars,seen,accuracy_pct`。分别使用 Conventional、Ordered、Shuffled 三种协议，在每个协议内固定类顺序。每个方法的 base、plus 配对，每类保留 5、10、20 例。按已见类别数 50、55 直到 100 给出阶段宏平均准确率，11 个阶段等权。不是最后一个阶段的成绩。
- [图 8](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=13)：`lws_weights` 需 `scenario,class,index,introduced,scale`。Ordered 为首批 50 类、以后每批 10 类共 6 批；Conventional 为两批各 50 类。index 和 introduced 从 1 开始，按到达次序保留同一组 100 个类。scale 来自最后任务的 LWS 层，不是分类头范数。
- [Guo 等，CVPR 2023，式 3 至 5 与图 1](https://www.cs.uic.edu/~liub/publications/CVPR-2023-Yidou-Guo.pdf#page=4)：`task_gradients` 需 `dataset,origin,task,class,pos_mean,neg_mean,correct,total`。在当前训练任务内对新数据和回放数据用共同分母，按类别记录非负与非正的 logit 梯度均值；引入组内先分别平均，再相除。负均值为零时比值无定义。CIFAR100 跟踪第 1、3、5、7 组至任务 10，按测试正确数汇总准确率；TinyImageNet 跟踪第 1、3、10、14 组至任务 20，测试两列可留空。每组均为 10 类。不是对类别比值取平均，也不是跨任务累计量。

## 检测与分割

稀有病灶与医学分割见[医学图像的输入选择和三组原文核验](imaging.md)。从计数表到逐例输出、轮廓叠加和训练量对照，先查有没有所需层次的记录。只有按类别或按患者汇总的分数时，不要生成看似逐例的分布。

先区分四个单位：某类出现过的不同训练图像数、被标注的实例数、训练像素数、检测器输出的候选框数。每个单位回答不同的问题。依据训练数据确定频次分组，验证和测试只沿用该映射。不同词表用已核实的语义映射，不按整数 ID 硬配对。

### 从已发布标注制图

[LVIS 作者扩展版](https://arxiv.org/pdf/1908.03195#page=6)图 5 至图 9 及附录图 12 使用不同统计口径。将 [v0.5 训练标注](https://dl.fbaipublicfiles.com/LVIS/lvis_v0.5_train.json.zip)、[验证标注](https://dl.fbaipublicfiles.com/LVIS/lvis_v0.5_val.json.zip) 和 [COCO 语义映射](https://raw.githubusercontent.com/CASIA-IVA-Lab/ACSL/dd84144a7200f2d755e506d45ee53901f471baa7/lvis-api/data/coco_to_synset.json) 以原文件名放在 `raw`。不用解压，不需要图片。下列命令从技能根目录执行，只有导入 LVIS 标注时额外需要 ijson。

```powershell
python -m pip install ijson
python scripts/prepare_lvis.py raw out/lvis
python scripts/figures.py subset_mix out/lvis/train-inventory.csv out/mix --context "LVIS v0.5 训练集，固定完整训练集频次组"
python scripts/figures.py mask_scale out/lvis/val-mask_scale.csv out/scale --context "LVIS v0.5 验证集，使用发布的实例面积"
```

核对 `provenance.json`：两份标注的词表都是 1,230 类，两组图像 ID 不相交；训练 57,263 张、693,958 个实例，验证 5,000 张、50,763 个实例。验证集有正标注的 830 类中，125 类属于训练稀有组。正文提到的 977 类是清理前的统计，不能把未发布部分补回。只重绘一个数据集时，不代表已重建整张多数据集对比图。

- `object_centers` 用边框中点除以原始图像宽高，左上角为原点。论文没有明确中心算法。不要当作掩膜质心。`mask_scale` 对掩膜面积占比开平方后分箱，面积为零仍进入第一箱。
- `image_cardinality` 和两张增长图的 `classes` 是每张图的 JSON 数组，如 `[4,4,8]` 只计两类，`[]` 保留空图。`instance_ranks` 才按实例数排序，对数轴排除零频，审计保留。
- `category_growth` 在每个子集内部重新分组；`subset_mix` 固定完整训练集的分组，分母为该次子集中实际出现的类别数。正图数 1 至 10 为 rare、11 至 100 为 common、101 以上为 frequent，零次不分组。种子 173、10 次不放回排列、多个嵌套前缀，先求每次比例，再汇总。图 9 未给出完整抽样细节；图 12 的抽样次数不能视为图 9 的已知设置。
- `mask_agreement` 需要两轮独立标注。每个两侧均有标注的图像与类别组合给出矩形 IoU 矩阵，先最大化指派总 IoU，后删除低于 0.5 的配对。不能通过重复使用同一份标注获得一致性。
- `evaluation_caps` 固定检测器并对每档做 20 次评估，改变负图上限时用全部正图，改变正图上限时固定最多 50 张负图。`mask_budget` 改变训练图像数，不能把训练预算当评估子集大小。两者均需 Mask AP 百分数。

[ACSL 图 1、2 和 4](https://arxiv.org/pdf/2104.00885#page=4) 分别看正图数、实例数和逐类 AP。另取 [Open Images V5 下载页](https://storage.googleapis.com/openimages/web/download_v5.html) 对应的[训练框](https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv)及[类别表](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv)，沿用上一步的 LVIS 输出：

```powershell
python scripts/prepare_acsl.py out/lvis raw/train-annotations-bbox.csv raw/class-descriptions-boxable.csv out/acsl
python scripts/figures.py instance_thresholds out/acsl/instance_thresholds.csv out/thresholds --context "两套训练标注，Open Images 逐框计数，包含群组框"
```

训练框文件较大，转换器校验指纹并按图像流式计数，不扩展标签层次。映射有 601 行，其中 599 类实际有训练框，不能直接用名义类别数 600 替代。14,610,229 条框记录含 874,557 个群组框，框数不等于不同图像数，也不一定是真实物体数。`image_tail` 中 101 的分界仅是演示 frequent 边界的约定。`ap_windows` 需要原始类别顺序和逐类 AP，未评估用 `-1` 留空，不能从频次猜测得分。

### 区分模拟、训练日志和论文读数

[LVIS 附录图 13(a)](https://arxiv.org/pdf/1908.03195#page=12) 有两种可检验的解释。默认 `fixed` 按图中正例数取整；另用 `bernoulli` 依正文随机产生标签。分别生成新文件，不能把两种设计混入同一条曲线。每组 300 次；若没有正例，AP 记为 `undefined`，仅对有正例的试验计算条件均值与标准误。模拟是独立计算，不是检测器重新训练或作者原始数据。

```powershell
python scripts/simulate_lvis_ap.py out/gaussian.csv --design fixed --seed 173
python scripts/figures.py ap_subset out/gaussian.csv out/ap-fixed --context "高斯分数模拟，按图示固定正例数"
python scripts/simulate_lvis_ap.py out/bernoulli.csv --design bernoulli --seed 173
python scripts/figures.py ap_subset out/bernoulli.csv out/ap-random --context "高斯分数模拟，按概率抽取标签，条件于至少一个正例"
```

- [EQL](https://arxiv.org/pdf/2003.05176) 的 `weight_gradients` 读取末层权重的正负梯度范数，输入不做千倍放大。`positive_proposals` 读取各模型正提议的真类概率和与数量，不能把不同批次的均值直接平均。[Seesaw](https://arxiv.org/pdf/2008.10032) 的 `logit_balance` 则是全程累积的正负 logit 梯度幅值比，分母必须为正。三者都显式选择窗口，1 为不平滑。
- [BLV 图 3](https://arxiv.org/pdf/2306.02061#page=7) 的 `pixel_tail` 按训练像素数排序；插图按 `inset_order` 指定六类及其次序，输入逐类 IoU 百分数。图中与表 3 的数字不一致，不能拼接；未入选类别可标为 `unreported`。
- [Boundary loss 期刊版](https://arxiv.org/pdf/1812.07032) 的 `validation_dice` 需要两个数据集的验证轨迹；`dice_schedule` 需要相同策略的训练与验证轨迹，Dice 为 0 到 1。不能用最终汇总表插值补轮次，或把跨次训练的误差复制到每轮。

两套转换器都对原文件做常数次顺序扫描。LVIS 另存图像、词表及不同图像与类别配对，Open Images 只保留词表计数和当前图像的类别集合；输出 CSV 另计磁盘空间。增长图对每个随机排列排序图像与类别配对，再按各前缀计数。双轮匹配对边长不超过 K 的矩阵，每组至多需 O(K³) 时间及 O(K²) 矩阵存储。

## 时序异常检测

先确定评价单位。**异常点少、异常事件少和含异常的序列少，是三种不同的稀缺。** 一次长异常可以产生很多逐点正例。把独立序列拼成长表再跨边界补齐，会凭空制造事件。先按时间和来源划分，再在训练段拟合归一化、窗口和检测器，用独立验证段定阈值。重叠窗口要留出隔离带，避免同一时间点进入不同划分。点调整使用真值，只能事后评价，不能用于上线告警。

| 有什么输入 | 选图 | 单位与边界 |
|---|---|---|
| 单个方法的逐点二值预测 | `range_scores` | 每个 dataset 一条连续序列。分别算逐点、单点区间和完整事件分数。不要把一个事件的多次告警当成多个完整命中。 |
| 两条检测分数和各自固定阈值 | `pa_trace`、`pa_sweep` | 同一条序列上，前者要求调整后完全相等；否则用后者。命中比例**严格超过**覆盖要求才补齐，区间外误报保留。 |
| 方法级 F1 对、窗口长度与 F1 | `pa_correlation`、`window_fone` | 不能用时间点数代替方法数。窗口图只接受同一实验协议下实际计算的逐点 F1。 |
| 假设与参数，无模型观测 | `uniform_pa`、`zone_scores` | 分别检查单段均匀随机分数与居中事件的单点告警，不适用于任意分数分布或多个非居中事件。 |
| 原信号、标签和规则预测 | `event_timeline`、`series_examples` | 时间步用连续整数，区间左闭右开。前者只画一条序列；后者每个数据集事先选定一条序列和一条通道。 |
| 逐序列 VUS-PR | `series_leaders`、`series_ranks`、`series_groups` | 每个基准的序列与方法必须配齐。先求得分均值再排序，与先在每条序列里排名再平均回答不同问题。 |
| 异常点计数或成对方法得分 | `anomaly_ratio`、`vus_pair` | 前者在同一个基准内以序列为点；后者按候选减基线检验，方向必须在看结果前指定。 |
| 逐序列运行时间、设备 | `series_runtime` | 要求完整配对和正秒数；先求算术平均，再用对数刻度。另说明硬件、预热、同步及训练和推断计时范围。 |
| 每次运行的 13 种指标 | `rank_entropy` | 每个数据集内按序列排名，汇总时数据集等权。低秩熵也可能表示稳定垫底。 |

### 从公开的 TSB-AD 得分开始

参照 [Liu 与 Paparrizos，NeurIPS 2024，图 7、附录图 9、11 至 14、16 和 17](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=9)。从作者 **2024-12-05** 快照取下面的文件，按原文件名平放在 `papers/tsb`。请遵守上游许可。转换器不联网，只接受这一版，并将来源、输入摘要、测评数量和输出摘要写入 `provenance.json`。

- [结果目录](https://github.com/TheDatumOrg/TSB-AD/tree/82484f04427cb1a6f9265063a7a81594310d5d8a/benchmark_exp/benchmark_eval_results)：`uni_mergedTable_VUS-PR.csv` 和 `multi_mergedTable_VUS-PR.csv`。
- [文件名单](https://github.com/TheDatumOrg/TSB-AD/tree/82484f04427cb1a6f9265063a7a81594310d5d8a/Datasets/File_List)：`TSB-AD-U-Eva.csv`、`TSB-AD-U-Tuning.csv`、`TSB-AD-M-Eva.csv`、`TSB-AD-M-Tuning.csv`。
- 可选：再取 [NAB 示例](https://github.com/TheDatumOrg/TSB-AD/blob/82484f04427cb1a6f9265063a7a81594310d5d8a/Datasets/TSB-AD-U/001_NAB_id_1_Facility_tr_1007_1st_2014.csv) 和 [SMD 示例](https://github.com/TheDatumOrg/TSB-AD/blob/82484f04427cb1a6f9265063a7a81594310d5d8a/Datasets/TSB-AD-M/057_SMD_id_1_Facility_tr_4529_1st_4629.csv)，在第一条命令末尾加 `--examples`。分别取 Data 和第 0 通道，输出 `series_examples.csv`，不是认定原图用了这两段。

```powershell
python scripts/prepare_tsb.py papers/tsb out/tsb-input
python scripts/figures.py series_ranks out/tsb-input/series_ranks.csv out/tsb-ranks --context "TSB-AD-U 与 M 评估集，作者发布的逐序列 VUS-PR"
python scripts/figures.py series_leaders out/tsb-input/series_ranks.csv out/tsb-leaders --context "TSB-AD 评估集，按平均 VUS-PR 选前十二"
python scripts/figures.py series_groups out/tsb-input/series_groups.csv out/tsb-types --context "TSB-AD-U，点与连续事件按作者标记分别纳入"
python scripts/figures.py anomaly_ratio out/tsb-input/anomaly_ratio_m.csv out/tsb-pcc --context "TSB-AD-M，180 条评估序列"
python scripts/figures.py vus_pair out/tsb-input/vus_pair.csv out/tsb-pair --context "TSB-AD-U，按图 16 所述方向，微调对零样本"
```

复查范围与差异：

- 单变量 350 条、32 种方法；多变量 180 条、23 种方法。各自与评估名单一致，和对应的 48、20 条调参名单无交集。只复算作者发布的 **15,340 个 VUS-PR 值**，不从信号重新计算 VUS、不训练检测器、不补造耗时。两份均分前十二与正文图 7 一致，[表 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26) 的 55 个均分均在两位小数上吻合。单变量均分最高为 Sub-PCA，平均秩最小为表中名为 POLY 的方法；附录文字使用了 Sub-POLY 的称呼，不擅改数据列名。
- [图 12](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=29) 的点异常 49 条、连续异常 322 条，其中 21 条两者都有；单次 161 条、多次 189 条为互斥分组。上方秩图的显著性水平和渐近临界差是实现约定。序列可能同源，未拒绝不代表等效。
- [图 13 至 14](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=30) 的横轴是异常比例的常用对数。**按方法名**而非面板次序比较，原始比例的 Pearson 相关在两位小数上分别吻合 32/32、20/23；若误用对数比例，则为 3/32、5/23。多变量 OFA、TimesNet、AnomalyTransformer 的复算值依次约 0.579、0.567、0.447，原图标 0.56、0.56、0.44。保留差异，不据此认定原因。
- [图 16](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=31) 左面板，微调相对零样本胜 224、平 1、负 125。按图注的单侧方向复算约 3.32e-9，双侧约 6.64e-9，后者与图中文字吻合。审计同时保存二者，不按哪个更显著选择，不推断作者具体的检验调用。

### 从事件标签与预测重算

取 [Huet 等 KDD 2022 作者数据](https://github.com/ahstat/affiliation-metrics-py/tree/8d8449858096bbade6a6e70848d05c9cc9b846fe/data)，将 `machinetemp`、`nyctaxi`、`twitteraapl` 三个前缀分别与 `groundtruth`、`trivial`、`adversary`、`greenhouse`、`lstmad`、`luminol` 六个后缀组合成原文件名，如 `nyctaxi_groundtruth.gz`。18 个文件均保留压缩格式。需要时间线时另取 [NAB 原始信号](https://raw.githubusercontent.com/numenta/NAB/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/nyc_taxi.csv)。只有标签和预测时，省略 `--taxi` 和第二条命令。

```powershell
python scripts/prepare_events.py papers/events out/event-input --taxi
python scripts/figures.py event_timeline out/event-input/event_timeline.csv out/event-zoom --context "NYC-Taxi，按低值规则推断与信号对齐的窗口"
python scripts/figures.py range_scores out/event-input/range_scores_lstmad.csv out/event-metrics --context "三条作者公开序列，LSTM-AD 的逐点预测，按 Tatbul 图 3 计算"
```

- [KDD 图 3](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=6)：公开 NYC-Taxi 规则向量长 2,307。在 10,320 个半小时记录上，不重采样且按数值低于 1,250 的条件，只有从第 8,013 个零基索引起的连续窗口完全匹配。这是对齐推断，不是作者确认的预处理。保留原预测，未据规则重造。
- [KDD 表 5](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=7)：三条序列和五种预测，逐点精确率、召回率、F1 共 45 项在两位小数上一致。事件行不与逐点行混用。`range_scores` 严格采用 [Tatbul 等，NeurIPS 2018，图 3](https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf#page=6) 的存在性权重为零、重叠数倒数及四种召回位置偏好。把存在性权重改为 0.5、召回后置、精确率均匀的敏感性对照可以吻合 KDD 的 45 项 RP/RR，但不是原实现的唯一证据，不更改 NeurIPS 模板。
- [KDD 图 4](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=9) 的位置 c，按式（11）积分所得系数 9/16 与[附录式（25）](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=11) 印出的 16/9 不同。用 104 个宽度、4 个位置数值积分核对，闭式与积分最大绝对差低于 6e-14。对图线 994 个顶点，两种系数的最大绝对偏差分别约 0.00017 和 0.54。主图用积分结果，审计另存印刷式。顶点误差还包含图形定位精度。

### 点调整、阈值与秩熵

[Kim 等，AAAI 2022](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=3) 的 `uniform_pa` 用 `design=figure` 对照图 2 的 5% 异常比例与五种段长；`appendix` 则按[扩展版附录 A1.1](https://arxiv.org/pdf/2109.05257#page=9) 的总体率加权。对五条矢量轨迹共 515 个顶点，最大绝对偏差分别约 0.000024 和 0.01284。图线重建不能当作一般理论公式。图 6 取正文写明的 11 个覆盖阈值，用固定外部分数阈值，面积按梯形法归一化，不恢复未公开的最优阈值搜索。

[表 2 与图 4](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=6) 用第 5.3 节指定的五个已有方法和三个 Case。读表后 SWaT 的 Kendall 和 Pearson 分别是 0.00、-0.59，WADI 为 0.36、0.42；图中分别标 0.07、-0.59 和 0.43、0.41。按 PDF 的散点中心核对，四项均和图上标注一致。导入器只读表格，不反推更多小数。

[Paparrizos 等，PVLDB 2022，图 11](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf#page=12) 与[作者分析脚本](https://github.com/TheDatumOrg/VUS/tree/42b0d135398d8a45234614e01ddfb7a6f71be58e/experiments/entropyAnalysis)：逐序列先平均重复得分，再按方法取平均秩。每个数据集的秩频数以自然对数计算熵，最后对数据集等权。完整 13 个指标见 `scripts/paperfig/rank_entropy.py` 的 `METRICS`，底部三组汇总排除 Precision@k。仅一个数据集的 `focus` 设为 1。正文写十次，脚本的生成循环为五次，应填写实际连续的 run 编号，不能复制或补零。缺原始得分时仅看模拟图。

**计算开销。** 长度为 N 的单序列要先按时间排序，时间通常为 O(N log N)，存储 O(N)。事件连续段及重叠计数按点线性扫描，覆盖率用前缀和与固定的 11 档阈值。S 条序列、K 种方法的配对排名时间约 O(SK log K)，存储 O(SK)，另有检验分位数及渲染开销。秩熵按每次的指标行数分组，再对每个序列和指标排序，保留完整输入。

## 对比、预测和长尾

| 图型 | 必要字段 | 限制与读法 |
|---|---|---|
| rankmap、cd、holm | dataset,method,value | 一行对应一个独立数据集上一个方法的汇总得分。holm 用 --reference 指定对照 |
| pr、roc、calibration | method,id,truth,score | 二分类正类为 1，必须是同一批样本。PR、ROC 接收连续得分，校准要求正类概率 |
| confusion | method,id,truth,pred | 二分类真实与预测标签均为 0 或 1，报告预先确定的阈值 |
| tail | method,group,train_n,test_n,correct | group 是类名，按原训练频次降序。测试正确数除以本类测试总数 |
| shot | method,group,train_n,test_n,correct | group 是预设频次组。先按组求和，再用组内正确数除以测试样本数，不能冒充类别宏平均 |
| learning、budget | unit,series,x,value | 同一组重复单位，横轴为 epoch 或累计处理样本数。series 表示方法或已注明划分的曲线 |

- 比较须先按论文协议将每个数据集的结果汇总。不能把交叉验证的折、随机种子或同一数据集的变体当作独立数据集。rankmap 只描述秩，至少两种方法、两个数据集。cd 和 holm 要求至少三种方法。先看 Friedman 渐近检验。cd 对所有方法做 Nemenyi 比较，holm 仅对固定对照计算双侧正态近似秩差检验并做 Holm 校正。二者检验族不同。总体不拒绝时不宣称事后显著。小样本、并列多、数据集相关或跨多个指标做推断时需另审协议。详见 [Demšar §3.2.2 至 §3.2.4](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)。
- 只给平均值不能恢复逐样本预测，只有混淆矩阵不能恢复整条 PR 或 ROC。图例 AP 为非插值平均精度。测试集保持原始分布，调参、选阈值、拟合概率校准器均不可使用最终测试标签。重复交叉验证不要将同一样本的多次预测当独立样本。结合任务核对 Macro-F1、Balanced Accuracy、G-mean、少数类召回、逐类召回、混淆矩阵与 PR 表现，不能只凭 ROC-AUC 下结论。
- 通用趋势图要求每条线的单位与横坐标完整匹配。每个 x 先算单位等权均值，阴影为正负一个样本标准差。单个单位不画阴影。数据集间离散性不等于随机种子间波动。不同预算未对齐时先说明差异，不自动插值。
- 默认将 Times New Roman 用于拉丁字符，缺失时采用 Liberation Serif 或 DejaVu Serif，实际字体见 audit.json。输入使用英文短标签并在中文图注给全称。原创模板默认不加图名。若字号或宽度不满足目标期刊要求，在项目副本中按栏宽调整后复核。
- 正式画图脚本不训练用户的模型。对 N 行输入，排序曲线通常耗时 O(N log N)，空间 O(N)。D 个数据集和 K 种方法的秩计算耗时 O(D K log K)，存储 O(D K)，临界差分组最坏另需 O(K²) 存储。绘制和导出还取决于像素数与矢量对象数量。

## 计算开销

排名矩阵对 T 批、每批 B 例、每例 F 维，余弦与行排名合计时间 O(T B² (F + log B))，按批处理的额外工作空间 O(B² + BF)，另计原始表与模型数。目标箱排序时间 O(N log N)、额外空间 O(N)。子群联合计数和逐任务均值主要按输入行分组，固定图面数量时通常为线性，若需排序则为 O(N log N)。PDF 转换器仅处理锁定版本，读取和核对原文件至少需要与文件字节数成正比的时间与空间，另计 Poppler 的解析开销。

代价包络对 M 条候选排序，计数位数有界时时间 O(M log M)，额外空间 O(M)；用有理数求交点，输出与绘制转为双精度。条件区间按 N 个测试样本计数并在 G=201 个横轴位置对 B 条抽样线选顺序统计量，数值时间 O(N + BG)，主要工作空间 O(BG)，另计输入、标识配对排序和绘图。双情景还要按样本标识对齐，排序时间 O(N log N)。

对固定维数的输入，计数、分箱和按组求均值的数值阶段通常随行数线性增长，需排序的曲线及冲突分组通常为 O(N log N)。均值与方差余弦对 B 个箱、每箱 F 维需 O(BF) 数值运算和存储。PBLO 二维 KDE 对 N 个点、横纵分辨率 W、H 的直接计算为 O(NWH)，分块保存网格及横纵核矩阵，工作空间 O(WH + 1024(W+H))，另计输入和渲染。方法两两比较、邻域距离与稀疏共现运算可能远比单条曲线昂贵。先用 --only 输出目标模板；大规模正式实验先核查规模和内存，不静默抽样。
