# 表格不平衡实验：从原始记录到可核对的图

先确定手里有什么。每种输入能支持的结论不同。表中的命令名可直接传给 `python scripts/gallery.py --describe 图型`。本页命令从 skill 目录运行，`in/` 内是读者自行取得的指定版本，`out/` 下每个目标都须是新目录。换自己的数据时直接按字段整理 CSV，不要关闭原论文导入器的哈希检查。

| 已有证据 | 可以做的图 | 缺少什么就不能做什么 |
|---|---|---|
| 训练折原始点、有身份的生成点、半径、位移 | `minority_field`、`rb_spheres`、`mc_binary` | 少数类势不是后验概率。未记录点的来源时，不能按行号猜测新增或删除。 |
| 同任务、方法、分类器的配对记录 | `rb_radar`、`climb_fone_time`、`simple_mcc` | 仅有均值时不能补出折间方差。不同分类器分别画，除非模板明确对它们分面。 |
| 同一实验多次生成的距离统计 | `diversity`、`phoneme_diversity`、`absolute_distance` | 先确认参照集独立性和归一化次序。距离不能代替测试集的少数类召回或 PR 曲线。 |
| 不同训练噪声水平的表现 | `mc_noise`、`mc_affected`、`climb_robust` | 只有已发表的平均曲线时，不能反推某个任务或某档噪声的成绩。 |
| 已经按指定检验判定的结果 | `mc_clean_counts`、`mc_noisy_counts` | 不能拿均值的大小代替统计检验。未检出差异不证明等效。 |

**共同前提。** 先划分，再在每个训练折内部拟合预处理、构建邻域、注入训练噪声、选择参数并采样。不得修改保留集，不能依据最终测试曲线选择参数。真实空间图在 CSV 中保留 `split=train`；样本身份、角色、坐标和投影必须能在面板间对齐。图注写明数据来源、样本范围、评估层级、单位和误差定义。`--demo` 只用于示意。

**准备环境。** 通常只需 [基础依赖](../scripts/requirements.txt)。以下从 PDF 读表的步骤另需可从终端调用的 Poppler `pdftotext`。读取 MC-CCR 或 CLIMB 图 4 的矢量对象需要 `pypdf`；核对 HDF5 数据清单才需要 `h5py`。转换器不联网，只读取列出的特定文件，不运行第三方仓库的代码。PDF 换版、压缩、另存或文件不全时会拒绝解析。读图坐标是近似值，不能作为未舍入的原始成绩使用。

## CLIMB：运行时间与稳健性

[Liu 等，NeurIPS 2025 数据集与基准赛道](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf)，图 2–7、表 2–3 和表 6–9；可选[作者元数据](https://github.com/ZhiningLiu1998/imbalanced-ensemble/blob/58faeb44ece1a791120f288de3b51a186204905b/imbens/datasets/_openml_datainfo.csv)。

```powershell
python scripts/prepare_climb.py in/climb.pdf out/climb --metadata in/_openml_datainfo.csv --robustness
python scripts/figures.py climb_bac_time out/climb/climb_bac_time.csv out/climb-bac --reference Base --context "CLIMB 表 3、8、9，按数据集等权，训练时间为秒"
python scripts/figures.py climb_robust out/climb/climb_robust.csv out/climb-perturbed --context "CLIMB 图 4，从矢量曲线读取的均值，非逐折结果"
```

- `climb_inventory`：按表 2 下界分层，失衡比必须大于 2，恰为 5、10、50 时分别进入第二、三、四组。73 个任务得到 28、24、15、6；图 2 标为 28、25、14、6。临界任务 vowel 的失衡比为 10。按表 2 分组，360 项汇总与附表重算的差距均在 0.1 个百分点内；换用另一侧闭区间时有 179 项超出。不要为了对齐图 2 而替换全篇规则。
- `climb_runtime`、`climb_fone_time`、`climb_bac_time`：同一批任务中对每个方法分别平均训练秒数及 AUPRC、Macro-F1 或平衡准确率。附表的毫秒与百分数在导入时换算。保留完整方法配对，坐标和标签分离排布，虚线表示基准方法。三个图共核对 360 个点。
- `climb_robust`：每行只改变一种因素。噪声和缺失为 0 到 50 间隔 10；额外不平衡为 100、200、300、400、500，200 表示失衡比翻倍。六个方法族共用 Base。图 4 的 18 个面板含 99 条曲线、561 个点，合并重复基准后为 476 个值。导入器用 `dataset=published_mean` 表示汇总值，不能与逐数据集值混合。不加 `--robustness` 不输出这一表。
- `win_matrix`：按附表显示精度对图 5 的 1,190 个有向比较做界限检查，886 个方向与界限相容，含主体 30 个方法间全部 870 个方向。其余 304 个均涉及 SENN、STom、XGB、LGB 或 CAT。保留 `figure_five_check.csv` 中的差异；没有未舍入分数时，不能据此认定原因。

## RB-CCR：作用球、能量与排名

[Koziarski 等，Machine Learning 2021](https://arxiv.org/pdf/2105.04009)，图 3–5、7–9；[作者结果目录](https://github.com/michalkoziarski/RB-CCR/tree/198b79df02c4df1ce37ce0e2cad070a7c582990c/results) 中准备 `results_final.csv` 和 `results_preliminary_energy.csv`。仅在核对表 5 时才需要下列 `--pdf` 选项。

```powershell
python scripts/prepare_rbccr.py in/rbccr-results out/rbccr --pdf in/rbccr.pdf
python scripts/figures.py rb_radar out/rbccr/rb_radar.csv out/rb-ranks --context "作者 57 个任务，5 次二折，按任务排名，硬预测指标"
python scripts/figures.py rb_energy out/rbccr/rb_energy.csv out/rb-energy --context "作者初步能量实验，57 个配对任务，未重新选参"
```

- `minority_field` 只累加少数类的径向核。按[原绘图脚本](https://github.com/michalkoziarski/RB-CCR/blob/198b79df02c4df1ce37ce0e2cad070a7c582990c/visualization_tools.py)，沿两轴外扩 5%，使用 151 × 151 网格。不能替换成 RBU 的势差或概率面。
- `rb_spheres` 允许清洗后的多数类随能量变化。`rb_regions` 固定球半径与原始样本，只换生成区域。`rb_methods` 前四种方法保留原始点，后两种仅允许移动多数类。合成点可与种子重合，仍须有独立 ID。区域图和作用球图检查每个合成点至少属于一个球，不证明生成概率正确。
- `rb_radar`：10 个分数按文件顺序取均值，在每个任务内给 **7** 种方法排中秩；不采样的 `None` 参与排名但不画线。AUC 来自硬分类结果，数值等于灵敏度和特异度的均值，不同于用连续分数评价排序。必须提供未舍入的单折指标。57 个任务、9 个分类器共核对 97,470 组指标关系，表 5 的 378 个平均秩都在显示精度内。图 8 可见的 324 个坐标中有 4 个特异度排名与表 5 相差约 0.01。图 9 的 432 个坐标与能量表均值相符。
- [全局排名脚本](https://github.com/michalkoziarski/RB-CCR/blob/198b79df02c4df1ce37ce0e2cad070a7c582990c/analyse_ranks_global.py) 取每组首项。按这个做法能对上表 6–8 的 189 项，按十次均值不能。不要把表 6–8 的代码当成表 5 或图 8 的计算方法。


## Simplicial SMOTE：区分原图对照与新检验

[Kachan 等，KDD 2025](https://arxiv.org/pdf/2503.03418)，图 3–10、表 2–10；可选[任务文件](https://github.com/av-savchenko/simplical-smote/blob/ce709778fd9ab646e554f800de1a7556ba6fd9af/data/datasets.hdf5) 只核对样本数、特征数和类计数。作者的[实验代码](https://github.com/av-savchenko/simplical-smote/blob/ce709778fd9ab646e554f800de1a7556ba6fd9af/experiment.py) 与论文的方法清单不完全相同，不按脚本填充缺失成绩。

```powershell
python scripts/prepare_simplicial.py in/simplicial.pdf out/simple --hdf5 in/datasets.hdf5
python scripts/figures.py simple_fone out/simple/knn_f1_published.csv out/simple-printed --context "图 4 的印刷平均秩与横线，不重做检验"
python scripts/figures.py simple_fone out/simple/knn_f1_scores.csv out/simple-recomputed --context "表 2 的已舍入 F1，21 个任务，k-NN，按本图全方法对校正"
```

- `simple_shapes` 仅演示四种原始训练分布。`simple_sweep` 保留每个任务的可行参数组合：从 3 开始的奇数邻居数，至多 11；团大小从 3 到邻居数。同一任务同一邻居数只用一个 SMOTE 对照。不要以补齐数组的值画曲线。图 6 的 (q) 与 (s) 复用同一位图，不能当成独立读数。
- `simple_fone` 与 `simple_mcc` 各分 k-NN 和梯度提升两幅。MCC 允许负值，F1 不允许。后缀 `_published` 的表匹配指定面板和数值指纹后才沿用原文横线，不宣称复算检验。正文图 4 与附录图 8 是同一幅 k-NN F1 图，共用同一图像对象，不能重复计为独立证据。
- 自有数据或 `_scores`：每个任务、方法一个分数，先在任务内降序取中秩。Friedman 总体检验通过后才标示逐对双侧 Conover 的结果，对本幅全部方法对作 Holm 校正，阈值 0.05。粗线内**每一对**都须未检出差异。此校正规则是本库对新数据的选择，不是对原图未说明规则的猜测。样本少或方法多时，渐近检验的解释需谨慎。
- 从显示精度重算，56 个平均秩有 36 个直接吻合，全部落在舍入可能区间内。364 个方法对中，有 18 对在印刷表中低于 0.05 却共处一条原图粗线。显示为 0.050 的边界值单列。不能把这 18 对直接称为论文统计错误：原始精度、校正与分组口径尚不完全可知。对同一份已舍入输入，另用 [scikit-posthocs](https://scikit-posthocs.readthedocs.io/en/latest/generated/scikit_posthocs.posthoc_conover_friedman.html) 对照未校正和 Holm 两组结果。

## SMOTE 多样性：距离平均的次序

[Sakho 等，AISTATS 2026](https://proceedings.mlr.press/v300/sakho26a.html)，图 1–3、§3.3、附录 B；[作者距离实验](https://github.com/artefactory/smote_strategies_study/blob/476f902a7aafbea99432d0ac5de95509e2ff275a/validation/distances_experiments.py) 和 [Phoneme CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/d20fcb6402ae34e653d4513b00f39257bb37ed7f/phoneme.csv)。以下为独立实现，使用 PDF 网格、固定种子和逐试验随机状态，未恢复作者 RNG 或直接执行其笔记本。完整 `--uniform` 包含 50,000 个原点的情形，建议先用 `--jobs 1` 评估内存。

```powershell
python scripts/simulate_diversity.py out/square --uniform --seed 173 --jobs 3
python scripts/simulate_diversity.py out/observed --phoneme in/phoneme.csv --seed 173
python scripts/figures.py diversity out/square/diversity.csv out/distance --context "二维均匀分布，75 次，每组 1000 个生成点和独立参照点"
python scripts/figures.py phoneme_diversity out/observed/phoneme_diversity.csv out/ph-code --context "Phoneme，100 次，先按重复计算距离比"
python scripts/figures.py phoneme_diversity out/observed/phoneme_diversity.csv out/ph-paper --reference paper --context "Phoneme，100 次，按正文先平均再求比"
python scripts/figures.py absolute_distance out/square/absolute_distance.csv out/distance-line --context "一维均匀分布，100 次，报告最近邻距离均值和总体标准差"
```

- 每行是一种样本量、邻居规则和重复下的两项欧氏距离均值。参照样本与原始样本分开；同一轮的六种规则共享原点和参照，不共享插值随机数。邻居数向下取整且最小为 1，按行 ID 排除自身，保留真实重复点。距离零值可出现在分子，不可出现在分母。
- 图 1 先对两列各取平均再相除。默认不画不相容量纲的误差。`--reference author-bars` 仅为对照作者代码，画分子原始距离的总体标准差，**不是比值的不确定性**。图 2 从 1,586 个少数类行无放回抽取两组等长样本，用前一组生成等量点，后一组作参照。默认逐次取比再平均并画总体标准差。加 `--reference paper` 切换成正文的均值之比，不复用误差线。
- 例：两次分子为 1、3，分母为 1、9。均值之比为 0.4，比值的均值约为 0.667。本次 Phoneme 按正文、按脚本两种口径与图上 48 个点的平均绝对偏差约为 0.00493、0.00429。差异很小，不能据此判断原图究竟采用哪条路径。
- 图 3 使用未归一化距离。一维、100 次的作者脚本设定在 78 个标记上的平均绝对偏差约 0.000082；另存的二维、75 次对照约 0.09749。这支持对该图分开说明维数，不证明算法能改善分类准确性。

## MC-CCR：多类分解与训练标签噪声

[Koziarski 等，Knowledge-Based Systems 2020](https://arxiv.org/pdf/2004.03406)，图 1–8、表 1、4–7；可选[原始文件目录](https://github.com/michalkoziarski/MC-CCR/tree/94f9395ceec18738a538f21c7ecd8b120661bf4a/data/original)。导入器只对固定版本的图 5–8 读取矩形和折线坐标。图 1–4 的自有数据请使用真实训练坐标、半径和身份，不能据论文示意图生成所谓训练日志。

```powershell
python scripts/prepare_mcccr.py in/mcccr.pdf out/mcccr --original in/original
python scripts/figures.py mc_noise out/mcccr/mc_noise.csv out/mc-rates --context "图 6 的 C5.0 曲线，20 个任务，训练噪声百分比"
python scripts/figures.py mc_affected out/mcccr/mc_affected.csv out/mc-classes --context "图 8，Yeast，C5.0，5 档非零噪声的已发表均值"
```

- `mc_orbits`、`mc_binary`：各球都以原始位置求位移后再相加，重合点的方向不定义。图 2 有 21 个种子和 86 个多数点，22 个多数点移动，观察到的 61 个生成点均在球内；按印刷算法向下取整为 55，逐球四舍五入为 62。显示实测点数，不改坐标凑配额。
- `mc_decomposition`：图 3 从两个较大类各抽 12 个，同一目标类处理后恢复未入选点。图 4 的 `mc_comparison` 保持原始背景和两类新增图层分开。轮廓重叠不能证明某个原始点已被清洗。
- `mc_noise` 的横轴输入 0、5、10、15、20、25，CBA 输入比例。图 6 零噪声的 120 个标记与表 5 的最大差异小于 0.0014 个百分点。`mc_affected` 只平均五档正噪声，或整表使用 `mean_5_25`。CEN 越低越好，保持原尺度。AvAcc 是逐类召回的均值，CBA 的分类分母为真实数与预测数中较大者，mGM 是逐类召回的几何均值。
- `mc_clean_counts` 每条合计 20 个任务；`mc_noisy_counts` 每条合计 100 个任务与噪声组合，不是 100 个独立数据集。假设胜负方向与表 4–7 均值相同，并允许舍入平局及表 4 缺少的 Glass 向任一方向计数，图 5 的 C5.0 仍有 5/20 条越界。请保留 `direction_check.csv`；没有逐折检验输入时不重判显著性。
- 作者发布的五次二折与论文 §4.1 的十次十折并非同一协议。20 项任务中有 3 项的公开记录数与表 1 不同。先核对版本、删行与标签编码，不能把两套划分拼在一起。

## 开销与边界

配对日志按行数排序再成组，通常需要线性存储和线性对数时间。逐数据集排名随方法数按排序成本增长；全对比较还要保存方法数平方量级的结果并排序校正。MC-CCR 平移逐个种子遍历多数类，计算次数与两种点数的乘积成正比，除输入外只保留线性工作区。合成点包含性检查每次至多处理 512 行。距离模拟小邻域使用树查询，大邻域按块计算精确距离，单轮距离计算随查询数与原点数乘积增长；处理真实重复点还需逐行稳定排序。并行进程分别占用内存。以上均不包括模型训练。

[返回字段指南](guide.md) · [按论文或图号检索](catalogue.md)
