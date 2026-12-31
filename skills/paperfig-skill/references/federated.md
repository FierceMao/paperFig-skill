# 联邦长尾学习：从训练计数到标注预算

先问**改变的是什么**。全局训练类别频数、客户端之间的差异、可标注预算、通信轮数和本地优化步是五件事。浓度参数不能代替观测到的标签分布，全局失衡也不意味着每个客户端都以同一种方式失衡。

## 快速选择

| 研究问题 | 适用模板 | 最容易误读的地方 |
|---|---|---|
| 同一全局分布下，客户端还有多少缺类？ | `fal_clients`、`grab_matrix` | 零计数必须显式提供，缺测不能填零 |
| 选样时用哪个模型，最后选到了谁？ | `fal_selectors`、`fal_groups` | 查询模型不是联邦优化器，累计份额不是当轮份额 |
| 数据集、优化器、客户端数量变了呢？ | `fal_benchmark`、`fal_optimizer`、`fal_population` | 在两个面板重复绘制的同一基线只算一份 |
| 不同客户端的梯度是否相互抵消？ | `grab_trace`、`grab_clients`、`grab_pid` | 先逐客户端累积，再比较分布，不能先取绝对值 |
| 先验估计和本地更新各有什么影响？ | `grab_prior`、`grab_scope`、`grab_class` | 真尾类识别率不同于尾类样本准确率 |
| 改变覆盖区间、目标和失衡比有何影响？ | `grab_suffix`、`grab_target`、`grab_sweep` | 仅比较真实观测点，不能根据测试表现选择参数 |

下面的命令从技能目录运行，`papers` 是读者自己存放 PDF 的目录。图库本身无需论文文件。用 `--describe` 查看完整表头、原图页码与输入约定。图内英文标签沿用论文语义，图例尽可能移至轴外，避免覆盖观测点；模拟预览不代表作者结果。

```powershell
python scripts/gallery.py --list --domain 联邦学习
python scripts/gallery.py --describe fal_selectors
python scripts/gallery.py out/fed-demo --only fal_groups fal_clients grab_prior grab_pid
```

## 本地核验

导入器只接受 **SHA-256 一致的指定版本**；同标题的另一个排版版本也不接受。除一般依赖外，需要 `pypdf`（核对时为 7.4.2）及能从命令行运行的 Poppler `pdftotext`。可选的 `--replay` 还需要 CPU PyTorch。无网络请求，不下载训练集，不执行外部仓库脚本。输出须用新目录，含 CSV、来源和哈希清单 `provenance.json`。表格中数值为读图近似时保留额外位数供校准审核，不能照抄成实验精度。

```powershell
python scripts/prepare_fairfal.py papers/fairfal.pdf out/fairfal
python scripts/prepare_fairfal.py papers/fairfal.pdf out/fairfal-replay --replay
python scripts/prepare_fgrab.py papers/fedgrab.pdf out/fedgrab
python scripts/figures.py fal_selectors out/fairfal/fal_selectors.csv out/curves --context "图 1 矢量均值；配对种子不可见"
python scripts/figures.py grab_scope out/fedgrab/grab_scope.csv out/scope --context "图 4(c) 矢量读数；CIFAR-10-LT，名义失衡比 10"
```

输入自己的记录时不经过 PDF 导入器。每个划分、训练配置和不作为横纵轴的因素单独成表。训练频数、分组及先验均由训练数据确定，验证集用于选参，测试集只用于最终评价。未公开的逐次记录不能据阴影反推。除特别说明，比例和准确率均用 0 至 1，报告中的“百分点”是两份比例之差乘以 100。

## FairFAL：选样和预算

来源：[Zong 与 Huang，CVPR 2026 主文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zong_Federated_Active_Learning_Under_Extreme_Non-IID_and_Global_Class_Imbalance_CVPR_2026_paper.pdf)；导入使用[含附录的作者版](https://arxiv.org/pdf/2603.10341)，物理页 3、4、7、13、16、17。[固定版本实现](https://github.com/chenchenzong/FairFAL/tree/ca14e07bad60c1d1d29a5cb1d6bc8ff81269e87e)中查阅了 `main.py`、`util/data_simulator.py`、`util/longtail_dataset.py` 和查询器注册处。

- **图 1**。两档浓度 0.1 和 100，各配名义全局失衡比 1 和 20。按同一标注比例比较 G（全局模型查询）和 L（本地模型查询），Entropy 与 Coreset 分开。5% 至 45% 共九档；作者的名义预算不等于整除后的有效比例，例如 850 个标签占 17,023 个训练样本约 4.99%。不要把两套横轴混用。
- **图 2**。十类按预定次序分前三、中四、末三类。平衡设置下的同频顺序未交代，必须提前记录，不能事后按曲线调组。自己的数据用 `basis=additions` 和真实种子 ID，逐周期给出 `Majority/Intermediate/Minority` 新增计数；同一次内先累计再求份额，跨次等权平均。汇总输入用 `basis=cumulative_share` 和 `seed=mean` 或 `digitized`。首周期 G/L 三组中的最大份额差在四个面板约为 8.40 至 14.31 个百分点，不强认作图 1 的共同随机初始化。
- **图 3、5、6**。分别改变三个数据集、两种优化器、两档客户端数，固定全局失衡比。传统策略的 `selector` 取 G、L；Ours、IFAL、LoGo、KAFAL、Random 的原图均值和边界在上下两块相同，录入一次 `shared`。不能据重复绘制扩大样本量。
- **图 4**。对照四张十乘十的客户端与类别矩阵。根据训练集总数 50,000 和按指数衰减取整得到的 17,023 校准圆的面积。四个面板的非零格数依次为 55、100、56、100。仅有汇总信息，不能识别具体图像、样本归属或证明满足隐私要求。

### 能从曲线得到哪些统计量

`seed` 填真实 ID 时，图 1 对每个种子分别沿实测预算作梯形积分，单位是准确率百分点乘标注比例百分点，方向固定为 L 减 G。两个查询器须有相同种子和预算。多个种子时阴影为样本标准差；`seed=mean` 不画阴影；`seed=digitized` 可给 `low,high`，仅表示原图边界。三种模式不能拼接。

配对差有多次记录时输出正差比例、Walsh 两两均值中位数和精确符号秩检验的两侧及单侧概率。移除零差，绝对差并列用平均秩，要求配对差独立且在零假设下符号对称。八个两侧检验另作 Holm 校正，这是本工具的保守审计选择。五对非零差全同向时最小精确双侧概率仍为 0.0625；不能在看完结果后改成单侧。按原图 144 个均值只能核对平均面积差的方向，八项均与表 1 一致，不能重建种子胜率、配对效应量和显著性。

### 两个需要单独报告的差异

1. 图 3 与附表 5、6 在 15%、25%、35%、45% 有共同档位。456 项中 453 项按印刷小数位相容。表 5 中三个例外是 CIFAR-10 的 G-Entropy 45%（58.534 对 58.54）、L-Margin 25%（55.632 对 55.64）和 CIFAR-100 的 L-Coreset 15%（17.086 对 17.08），单位为百分数。最大差约 0.008 个百分点，只记录差异，不据此判定原文错误。
2. 图 1 和图 3 的 CIFAR-10、失衡比 20 对照中，Coreset 的 36 个点相符，Entropy 仅 4 个初始点相符。最大差约 1.092 个百分点，在 L、浓度 0.1、预算 10% 时为 46.954% 对 45.862%。缺少共同的逐次日志，不能把两个面板合并或挑一个覆盖另一个。

### 划分重放

`--replay` 仅复算训练计数。划分种子 0 不等同于后续训练种子 1 至 5。遍历带随机水平翻转的训练集会为每个样本消耗一次随机抽样。按这一顺序抽取 Dirichlet 权重，交替归一化行列五次，按类分派整数和余数，再按客户端配额调整。CPU PyTorch 2.9.1、NumPy 2.2.6 下，重放与面积读数 **400/400** 格一致；跳过这段随机消耗则只有 **39/400**。这是该版本的计数核验，不是恢复了样本索引或完成训练。

## Fed-GraB：梯度、先验和消融

来源：[Xiao 等，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf)，物理页 2、7、8、9；[固定版本梯度实现](https://github.com/ZackZikaiXiao/FedGraB/blob/7394da67dc313ee2dddf82bf19ba100778709100/util/losses.py)和[分类头权重工具](https://github.com/ZackZikaiXiao/FedGraB/blob/7394da67dc313ee2dddf82bf19ba100778709100/mytools/weightNorm.py)。图 1(a) 和 5(c) 是说明性示意，不是可读取的实测曲线。图 2 没有定量色标，只提供有真实计数时可用的模板。其余九幅用锁定版本的矢量路径核验。

### 输入自己的记录

- **单条轨迹和标准差**。`gradient_logs` 输入同一训练阶段、类别、层和种子中的 `method client iteration positive negative`。后两列是该步目标项、非目标项的加权梯度幅值，非负，不能提交原始有符号导数或已累计的结果。每个设备从 0 或 1 开始，无缺步。先累积两类贡献之差。图 1(b) 和图 6(b) 各取一个指定客户端；图 4(a) 要求固定的多个客户端，逐步等权计算均值和标准差。若实现会重置状态，应按重置区间分别处理。
- **先验**。`prior_logs` 输入 `ratio round label norm count true_tail predicted_tail`。每行是一个类别；`norm` 为该类分类头权重的欧氏范数，`count` 为同一训练总体的真实数目，两个尾类标记均为 0 或 1。训练分组和判别规则必须事先声明。各自除以总量后计算向量欧氏距离；识别率是真尾类被判为尾类的比例，不是预测尾类中的正确率。未自动选择阈值或尾类个数。
- **输入汇总值**。不需要上述归约时，直接按 `--describe` 指定的列输入。自己测量的 `basis` 一般填 `measured`；图 4(a) 必须注明 `population` 或 `sample`；图 4(b) 的概率向量距离用 `probability`。从出版物读图才用 `digitized`。不混用证据类型。

以下示例在 `scripts` 目录下运行，假设输入为同一实验的两张独立记录表，输出是 `figures.py` 所需的数据。

```python
import pandas as pd
from paperfig.grab_statistics import gradient_logs, prior_logs

logs = pd.read_csv("increments.csv")
clients = gradient_logs(logs, "grab_clients", ddof=0)
clients.to_csv("grab_clients.csv", index=False)
prior_logs(pd.read_csv("row_norms.csv")).to_csv("grab_prior.csv", index=False)
```

### 核验记录与解释边界

| 原图 | 处理方法与可核对结果 | 不应作出的推断 |
|---|---|---|
| 1(b)、4(a) | 在 0 至 1,500 的刻度内保留路径浮点位置。图 4(a) 从上下界半宽读标准差，两侧中点和绘制均线的最大坐标差约 0.000136 个 PDF 图形单位。 | 不能把横坐标取整当作原始训练步。论文未交代标准差分母，不能由均值和带宽重建客户端。 |
| 2 | 分别输入两套训练计数，按全局总量降序、同频按类号。每套的总量条带和下方矩阵各用本身的最大值标定。 | 原图顶部为一条排序示意。本实现分成两条，明确对应的总量。不能跨面板用色深比较绝对计数。 |
| 4(b) | 三档曲线显示至 179 或 181 轮；正文称 200 轮。原图左轴距离最高约 3.971，高于两个单位和非负概率向量可能的最大欧氏距离（约 1.414）。 | 不延长图线；不能直接认定原图按概率距离绘制，也不套用作者另一可视化脚本中的标准化步骤。导入保留原量纲。 |
| 4(c) | 移除曲线与下边界相交的裁剪点。Global-SGB 从第 2 轮、Local-SGB 从第 4 轮可读，第 500 轮约 79.69% 和 76.25%。 | 约 3.44 个百分点为单幅图的末端差，不是多次运行的显著性结果。 |
| 5(a) | 图例为 Softmax 和 Ours，正文讨论 FedAvg 与 Fed-GraB。柱用描边顶端和零刻度估高，右轴另读逐类准确率。 | 极短的柱与边框宽度同量级，不四舍五入成精确人数，也不由柱图认定某类一定缺席。 |
| 5(b) | 每个点对应一个固定类别后缀。DPA 约 76.405%，最高的静态后缀 4 至 9 约 76.338%。 | 差不足 0.1 个百分点，不能由点位证明稳定优势，也不能用测试集选后缀。 |
| 6(a)、6(b) | 按正文把前图看作控制目标扫描，并提示图注和轴名的歧义。后图按 FedAvg、P1、P10、PD、PID 排列，保留顶点数为 793、821、944、932、951。 | 各路径都横跨 0 至 999，不等于保存了每一步。各行顶点经过不同比例简化，不据其计算时间平均。 |
| 6(c) | 直接读取 5、7、9、11、13、15、17、19、25、30、35、40、50。与表 1 的共同横坐标只有 50。表中两个浓度均写入 `table_candidates.csv`。 | 图中没有失衡比 10 的观测。浓度未能确认一致，不按差值最小选择列，不把候选对照当作复现实验。 |

### 成本与限制

对自己的日志，梯度归约按方法、客户端和步数排序，耗时主要来自排序，工作存储随记录行数线性增长；先验归约按轮和类别分组。热图需要完整的客户端乘类别网格。FairFAL 的逐种子面积在预算排序后沿相邻点扫描，配对检验用带权和的动态规划，种子数上限为 200；最坏时间随配对数三次增长，额外存储随其平方增长。PDF 读取只适用于记录的排版版本，未训练模型，不构成对任一论文性能主张的独立复现。
