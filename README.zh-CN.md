<div align="center">

# paperFig Skill

### 想清楚要比较什么，再选一张能回答问题的图。

**把实验问题或 CSV 交给 Codex。先查论文怎么画、怎么算，再用自己的数据生成 PDF、SVG 和 PNG。**

[English](README.md) · **简体中文**

<p>
  <img src="https://img.shields.io/badge/Agent-Codex-006D63?style=flat-square" alt="Codex Skill">
  <img src="https://img.shields.io/badge/Python-3.10%2B-376A9A?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Gallery-Offline%20HTML-26776C?style=flat-square" alt="Offline HTML">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-80591C?style=flat-square" alt="MIT License"></a>
</p>

<table width="100%">
  <tr>
    <td width="25%" align="center"><strong>选图</strong><br><sub>需要哪些数据？</sub></td>
    <td width="25%" align="center"><strong>读原文</strong><br><sub>指标怎么算？</sub></td>
    <td width="25%" align="center"><strong>换样式</strong><br><sub>几张图如何统一？</sub></td>
    <td width="25%" align="center"><strong>核对结果</strong><br><sub>图和数据是否一致？</sub></td>
  </tr>
</table>

[选图示例](#选图示例) · [更多预览](#更多预览) · [快速开始](#快速开始) · [使用自己的数据](#使用自己的数据) · [换样式](#换样式) · [公开数据核验](#公开数据核验) · [开发与验证](#开发与验证)

[**浏览全部 231 张示例图**](examples/previews/README.md) · [按论文和问题查找](skills/paperfig-skill/references/catalogue.md)

</div>

## 选图示例

**过采样以后，真的更容易识别少数类了吗？** 这要分四步看。先看生成点，再看模型判断，用保留集检查预测，最后比较多个数据集上的结果。下面四张 DEMO 分别说明每一步需要什么数据，不是同一实验的四项结果。

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>哪些点是新生成的？</strong><br>
<a href="examples/previews/chre_samples.png"><img src="examples/previews/chre_samples.png" alt="哪些点是新生成的？" width="100%"></a><br>
<code>chre_samples</code> · <sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">Zhao et al. · Fig. 4</a></sub><br>
在同一坐标系对照原始样本和重采样结果，深蓝星号表示合成点。
</td>
<td width="50%" align="center" valign="top">
<strong>分类器的判断变了吗？</strong><br>
<a href="examples/previews/boundary.png"><img src="examples/previews/boundary.png" alt="分类器的判断变了吗？" width="100%"></a><br>
<code>boundary</code> · <sub>改编自 <a href="https://arxiv.org/pdf/1106.1813">Chawla et al. · Fig. 3</a></sub><br>
在同一网格上读模型分数，画出 0.5 等值线。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>召回提高的代价是什么？</strong><br>
<a href="examples/previews/paired_roc_pr.png"><img src="examples/previews/paired_roc_pr.png" alt="召回提高的代价是什么？" width="100%"></a><br>
<code>paired_roc_pr</code> · <sub><a href="https://mark.goadrich.com/articles/davisgoadrichpr.pdf#page=2">Davis & Goadrich · Fig. 1</a></sub><br>
同一组分数和阈值画两条曲线，同分样本一起更新。
</td>
<td width="50%" align="center" valign="top">
<strong>哪些差异通过了比较？</strong><br>
<a href="examples/previews/posthoc_pair.png"><img src="examples/previews/posthoc_pair.png" alt="哪些差异通过了比较？" width="100%"></a><br>
<code>posthoc_pair</code> · <sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf#page=16">Demšar · Fig. 1(a,b)</a></sub><br>
上图比较所有方法，下图只与固定对照比较。
</td>
</tr>
</table>

*图 1. 采样、决策、预测与跨数据集比较。散点分布不能证明分类边界改善，平均排名也不能代替逐数据集结果。临界差示例沿用原文的两种检验及不同显著性水平。*

## 更多预览

**231 种画法，27 个可交叉选择的方向，97 篇公开来源。** 其中 213 种对照期刊或会议论文，1 种对照研讨会论文，17 种为通用改编。来源也包括统计方法论文。原图对照保留问题、主要布局和计算口径；无法确认的细节单独列出。

展开任一问题查看另外 52 张代表图。点击图片可放大，点击出处可查原文。**这里所有图都是模拟示例，不是作者实验结果。**

<details>
<summary><strong>过采样改变了哪些点，哪些点应该保持不动？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>只换生成区域，点落在哪里？</strong><br>
<a href="examples/previews/rb_regions.png"><img src="examples/previews/rb_regions.png" alt="只换生成区域，点落在哪里？" width="100%"></a><br>
<code>rb_regions</code> · <sub><a href="https://arxiv.org/pdf/2105.04009#page=8">Koziarski et al. · Fig. 5</a></sub><br>
固定训练点和作用半径，分开比较低势、等势和高势区域。
</td>
<td width="50%" align="center" valign="top">
<strong>清洗和补点分别做了什么？</strong><br>
<a href="examples/previews/mc_binary.png"><img src="examples/previews/mc_binary.png" alt="清洗和补点分别做了什么？" width="100%"></a><br>
<code>mc_binary</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=7">Koziarski et al. · Fig. 2</a></sub><br>
用原始坐标累加球内位移，再叠加有独立标识的合成点。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>多类样本如何拆分再恢复？</strong><br>
<a href="examples/previews/mc_decomposition.png"><img src="examples/previews/mc_decomposition.png" alt="多类样本如何拆分再恢复？" width="100%"></a><br>
<code>mc_decomposition</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=7">Koziarski et al. · Fig. 3</a></sub><br>
跟踪一个目标类，只移动实际被抽中的大类样本。
</td>
<td width="50%" align="center" valign="top">
<strong>新点离训练点有多远？</strong><br>
<a href="examples/previews/phoneme_diversity.png"><img src="examples/previews/phoneme_diversity.png" alt="新点离训练点有多远？" width="100%"></a><br>
<code>phoneme_diversity</code> · <sub><a href="https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17">Sakho et al. · Fig. 2</a></sub><br>
用独立参照点作比较。先算每次距离比，再汇总。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>怎么比较时间、参数、噪声和排名？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>更高的平衡准确率要多花多久？</strong><br>
<a href="examples/previews/climb_bac_time.png"><img src="examples/previews/climb_bac_time.png" alt="更高的平衡准确率要多花多久？" width="100%"></a><br>
<code>climb_bac_time</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21">Liu et al. · Fig. 7</a></sub><br>
分四档失衡比比较训练秒数；两条虚线定位基准方法。
</td>
<td width="50%" align="center" valign="top">
<strong>哪些参数组合真的测过？</strong><br>
<a href="examples/previews/simple_sweep.png"><img src="examples/previews/simple_sweep.png" alt="哪些参数组合真的测过？" width="100%"></a><br>
<code>simple_sweep</code> · <sub><a href="https://arxiv.org/pdf/2503.03418#page=10">Kachan et al. · Figs. 6–7</a></sub><br>
只连可行的团大小，同色虚线是相同邻居数的 SMOTE。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>标签噪声波及更多类别时怎样？</strong><br>
<a href="examples/previews/mc_affected.png"><img src="examples/previews/mc_affected.png" alt="标签噪声波及更多类别时怎样？" width="100%"></a><br>
<code>mc_affected</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=15">Koziarski et al. · Fig. 8</a></sub><br>
分别看四个指标。只平均五档正噪声，混淆熵越低越好。
</td>
<td width="50%" align="center" valign="top">
<strong>哪些方法之间未检出差异？</strong><br>
<a href="examples/previews/simple_fone.png"><img src="examples/previews/simple_fone.png" alt="哪些方法之间未检出差异？" width="100%"></a><br>
<code>simple_fone</code> · <sub><a href="https://arxiv.org/pdf/2503.03418#page=7">Kachan et al. · Figs. 4–5</a></sub><br>
用模拟 F1 重算排名和检验。粗线内各方法对均未通过校正阈值，不表示等效。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>少数类难在哪里：重叠、低覆盖与噪声</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>五近邻中的少数类</strong><br>
<a href="examples/previews/minority_types.png"><img src="examples/previews/minority_types.png" alt="五近邻中的少数类" width="100%"></a><br>
<code>minority_types</code> · <sub><a href="https://arxiv.org/pdf/1906.00452#page=4">Koziarski · Fig. 2</a></sub><br>
按五个近邻中同类点的数量区分四种场景，先排除样本自身。
</td>
<td width="50%" align="center" valign="top">
<strong>错误集中在小规则中吗？</strong><br>
<a href="examples/previews/error_concentration.png"><img src="examples/previews/error_concentration.png" alt="错误集中在小规则中吗？" width="100%"></a><br>
<code>error_concentration</code> · <sub><a href="https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2">Weiss & Hirsh · Fig. 2</a></sub><br>
按训练覆盖数排序，看测试错误是否比正确预测更早累积。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>标签噪声改变了谁的贡献？</strong><br>
<a href="examples/previews/noise_kde.png"><img src="examples/previews/noise_kde.png" alt="标签噪声改变了谁的贡献？" width="100%"></a><br>
<code>noise_kde</code> · <sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">Zhao et al. · Fig. 7</a></sub><br>
按翻转记录区分原始少数类和噪声样本，不能靠散点猜噪声。
</td>
<td width="50%" align="center" valign="top">
<strong>换分类器后还占优吗？</strong><br>
<a href="examples/previews/win_stack.png"><img src="examples/previews/win_stack.png" alt="换分类器后还占优吗？" width="100%"></a><br>
<code>win_stack</code> · <sub><a href="https://doi.org/10.1016/j.neucom.2026.133891">Zhao et al. · Fig. 6</a></sub><br>
同一对照视角统计胜平负；缺失的配对不能算平局。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>识别、拒识与代价：从哪些错误开始查</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>哪些尾类被错分到头类？</strong><br>
<a href="examples/previews/class_confusion.png"><img src="examples/previews/class_confusion.png" alt="哪些尾类被错分到头类？" width="100%"></a><br>
<code>class_confusion</code> · <sub><a href="https://arxiv.org/pdf/2207.09052#page=16">Zhu et al. · Supplement Fig. 1</a></sub><br>
每行按真实类别归一化，多个模型保持同一类别顺序。
</td>
<td width="50%" align="center" valign="top">
<strong>是错拒，还是误收？</strong><br>
<a href="examples/previews/ood_errors.png"><img src="examples/previews/ood_errors.png" alt="是错拒，还是误收？" width="100%"></a><br>
<code>ood_errors</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf#page=2">Liu et al. · Fig. 1(a)</a></sub><br>
前者按已知真类计数，后者按预测的已知类计数。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>误判代价变了，顺序会反转吗？</strong><br>
<a href="examples/previews/cost_difference.png"><img src="examples/previews/cost_difference.png" alt="误判代价变了，顺序会反转吗？" width="100%"></a><br>
<code>cost_difference</code> · <sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=35">Drummond & Holte · Figs. 19–20</a></sub><br>
按同一测试样本配对，给出不同代价位置的差值区间。
</td>
<td width="50%" align="center" valign="top">
<strong>应该在哪个阶段均衡？</strong><br>
<a href="examples/previews/stage_balance.png"><img src="examples/previews/stage_balance.png" alt="应该在哪个阶段均衡？" width="100%"></a><br>
<code>stage_balance</code> · <sub><a href="https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6">Yang et al. · Fig. 3</a></sub><br>
行对应表征，列对应分类头。按偏移类型分别看最差组准确率。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>图、文本、联邦与多标签：计数单位是什么</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>节点数相同，图位置呢？</strong><br>
<a href="examples/previews/topology_sweep.png"><img src="examples/previews/topology_sweep.png" alt="节点数相同，图位置呢？" width="100%"></a><br>
<code>topology_sweep</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2021/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf#page=8">Chen et al. · Fig. 5</a></sub><br>
在标注量固定时，比较不同拓扑冲突水平的加权 F1。
</td>
<td width="50%" align="center" valign="top">
<strong>稀有标签与谁共现？</strong><br>
<a href="examples/previews/text_cooccurrence.png"><img src="examples/previews/text_cooccurrence.png" alt="稀有标签与谁共现？" width="100%"></a><br>
<code>text_cooccurrence</code> · <sub><a href="https://aclanthology.org/2021.emnlp-main.643.pdf#page=2">Huang et al. · Figs. 2–3</a></sub><br>
按文档计数。颜色变换增强弱共现的可见性，不改变条件概率。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>每个客户端都见过哪些类？</strong><br>
<a href="examples/previews/client_counts.png"><img src="examples/previews/client_counts.png" alt="每个客户端都见过哪些类？" width="100%"></a><br>
<code>client_counts</code> · <sub><a href="https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=6">Zhang et al. · Fig. 4</a></sub><br>
从客户端和类别的交叉计数比较两种数据划分。
</td>
<td width="50%" align="center" valign="top">
<strong>均匀抽标签就能均匀抽样本吗？</strong><br>
<a href="examples/previews/label_sampling.png"><img src="examples/previews/label_sampling.png" alt="均匀抽标签就能均匀抽样本吗？" width="100%"></a><br>
<code>label_sampling</code> · <sub><a href="https://arxiv.org/pdf/2007.09654#page=11">Wu et al. · Fig. 5</a></sub><br>
一个样本可能有多个标签；下图检查其被重复抽到的倾向。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>实例与分割：分母是类别、像素还是样本</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>评估集越大，稀有类越多吗？</strong><br>
<a href="examples/previews/subset_mix.png"><img src="examples/previews/subset_mix.png" alt="评估集越大，稀有类越多吗？" width="100%"></a><br>
<code>subset_mix</code> · <sub><a href="https://arxiv.org/pdf/1908.03195#page=11">Gupta et al. · Appendix Fig. 12</a></sub><br>
按完整训练集固定频次组，再计算子集已见类别的构成。
</td>
<td width="50%" align="center" valign="top">
<strong>哪些像素稀少的类别有改善？</strong><br>
<a href="examples/previews/pixel_tail.png"><img src="examples/previews/pixel_tail.png" alt="哪些像素稀少的类别有改善？" width="100%"></a><br>
<code>pixel_tail</code> · <sub><a href="https://arxiv.org/pdf/2306.02061#page=7">Wang et al. · Fig. 3</a></sub><br>
外图用所有有效训练像素，内图只展示预先选定类的 IoU。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>边界项的影响依赖基础损失吗？</strong><br>
<a href="examples/previews/validation_dice.png"><img src="examples/previews/validation_dice.png" alt="边界项的影响依赖基础损失吗？" width="100%"></a><br>
<code>validation_dice</code> · <sub><a href="https://arxiv.org/pdf/1812.07032#page=13">Kervadec et al. · Fig. 3</a></sub><br>
两个数据集共用纵轴，保留验证集逐轮波动。
</td>
<td width="50%" align="center" valign="top">
<strong>同样的标注预算找回多少目标样本？</strong><br>
<a href="examples/previews/query_yield.png"><img src="examples/previews/query_yield.png" alt="同样的标注预算找回多少目标样本？" width="100%"></a><br>
<code>query_yield</code> · <sub><a href="https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8">Zhang et al. · Fig. 5</a></sub><br>
按每轮新发现数量累加，再对齐累计预算。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>医学图像：同一份预测，换指标会怎样？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Dice 高就不会漏小目标吗？</strong><br>
<a href="examples/previews/mask_hits.png"><img src="examples/previews/mask_hits.png" alt="Dice 高就不会漏小目标吗？" width="100%"></a><br>
<code>mask_hits</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5">Reinke et al. · Fig. 3</a></sub><br>
并排看像素重叠和命中的独立目标数。
</td>
<td width="50%" align="center" valign="top">
<strong>同一批检测框为何有四个 AP？</strong><br>
<a href="examples/previews/ap_ties.png"><img src="examples/previews/ap_ties.png" alt="同一批检测框为何有四个 AP？" width="100%"></a><br>
<code>ap_ties</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">Reinke et al. · Fig. 6(a)</a></sub><br>
固定匹配，分别改变同分处理与积分方法。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>每张图等权和每位患者等权一样吗？</strong><br>
<a href="examples/previews/patient_means.png"><img src="examples/previews/patient_means.png" alt="每张图等权和每位患者等权一样吗？" width="100%"></a><br>
<code>patient_means</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">Reinke et al. · Fig. 6(b)</a></sub><br>
图像多的患者对两种均值的影响不同。
</td>
<td width="50%" align="center" valign="top">
<strong>同一位置上谁漏掉了小区域？</strong><br>
<a href="examples/previews/mask_overlay.png"><img src="examples/previews/mask_overlay.png" alt="同一位置上谁漏掉了小区域？" width="100%"></a><br>
<code>mask_overlay</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=17">Liu et al. · Fig. 5</a></sub><br>
用模拟切片对齐轮廓与掩膜，分数只针对这张二维切片。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>分割：小区域为何难学，缩减训练量后怎样？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>不同任务上哪种损失更合适？</strong><br>
<a href="examples/previews/region_radar.png"><img src="examples/previews/region_radar.png" alt="不同任务上哪种损失更合适？" width="100%"></a><br>
<code>region_radar</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=3">Liu et al. · Fig. 1</a></sub><br>
每根轴标出自己的范围。读轴上的分数，不比较多边形面积。
</td>
<td width="50%" align="center" valign="top">
<strong>前景比例估错会受多大惩罚？</strong><br>
<a href="examples/previews/region_penalties.png"><img src="examples/previews/region_penalties.png" alt="前景比例估错会受多大惩罚？" width="100%"></a><br>
<code>region_penalties</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=10">Liu et al. · Fig. 2</a></sub><br>
固定目标比例，比较四种区域项，检查按类求和与平均的区别。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>训练量变小时，前景分数往哪移？</strong><br>
<a href="examples/previews/voxel_shift.png"><img src="examples/previews/voxel_shift.png" alt="训练量变小时，前景分数往哪移？" width="100%"></a><br>
<code>voxel_shift</code> · <sub><a href="https://arxiv.org/pdf/2102.10365#page=5">Li et al. · Fig. 3</a></sub><br>
按真实类别分组，右图显示测试均值减训练均值。
</td>
<td width="50%" align="center" valign="top">
<strong>哪些通道上前景与背景重叠？</strong><br>
<a href="examples/previews/voxel_intensity.png"><img src="examples/previews/voxel_intensity.png" alt="哪些通道上前景与背景重叠？" width="100%"></a><br>
<code>voxel_intensity</code> · <sub><a href="https://arxiv.org/pdf/2102.10365#page=16">Li et al. · Fig. 10</a></sub><br>
每类在相同箱边界内归一化，不能据单通道判断联合可分性。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>连续目标、时间漂移与推荐偏差</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>稀有目标的回归误差更高吗？</strong><br>
<a href="examples/previews/label_error.png"><img src="examples/previews/label_error.png" alt="稀有目标的回归误差更高吗？" width="100%"></a><br>
<code>label_error</code> · <sub><a href="https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=3">Yang et al. · Fig. 2</a></sub><br>
在对齐的频数下比较分类和回归误差，保持各自单位。
</td>
<td width="50%" align="center" valign="top">
<strong>表征保留了目标的近邻次序吗？</strong><br>
<a href="examples/previews/rank_matrices.png"><img src="examples/previews/rank_matrices.png" alt="表征保留了目标的近邻次序吗？" width="100%"></a><br>
<code>rank_matrices</code> · <sub><a href="https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8">Gong et al. · Fig. 3</a></sub><br>
先在每个测试批计算名次，再逐位置平均。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>漂移后多久恢复？</strong><br>
<a href="examples/previews/decayed_gmean.png"><img src="examples/previews/decayed_gmean.png" alt="漂移后多久恢复？" width="100%"></a><br>
<code>decayed_gmean</code> · <sub><a href="https://pure-oai.bham.ac.uk/ws/files/58275152/Wang_et_al_2018_A_systematic_study_of_online_class_imbalance_IEEE_Transactions_on_Neural_Networks_and_Learning_Systems.pdf#page=17">Wang et al. · Fig. 3</a></sub><br>
先预测再更新，随时间衰减旧观测的权重。
</td>
<td width="50%" align="center" valign="top">
<strong>热度是短暂变化还是持续偏离？</strong><br>
<a href="examples/previews/item_drift.png"><img src="examples/previews/item_drift.png" alt="热度是短暂变化还是持续偏离？" width="100%"></a><br>
<code>item_drift</code> · <sub><a href="https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=3">Zhang et al. · Fig. 2</a></sub><br>
比较相邻窗口与相对初期的物品热度散度。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>缺标签、新类别与生成质量</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>没有可靠负标签，风险如何估计？</strong><br>
<a href="examples/previews/pu_risk.png"><img src="examples/previews/pu_risk.png" alt="没有可靠负标签，风险如何估计？" width="100%"></a><br>
<code>pu_risk</code> · <sub><a href="https://proceedings.neurips.cc/paper/2017/file/7cce53cf90577442771720a370c3c723-Paper.pdf#page=4">Kiryo et al. · Fig. 1</a></sub><br>
比较 PN、uPU 与 nnPU 风险，明确哪一项受到截断。
</td>
<td width="50%" align="center" valign="top">
<strong>两份数据的偏斜一致吗？</strong><br>
<a href="examples/previews/ssl_grid.png"><img src="examples/previews/ssl_grid.png" alt="两份数据的偏斜一致吗？" width="100%"></a><br>
<code>ssl_grid</code> · <sub><a href="https://proceedings.mlr.press/v162/guo22e/guo22e.pdf#page=7">Guo et al. · Fig. 2</a></sub><br>
分别改变有标签与无标签数据的不平衡比例。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>类别增加时，已见类总体表现如何？</strong><br>
<a href="examples/previews/incremental.png"><img src="examples/previews/incremental.png" alt="类别增加时，已见类总体表现如何？" width="100%"></a><br>
<code>incremental</code> · <sub><a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=9">Liu et al. · Fig. 4</a></sub><br>
各阶段汇总已见类准确率，联合训练只展示终点。
</td>
<td width="50%" align="center" valign="top">
<strong>扩散得分的偏差集中在哪里？</strong><br>
<a href="examples/previews/diffusion_field.png"><img src="examples/previews/diffusion_field.png" alt="扩散得分的偏差集中在哪里？" width="100%"></a><br>
<code>diffusion_field</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf#page=9">Das et al. · Fig. 1</a></sub><br>
对齐时间和状态网格，比较与已知真得分的平方差。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>稀有事件：命中了异常点，还是找到了完整事件？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>连续报警和零散命中有什么不同？</strong><br>
<a href="examples/previews/range_scores.png"><img src="examples/previews/range_scores.png" alt="连续报警和零散命中有什么不同？" width="100%"></a><br>
<code>range_scores</code> · <sub><a href="https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf#page=6">Tatbul et al. · Fig. 3</a></sub><br>
对照逐点和逐事件的精确率、召回率与 F1。
</td>
<td width="50%" align="center" valign="top">
<strong>调高事件覆盖要求，F1 还高吗？</strong><br>
<a href="examples/previews/pa_sweep.png"><img src="examples/previews/pa_sweep.png" alt="调高事件覆盖要求，F1 还高吗？" width="100%"></a><br>
<code>pa_sweep</code> · <sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7">Kim et al. · Fig. 6</a></sub><br>
固定两种方法各自的分数阈值，只改变事件的补齐规则。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>放大事件后，哪些点仍未命中？</strong><br>
<a href="examples/previews/event_timeline.png"><img src="examples/previews/event_timeline.png" alt="放大事件后，哪些点仍未命中？" width="100%"></a><br>
<code>event_timeline</code> · <sub><a href="https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=6">Huet et al. · Fig. 3</a></sub><br>
在同一时间轴核对信号、标签、规则与预测。
</td>
<td width="50%" align="center" valign="top">
<strong>平均分第一，逐序列平均秩也第一吗？</strong><br>
<a href="examples/previews/series_ranks.png"><img src="examples/previews/series_ranks.png" alt="平均分第一，逐序列平均秩也第一吗？" width="100%"></a><br>
<code>series_ranks</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26">Liu & Paparrizos · Appendix Fig. 11</a></sub><br>
上图按序列内排名汇总，下图按平均 VUS-PR 排列。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>联邦主动学习：同样的标注预算，选到了谁？</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>全局均衡，每个客户端也均衡吗？</strong><br>
<a href="examples/previews/fal_clients.png"><img src="examples/previews/fal_clients.png" alt="全局均衡，每个客户端也均衡吗？" width="100%"></a><br>
<code>fal_clients</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=13">Zong & Huang · Fig. 4</a></sub><br>
按训练计数画圆，比较四种划分里的缺类。
</td>
<td width="50%" align="center" valign="top">
<strong>全局还是本地模型负责选样？</strong><br>
<a href="examples/previews/fal_selectors.png"><img src="examples/previews/fal_selectors.png" alt="全局还是本地模型负责选样？" width="100%"></a><br>
<code>fal_selectors</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=3">Zong & Huang · Fig. 1</a></sub><br>
在同样的九档预算上比较两种查询策略。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>尾类在累计标注中占多少？</strong><br>
<a href="examples/previews/fal_groups.png"><img src="examples/previews/fal_groups.png" alt="尾类在累计标注中占多少？" width="100%"></a><br>
<code>fal_groups</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=4">Zong & Huang · Fig. 2</a></sub><br>
先逐次累计，再对多次实验取平均。
</td>
<td width="50%" align="center" valign="top">
<strong>更换联邦优化器后，结论还一样吗？</strong><br>
<a href="examples/previews/fal_optimizer.png"><img src="examples/previews/fal_optimizer.png" alt="更换联邦优化器后，结论还一样吗？" width="100%"></a><br>
<code>fal_optimizer</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=16">Zong & Huang · Fig. 5</a></sub><br>
把优化器与选择器分开，公共基线不重复计数。
</td>
</tr>
</table>

</details>

<details>
<summary><strong>联邦长尾：先验、梯度和逐类表现</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>哪些全局常见类在本地很稀少？</strong><br>
<a href="examples/previews/grab_matrix.png"><img src="examples/previews/grab_matrix.png" alt="哪些全局常见类在本地很稀少？" width="100%"></a><br>
<code>grab_matrix</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2">Xiao et al. · Fig. 2</a></sub><br>
上条表示训练总量，下方给出各设备的计数。
</td>
<td width="50%" align="center" valign="top">
<strong>平均梯度差接近零，客户端是否一致？</strong><br>
<a href="examples/previews/grab_clients.png"><img src="examples/previews/grab_clients.png" alt="平均梯度差接近零，客户端是否一致？" width="100%"></a><br>
<code>grab_clients</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 4(a)</a></sub><br>
阴影是跨客户端标准差，不是种子置信区间。
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>先验误差下降，尾类识别率也上升吗？</strong><br>
<a href="examples/previews/grab_prior.png"><img src="examples/previews/grab_prior.png" alt="先验误差下降，尾类识别率也上升吗？" width="100%"></a><br>
<code>grab_prior</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 4(b)</a></sub><br>
实线读左轴，虚线读右轴。两者量纲不同。
</td>
<td width="50%" align="center" valign="top">
<strong>本地训练计数少，逐类表现怎样？</strong><br>
<a href="examples/previews/grab_class.png"><img src="examples/previews/grab_class.png" alt="本地训练计数少，逐类表现怎样？" width="100%"></a><br>
<code>grab_class</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 5(a)</a></sub><br>
分开读取训练柱高和两条评估曲线。
</td>
</tr>
</table>

</details>

## 快速开始

**1. 获取项目。** 使用 Python 3.10 或更高版本。在 PowerShell 里运行以下命令；已下载仓库的读者可以直接在仓库根目录安装依赖。

```powershell
git clone https://github.com/FierceMao/paperFig-skill.git
cd paperFig-skill
python -m pip install -r skills/paperfig-skill/scripts/requirements.txt
```

**2. 先画四张图。** 不用准备数据，也不需要安装 Codex。

```powershell
python skills/paperfig-skill/scripts/gallery.py out/quick --only chre_samples boundary paired_roc_pr posthoc_pair
```

打开 `out/quick/index.html`，点击“论文出处与绘制方法”。每张卡片都有来源、所需列、计算方法和重绘命令。生成后的图册离线可用，打开论文链接需要联网。图册说明和默认图注为中文，图内主要用英文短标签。

**3. 让 Codex 帮忙选图。** 将[技能目录](skills/paperfig-skill)安装到 Codex。已有同名目录时，先核对差异，不直接覆盖。

```powershell
$homeDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME ".codex" }
$skills = Join-Path $homeDir "skills"
New-Item -ItemType Directory -Force -Path $skills | Out-Null
if (Test-Path (Join-Path $skills "paperfig-skill")) { throw "paperfig-skill already exists" }
Copy-Item -Recurse .\skills\paperfig-skill $skills
```

<details>
<summary>macOS / Linux 安装命令</summary>

```bash
skills="${CODEX_HOME:-$HOME/.codex}/skills"
mkdir -p "$skills"
test ! -e "$skills/paperfig-skill" && cp -R skills/paperfig-skill "$skills/"
```

</details>

新开 Codex 会话，附上你有的文件，再提问。例如：

```text
用 $paperfig-skill 检查这份 CSV。我想知道完整方法在哪些数据集上反而降低了 G-mean。
先指出缺列、缺配对和单位问题。给一张主图和一张互补图，注明参考文献和图号。
只用我提供的结果，不推算缺失的折、不补显著性标记。
```

<details>
<summary><strong>只找样式、按论文筛选或生成全部图册</strong></summary>

```powershell
python skills/paperfig-skill/scripts/gallery.py --list --query "多标签"
python skills/paperfig-skill/scripts/gallery.py --list --paper lvis --mode source
python skills/paperfig-skill/scripts/gallery.py --describe subset_mix
python skills/paperfig-skill/scripts/gallery.py --list --paper tsbad
python skills/paperfig-skill/scripts/gallery.py out/graph --domain "图学习" --mode source
python skills/paperfig-skill/scripts/gallery.py out/gallery
```

最后一条命令会生成全部示例，可能需要几分钟以上。中断后**在相同命令末尾加 `--resume`**，校验清单后只补缺项。程序或样式有变化、文件被改动、旧目录缺少清单时，请使用新目录。正式实验图也使用新目录。

</details>

## 使用自己的数据

**先看输入能支持什么。** 比较 PR 曲线需要逐样本的真实标签和连续分数。只有一张汇总表时，可以做配对差值或排名，不能还原 PR 曲线。

| 你手头有什么 | 先选哪张图 | 要核对什么 |
|---|---|---|
| 训练样本与合成点坐标 | `chre_samples` | 原始类别、样本来源和共同坐标系；用训练记录区分原始点与合成点 |
| 逐样本测试分数 | `pr`、`paired_roc_pr` | 正类方向、样本 ID、是否同一测试集 |
| 各数据集的完整方法与消融结果 | `ablation` | 对照名称、指标方向、是否缺配对 |
| 两个分类器在同一批样本上的硬预测 | `cost_difference` | 两张独立混淆矩阵不足以确定配对误差 |
| 两个检测器的逐点得分与真实事件 | `pa_sweep` | 阈值需事先固定，整段补齐只用于事后评价 |
| 逐患者图像数和平均 Dice | `patient_means` | 图像平均与患者平均不同，均值不能还原病例散点 |
| 已对齐的脱敏背景、参考与预测掩膜 | `mask_overlay` | 需用户有权使用，打包表包含图像像素；二维分数不能替代三维评估 |
| 同一批序列上每个方法的 VUS-PR | `series_ranks` | 分开显示均分与逐序列平均秩，不能只给总体均分 |
| 只有类别计数或训练记录 | `instance_ranks`、`validation_dice` | 正图数、实例数、像素数及轮次不能混用 |

以 `pr` 为例，`scores.csv` 每行对应一种方法对一个测试样本的预测。下面只说明列的含义，不是可发表数据。

| 列名 | 含义 |
|---|---|
| `method` | 方法名，同名视为同一条曲线 |
| `id` | 测试样本 ID，同一方法不能重复 |
| `truth` | 真实标签 0 或 1，1 为关注的正类 |
| `score` | 正类排序分数，越大越偏正类 |

```powershell
python skills/paperfig-skill/scripts/figures.py pr scores.csv out/my-pr --context "同一独立测试集，标签 1 为少数类，score 为正类概率"
```

预处理、重采样和参数选择都只在训练集或交叉验证训练折内部进行。测试集仅用于最终评价。脚本能查部分输入错误，不能证明上游没有泄漏。示例表带有 `demo` 标识，重绘时需要 `--demo`。请用真实记录新建自己的 CSV。

## 换样式

| 论文版 | 报告版 | 黑白打印 |
|---|---|---|
| [![论文版](examples/paper.png)](examples/paper.png) | [![报告版](examples/talk.png)](examples/talk.png) | [![黑白版](examples/mono.png)](examples/mono.png) |

*图 2. 同一份[模拟参数实验](examples/sensitivity.csv)的三种呈现。上方显示跨数据集均值与样本标准差，下方是相对目标不平衡比 1 的百分点变化。标准差不表示置信区间。*

```powershell
python skills/paperfig-skill/scripts/figures.py sensitivity examples/sensitivity.csv out/colors --reference 1 --context "模拟数据上的目标不平衡比" --demo --compare palettes
```

打开 `out/colors/index.html` 对比四种通用配色。单独换版式用 `--theme paper`、`compact` 或 `talk`，换色用 `--palette classic`、`ocean`、`contrast` 或 `mono`。论文对照模板的默认 `source` 是按原图整理的近似色板，不保证逐像素相同。

整篇文章共用 [JSON 配置](skills/paperfig-skill/references/project-style.json)，或传入上次保存的 `--style out/colors/ocean/style.json`。方法名称用 `series`，样本角色用 `roles`，只改某类图用 `plots`。论文版优先使用 Times New Roman，实际字体记录在审计文件中。[完整样式说明](skills/paperfig-skill/references/styling.md)

## 公开数据核验

**先分清重绘和复现。** 读出表格、复算日志或模拟已说明的分布，都不等于重新训练论文模型。下面只发布处理脚本，不附原始数据和论文。

| 来源 | 能核对什么 | 不能还原什么 |
|---|---|---|
| [CLIMB](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) | 按表 2 的失衡比边界复算，360 项均值均在 0.1 个百分点内 | 图 5 有 304 个比较方向超出表格舍入可解释的范围 |
| [RB-CCR](https://arxiv.org/pdf/2105.04009#page=15) | 57 个任务、9 种分类器，表 5 的 378 个平均秩全部吻合 | 图 8 有 4 个特异度排名与表格略有出入；不等于重训模型 |
| [Simplicial SMOTE](https://arxiv.org/pdf/2503.03418#page=7) | 21 个任务、14 种方法，可分开重绘原图和重算校正检验 | 印刷精度会产生平局，原文横线不能套用到自己的数据 |
| [SMOTE 距离实验](https://proceedings.mlr.press/v300/sakho26a.html) | 独立运行均匀分布和 Phoneme 实验，比较 216 个图上读数 | 没有作者随机状态，距离比不代表分类性能 |
| [MC-CCR](https://arxiv.org/pdf/2004.03406#page=14) | 核对 720 个噪声曲线点，其中 120 个零噪声点可与表 5 交叉检查 | 作者发布的五次二折不能当作正文的十次十折 |
| [FairFAL](https://arxiv.org/pdf/2603.10341#page=13) | 图 4 的客户端计数按分配过程重放，400 格一致；图 3 与附表有 453/456 项按印刷精度相符 | 图中均值不能还原种子配对，计数不能还原样本身份 |
| [Fed-GraB](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | 核对 9 幅定量图；图 4(b) 各曲线只可读至第 179 或 181 轮 | 未补至 200 轮，也未将原图距离当作归一化概率距离 |
| [RBU](https://arxiv.org/pdf/1906.00452#page=12) | 从 31,200 条作者记录整理图 4 至 6；核对表 3 中对应图 6 的 48 个系数 | 其他未核对的表项和独立重训练 |
| [Nature Methods 图 3、6](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5) | 图 3 中 Dice 较高的预测仅覆盖 1/3 个目标；图 6a 的四种 AP 均能复算 | 同分处理和积分规则不同；没有恢复病例记录 |
| [区域大小与分割损失](https://arxiv.org/pdf/2104.08717) | 复核表 2 至 5 的 30 个均值；图 2 的绝对差曲线更符合按类取平均 | 逐病例分布、被截断的权重点及网络训练记录 |
| [分割过拟合](https://arxiv.org/pdf/2102.10365#page=5) | 图 1 可读 123/132 处；图 3、5 的跨零读数更符合测试均值减训练均值 | 保留 9 处断点；不能由均值反推体素点云 |
| [LVIS v0.5](https://arxiv.org/pdf/1908.03195#page=9) | 公开验证标注中出现 830 类，125 类属训练稀有组，约 15.1% | 质控前的 977 类及双轮原始标注 |
| [ACSL](https://arxiv.org/pdf/2104.00885#page=4) | 比较两个训练词表的实例频次，区分框数与不同图像数 | 从训练频次推断逐类 AP |
| [SubpopBench](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5) | 从表中计算方法相对 ERM 的变化 | 未说明的配对误差区间或逐种子轨迹 |
| [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26) | 15,340 个已发布分数复算 55 个均分，表 5 全部吻合；图 13、14 中相关系数 52/55 吻合 | 连续异常分数、计时日志和 3 项相关系数的差异原因 |
| [KDD 事件评价](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=7) | 3 条序列、5 种预测的逐点指标 45/45 与表 5 吻合 | 不能将逐点核验当作所有事件指标的验证 |

<details>
<summary><strong>从 RBU 作者表重绘一张图</strong></summary>

获取[指定版本的原表](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/results/results.csv)及[对应论文](https://arxiv.org/pdf/1906.00452)，分别命名为 `results.csv` 和 `rbu.pdf`。提取 PDF 需要 Poppler 的 `pdftotext`。只有 CSV 时省略 `--pdf rbu.pdf`，仅准备图 4 和图 5。

```powershell
python skills/paperfig-skill/scripts/prepare_rbu.py results.csv out/rbu-input --pdf rbu.pdf
python skills/paperfig-skill/scripts/figures.py nb_outcomes out/rbu-input/nb_outcomes.csv out/rbu-5 --reference RBU --context "作者公开的 30 个数据集结果，朴素贝叶斯分类器"
```

</details>

[联邦学习：选样、先验与梯度核验](skills/paperfig-skill/references/federated.md) · [医学图像的三组核验与脱敏切片输入](skills/paperfig-skill/references/imaging.md) · [五组表格实验的命令、来源与差异](skills/paperfig-skill/references/tabular.md) · [按版本整理 LVIS 与 Open Images](skills/paperfig-skill/references/guide.md#检测与分割) · [从四份指定 PDF 读表](skills/paperfig-skill/references/guide.md#没有训练记录时) · [RBU 复算说明](skills/paperfig-skill/references/guide.md#近邻采样与训练预算) · [时序异常数据和核验范围](skills/paperfig-skill/references/guide.md#时序异常检测)

## 输出文件

| 文件 | 用途 |
|---|---|
| `图型.pdf`、`图型.svg`、`图型.png` | 投稿、矢量编辑和预览，默认 PNG 为 300 dpi |
| `caption.md` | 独立图注，写明输入条件、单位和计算约定 |
| `style.json` | 本次生效的版式和色板 |
| `audit.json` | 输入摘要、统计量、来源、实际字体与软件版本 |
| `index.html`、`manifest.json` | 离线图册及其续画清单，不是单图模式的输出 |

## 开发与验证

在仓库根目录执行。新画法先按[图源收集规则](skills/paperfig-skill/references/collect.md)核对原图、图注和正文，再登记[字段与来源](skills/paperfig-skill/references/atlas.json)、[绘图入口](skills/paperfig-skill/scripts/paperfig/sources.py)、[配色](skills/paperfig-skill/references/source-colors.json)、示例和测试。

```powershell
python -B skills/paperfig-skill/scripts/gallery.py --check
python -B -m unittest discover -s skills/paperfig-skill/scripts
```

有本地 PDF 时，可用 `python skills/paperfig-skill/scripts/verify_sources.py papers --paper lvis` 检查 `papers/lvis.pdf` 中的图注定位。匹配图号和页码不能代替读图与核对算法。要更新公开预览，先用新目录生成完整图册，再运行 `python skills/paperfig-skill/scripts/preview_index.py out/gallery out/previews`，人工审阅后更新 `examples/previews`。

## 许可证

[MIT License](LICENSE) 适用于本项目的原创代码、文档和模拟示例。外部论文、数据集、作者代码和未公开稿件保留各自的权利与许可。引用图形思路时请引用原论文。
