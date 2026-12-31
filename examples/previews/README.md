# paperFig · Preview index / 全部图例

[English](../../README.md) · [简体中文](../../README.zh-CN.md)

**235 DEMOs.** All values are synthetic. Choose a question, open the preview at full size, then use its ID to generate a local CSV, caption and editable figure.

所有预览使用模拟数据，不能当作论文结果。点击图片放大，点击出处核对原文。将命令中的图型编号换成任一缩略图下的编号。在仓库根目录运行：

```bash
python skills/paperfig-skill/scripts/gallery.py --describe minority_types
python skills/paperfig-skill/scripts/gallery.py out/demo --only minority_types
```

[Catalogue / 图号与字段](../../skills/paperfig-skill/references/catalogue.md) · [Input guide / 数据口径](../../skills/paperfig-skill/references/guide.md)

<details open>
<summary><strong>Sampling and overlap / 采样与重叠 (29)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="mc_orbits.png"><img src="mc_orbits.png" alt="单中心清洗球的扩展与径向平移" width="100%"></a><br><strong>单中心清洗球的扩展与径向平移</strong><br><code>mc_orbits</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=5">mcccr · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mc_binary.png"><img src="mc_binary.png" alt="二分类清洗和合成的四阶段轨迹" width="100%"></a><br><strong>二分类清洗和合成的四阶段轨迹</strong><br><code>mc_binary</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=7">mcccr · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mc_decomposition.png"><img src="mc_decomposition.png" alt="逐目标类的六阶段分解与恢复" width="100%"></a><br><strong>逐目标类的六阶段分解与恢复</strong><br><code>mc_decomposition</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=7">mcccr · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mc_comparison.png"><img src="mc_comparison.png" alt="误标与断裂分布下的五幅过采样对照" width="100%"></a><br><strong>误标与断裂分布下的五幅过采样对照</strong><br><code>mc_comparison</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=8">mcccr · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="simple_shapes.png"><img src="simple_shapes.png" alt="四种少数类几何结构" width="100%"></a><br><strong>四种少数类几何结构</strong><br><code>simple_shapes</code><br><sub><a href="https://arxiv.org/pdf/2503.03418#page=5">simplesmote · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="phoneme_diversity.png"><img src="phoneme_diversity.png" alt="真实少数类的等分距离比" width="100%"></a><br><strong>真实少数类的等分距离比</strong><br><code>phoneme_diversity</code><br><sub><a href="https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17">sakho · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="absolute_distance.png"><img src="absolute_distance.png" alt="SMOTE 到最近原点的绝对距离" width="100%"></a><br><strong>SMOTE 到最近原点的绝对距离</strong><br><code>absolute_distance</code><br><sub><a href="https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17">sakho · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rb_spheres.png"><img src="rb_spheres.png" alt="能量控制下的清洗球与合成点" width="100%"></a><br><strong>能量控制下的清洗球与合成点</strong><br><code>rb_spheres</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=8">rbccr · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="rb_regions.png"><img src="rb_regions.png" alt="低、等、高势区域采样" width="100%"></a><br><strong>低、等、高势区域采样</strong><br><code>rb_regions</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=8">rbccr · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rb_methods.png"><img src="rb_methods.png" alt="分离少数簇上的六种采样点云" width="100%"></a><br><strong>分离少数簇上的六种采样点云</strong><br><code>rb_methods</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=9">rbccr · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pblo_density.png"><img src="pblo_density.png" alt="PBLO 采样与局部密度" width="100%"></a><br><strong>PBLO 采样与局部密度</strong><br><code>pblo_density</code><br><sub>Local layout / 本地模板</sub></td>
<td width="50%" align="center" valign="top"><a href="pblo_marginal.png"><img src="pblo_marginal.png" alt="PBLO 二维密度与边缘分布" width="100%"></a><br><strong>PBLO 二维密度与边缘分布</strong><br><code>pblo_marginal</code><br><sub>Local layout / 本地模板</sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="rbu_field.png"><img src="rbu_field.png" alt="径向欠采样与势场更新" width="100%"></a><br><strong>径向欠采样与势场更新</strong><br><code>rbu_field</code><br><sub><a href="https://arxiv.org/pdf/1906.00452#page=6">rbu · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="difficulty.png"><img src="difficulty.png" alt="邻域难度递增图" width="100%"></a><br><strong>邻域难度递增图</strong><br><code>difficulty</code><br><sub><a href="https://arxiv.org/pdf/2104.08548#page=7">anchor · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="chre_samples.png"><img src="chre_samples.png" alt="CHRE 重采样落点对照" width="100%"></a><br><strong>CHRE 重采样落点对照</strong><br><code>chre_samples</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">chre · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="diversity.png"><img src="diversity.png" alt="SMOTE 最近邻距离多样性" width="100%"></a><br><strong>SMOTE 最近邻距离多样性</strong><br><code>diversity</code><br><sub><a href="https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=5">sakho · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="minority_field.png"><img src="minority_field.png" alt="少数类径向势场" width="100%"></a><br><strong>少数类径向势场</strong><br><code>minority_field</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=8">rbccr · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="smote_tree.png"><img src="smote_tree.png" alt="过采样比例与剪枝后树规模" width="100%"></a><br><strong>过采样比例与剪枝后树规模</strong><br><code>smote_tree</code><br><sub><a href="https://arxiv.org/pdf/1106.1813#page=10">smote · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="smote_recall.png"><img src="smote_recall.png" alt="过采样比例与少数类识别率" width="100%"></a><br><strong>过采样比例与少数类识别率</strong><br><code>smote_recall</code><br><sub><a href="https://arxiv.org/pdf/1106.1813#page=11">smote · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="sampler_panels.png"><img src="sampler_panels.png" alt="ADG 四联采样机制图" width="100%"></a><br><strong>ADG 四联采样机制图</strong><br><code>sampler_panels</code><br><sub><a href="https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf#page=15">adg · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="hardness_bins.png"><img src="hardness_bins.png" alt="自步欠采样的难度箱贡献" width="100%"></a><br><strong>自步欠采样的难度箱贡献</strong><br><code>hardness_bins</code><br><sub><a href="https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300a841/290300a841.pdf#page=5">spe · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="overlap_auc.png"><img src="overlap_auc.png" alt="类重叠强度与集成训练轨迹" width="100%"></a><br><strong>类重叠强度与集成训练轨迹</strong><br><code>overlap_auc</code><br><sub><a href="https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300a841/290300a841.pdf#page=7">spe · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="minority_types.png"><img src="minority_types.png" alt="五近邻少数类类型的四种场景" width="100%"></a><br><strong>五近邻少数类类型的四种场景</strong><br><code>minority_types</code><br><sub><a href="https://arxiv.org/pdf/1906.00452#page=4">rbu · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rbu_sweep.png"><img src="rbu_sweep.png" alt="核宽度与欠采样比例的独立扫描" width="100%"></a><br><strong>核宽度与欠采样比例的独立扫描</strong><br><code>rbu_sweep</code><br><sub><a href="https://arxiv.org/pdf/1906.00452#page=9">rbu · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="budget_prior.png"><img src="budget_prior.png" alt="训练预算与少数类比例的双指标曲线" width="100%"></a><br><strong>训练预算与少数类比例的双指标曲线</strong><br><code>budget_prior</code><br><sub><a href="https://fosterprovost.com/wp-content/uploads/2019/07/Learning-when-training-data-are-costly.pdf#page=19">treeprior · Figs. 4–5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="samples.png"><img src="samples.png" alt="采样前后的样本分布" width="100%"></a><br><strong>采样前后的样本分布</strong><br><code>samples</code><br><sub><a href="https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf">adg · Fig. 1</a> · <a href="https://arxiv.org/pdf/1106.1813">smote · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="boundary.png"><img src="boundary.png" alt="分类器的决策区域" width="100%"></a><br><strong>分类器的决策区域</strong><br><code>boundary</code><br><sub><a href="https://arxiv.org/pdf/1106.1813">smote · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="marginal.png"><img src="marginal.png" alt="联合分布与边缘密度" width="100%"></a><br><strong>联合分布与边缘密度</strong><br><code>marginal</code><br><sub><a href="https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf">adg · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="overlap.png"><img src="overlap.png" alt="重采样前后的不平衡比与增广重叠率" width="100%"></a><br><strong>重采样前后的不平衡比与增广重叠率</strong><br><code>overlap</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf">syn · Figs. 2–4</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Across datasets / 跨数据集比较 (16)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="mc_clean_counts.png"><img src="mc_clean_counts.png" alt="原始数据的多分类器检验计数" width="100%"></a><br><strong>原始数据的多分类器检验计数</strong><br><code>mc_clean_counts</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=11">mcccr · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mc_noisy_counts.png"><img src="mc_noisy_counts.png" alt="加噪条件下的多分类器检验计数" width="100%"></a><br><strong>加噪条件下的多分类器检验计数</strong><br><code>mc_noisy_counts</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=15">mcccr · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="simple_fone.png"><img src="simple_fone.png" alt="Simplicial SMOTE 的 F1 平均秩与组间连线" width="100%"></a><br><strong>Simplicial SMOTE 的 F1 平均秩与组间连线</strong><br><code>simple_fone</code><br><sub><a href="https://arxiv.org/pdf/2503.03418#page=7">simplesmote · Fig. 4</a> · <a href="https://arxiv.org/pdf/2503.03418#page=8">simplesmote · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="simple_mcc.png"><img src="simple_mcc.png" alt="Simplicial SMOTE 的 MCC 平均秩与组间连线" width="100%"></a><br><strong>Simplicial SMOTE 的 MCC 平均秩与组间连线</strong><br><code>simple_mcc</code><br><sub><a href="https://arxiv.org/pdf/2503.03418#page=14">simplesmote · Figs. 9–10</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="climb_inventory.png"><img src="climb_inventory.png" alt="基准数据集构成与不平衡率" width="100%"></a><br><strong>基准数据集构成与不平衡率</strong><br><code>climb_inventory</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=4">climb · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rb_radar.png"><img src="rb_radar.png" alt="按分类器分面的六指标平均秩" width="100%"></a><br><strong>按分类器分面的六指标平均秩</strong><br><code>rb_radar</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=17">rbccr · Fig. 8</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pblo_significance.png"><img src="pblo_significance.png" alt="PBLO 平均秩与 Holm 联图" width="100%"></a><br><strong>PBLO 平均秩与 Holm 联图</strong><br><code>pblo_significance</code><br><sub>Local layout / 本地模板</sub></td>
<td width="50%" align="center" valign="top"><a href="chre_box.png"><img src="chre_box.png" alt="多分类器跨数据集箱线图" width="100%"></a><br><strong>多分类器跨数据集箱线图</strong><br><code>chre_box</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">chre · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pairwise.png"><img src="pairwise.png" alt="逐数据集配对胜平负散点" width="100%"></a><br><strong>逐数据集配对胜平负散点</strong><br><code>pairwise</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2026.115232">kcue · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="win_matrix.png"><img src="win_matrix.png" alt="方法族分组的严格胜率矩阵" width="100%"></a><br><strong>方法族分组的严格胜率矩阵</strong><br><code>win_matrix</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=17">climb · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="win_stack.png"><img src="win_stack.png" alt="多分类器胜平负堆叠图" width="100%"></a><br><strong>多分类器胜平负堆叠图</strong><br><code>win_stack</code><br><sub><a href="https://doi.org/10.1016/j.neucom.2026.133891">disj · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="posthoc_pair.png"><img src="posthoc_pair.png" alt="两种检验族的临界差联图" width="100%"></a><br><strong>两种检验族的临界差联图</strong><br><code>posthoc_pair</code><br><sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf#page=16">dem · Fig. 1(a,b)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="nb_outcomes.png"><img src="nb_outcomes.png" alt="固定分类器下的逐指标胜平负" width="100%"></a><br><strong>固定分类器下的逐指标胜平负</strong><br><code>nb_outcomes</code><br><sub><a href="https://arxiv.org/pdf/1906.00452#page=10">rbu · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rankmap.png"><img src="rankmap.png" alt="各数据集上的方法排名" width="100%"></a><br><strong>各数据集上的方法排名</strong><br><code>rankmap</code><br><sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf">dem · §3.2.2, Fig. 1</a> · <a href="https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf">adg · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="cd.png"><img src="cd.png" alt="平均秩与 Nemenyi 临界差" width="100%"></a><br><strong>平均秩与 Nemenyi 临界差</strong><br><code>cd</code><br><sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf">dem · Fig. 1(a), §3.2.4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="holm.png"><img src="holm.png" alt="相对固定对照的秩差与 Holm 校正" width="100%"></a><br><strong>相对固定对照的秩差与 Holm 校正</strong><br><code>holm</code><br><sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf">dem · §3.2.2, Fig. 1(b)</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Ablations / 消融与参数 (5)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="simple_sweep.png"><img src="simple_sweep.png" alt="邻居数与团大小的逐任务敏感性" width="100%"></a><br><strong>邻居数与团大小的逐任务敏感性</strong><br><code>simple_sweep</code><br><sub><a href="https://arxiv.org/pdf/2503.03418#page=10">simplesmote · Fig. 6</a> · <a href="https://arxiv.org/pdf/2503.03418#page=11">simplesmote · Fig. 7</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rb_energy.png"><img src="rb_energy.png" alt="能量扫描的分类器与指标矩阵" width="100%"></a><br><strong>能量扫描的分类器与指标矩阵</strong><br><code>rb_energy</code><br><sub><a href="https://arxiv.org/pdf/2105.04009#page=25">rbccr · Fig. 9</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pblo_sensitivity.png"><img src="pblo_sensitivity.png" alt="PBLO 目标比例与百分点变化" width="100%"></a><br><strong>PBLO 目标比例与百分点变化</strong><br><code>pblo_sensitivity</code><br><sub>Local layout / 本地模板</sub></td>
<td width="50%" align="center" valign="top"><a href="ablation.png"><img src="ablation.png" alt="完整方法与消融版本的逐数据集差值" width="100%"></a><br><strong>完整方法与消融版本的逐数据集差值</strong><br><code>ablation</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf">syn · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="sensitivity.png"><img src="sensitivity.png" alt="目标不平衡比的敏感性" width="100%"></a><br><strong>目标不平衡比的敏感性</strong><br><code>sensitivity</code><br><sub><a href="https://arxiv.org/pdf/1901.05555">cb · Fig. 5</a> · <a href="https://jmlr.org/papers/volume27/24-0428/24-0428.pdf">emc · Fig. 2</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Robustness / 噪声与稳健性 (6)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="mc_noise.png"><img src="mc_noise.png" alt="多类标签噪声的逐数据集退化曲线" width="100%"></a><br><strong>多类标签噪声的逐数据集退化曲线</strong><br><code>mc_noise</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=14">mcccr · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mc_affected.png"><img src="mc_affected.png" alt="受噪类别数与四指标平均退化" width="100%"></a><br><strong>受噪类别数与四指标平均退化</strong><br><code>mc_affected</code><br><sub><a href="https://arxiv.org/pdf/2004.03406#page=15">mcccr · Fig. 8</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="climb_robust.png"><img src="climb_robust.png" alt="标签噪声、缺失率与额外失衡" width="100%"></a><br><strong>标签噪声、缺失率与额外失衡</strong><br><code>climb_robust</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=8">climb · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="noise_auc.png"><img src="noise_auc.png" alt="标签翻转强度与 AUC" width="100%"></a><br><strong>标签翻转强度与 AUC</strong><br><code>noise_auc</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">chre · Fig. 6</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="noise_kde.png"><img src="noise_kde.png" alt="原少数类与噪声样本贡献分布" width="100%"></a><br><strong>原少数类与噪声样本贡献分布</strong><br><code>noise_kde</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">chre · Fig. 7</a></sub></td>
<td width="50%" align="center" valign="top"><a href="majority_error.png"><img src="majority_error.png" alt="多数类比例与测试错误" width="100%"></a><br><strong>多数类比例与测试错误</strong><br><code>majority_error</code><br><sub><a href="https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=6">ren · Fig. 2</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Training cost / 训练与成本 (13)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="climb_fone_time.png"><img src="climb_fone_time.png" alt="Macro-F1 与训练耗时的四档比较" width="100%"></a><br><strong>Macro-F1 与训练耗时的四档比较</strong><br><code>climb_fone_time</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21">climb · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="climb_bac_time.png"><img src="climb_bac_time.png" alt="Balanced Accuracy 与训练耗时的四档比较" width="100%"></a><br><strong>Balanced Accuracy 与训练耗时的四档比较</strong><br><code>climb_bac_time</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21">climb · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="cost_tradeoff.png"><img src="cost_tradeoff.png" alt="性能与时间或内存的权衡" width="100%"></a><br><strong>性能与时间或内存的权衡</strong><br><code>cost_tradeoff</code><br><sub><a href="https://doi.org/10.1016/j.patcog.2026.115232">kcue · Figs. 8–9</a></sub></td>
<td width="50%" align="center" valign="top"><a href="climb_runtime.png"><img src="climb_runtime.png" alt="四档不平衡率的性能与耗时" width="100%"></a><br><strong>四档不平衡率的性能与耗时</strong><br><code>climb_runtime</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=7">climb · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="phase_error.png"><img src="phase_error.png" alt="不平衡训练与均衡测试错误率" width="100%"></a><br><strong>不平衡训练与均衡测试错误率</strong><br><code>phase_error</code><br><sub><a href="https://arxiv.org/pdf/1906.07413#page=9">ldam · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="incremental.png"><img src="incremental.png" alt="长尾类增量学习性能" width="100%"></a><br><strong>长尾类增量学习性能</strong><br><code>incremental</code><br><sub><a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=9">ltcil · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mesa_budget.png"><img src="mesa_budget.png" alt="不同集成算法的累计训练预算" width="100%"></a><br><strong>不同集成算法的累计训练预算</strong><br><code>mesa_budget</code><br><sub><a href="https://proceedings.neurips.cc/paper/2020/file/a64bd53139f71961c5c31a9af03d775e-Paper.pdf#page=8">mesa · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="replay_gradients.png"><img src="replay_gradients.png" alt="类增量回放与梯度失衡" width="100%"></a><br><strong>类增量回放与梯度失衡</strong><br><code>replay_gradients</code><br><sub><a href="https://arxiv.org/pdf/2402.18528#page=3">cilhe · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="exemplar_sweep.png"><img src="exemplar_sweep.png" alt="每类回放预算与平均增量准确率" width="100%"></a><br><strong>每类回放预算与平均增量准确率</strong><br><code>exemplar_sweep</code><br><sub><a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=12">ltcil · Fig. 7</a></sub></td>
<td width="50%" align="center" valign="top"><a href="lws_weights.png"><img src="lws_weights.png" alt="不同任务到达顺序下的逐类 LWS 系数" width="100%"></a><br><strong>不同任务到达顺序下的逐类 LWS 系数</strong><br><code>lws_weights</code><br><sub><a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=13">ltcil · Fig. 8</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="task_gradients.png"><img src="task_gradients.png" alt="按类别到达任务观察回放 PN 梯度比" width="100%"></a><br><strong>按类别到达任务观察回放 PN 梯度比</strong><br><code>task_gradients</code><br><sub><a href="https://www.cs.uic.edu/~liub/publications/CVPR-2023-Yidou-Guo.pdf#page=4">guocil · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="learning.png"><img src="learning.png" alt="训练过程中的指标变化" width="100%"></a><br><strong>训练过程中的指标变化</strong><br><code>learning</code><br><sub><a href="https://arxiv.org/pdf/1906.07413">ldam · Fig. 3</a> · <a href="https://arxiv.org/pdf/1901.05555">cb · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="budget.png"><img src="budget.png" alt="相同训练样本预算下的性能" width="100%"></a><br><strong>相同训练样本预算下的性能</strong><br><code>budget</code><br><sub><a href="https://proceedings.neurips.cc/paper/2020/file/a64bd53139f71961c5c31a9af03d775e-Paper.pdf">mesa · Fig. 4</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Predictions and errors / 预测与误差 (12)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="rare_matrix.png"><img src="rare_matrix.png" alt="稀有正类的混淆计数与三个分数" width="100%"></a><br><strong>稀有正类的混淆计数与三个分数</strong><br><code>rare_matrix</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7">pitfalls · Fig. 5(a)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ece_size.png"><img src="ece_size.png" alt="样本量与经验校准误差" width="100%"></a><br><strong>样本量与经验校准误差</strong><br><code>ece_size</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7">pitfalls · Fig. 5(b)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="patient_means.png"><img src="patient_means.png" alt="病例等权与图像等权的层级汇总" width="100%"></a><br><strong>病例等权与图像等权的层级汇总</strong><br><code>patient_means</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">pitfalls · Fig. 6(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="patient_dots.png"><img src="patient_dots.png" alt="按病例着色的箱线与原始点" width="100%"></a><br><strong>按病例着色的箱线与原始点</strong><br><code>patient_dots</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">pitfalls · Fig. 6(c)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="loss_cdf.png"><img src="loss_cdf.png" alt="Focal Loss 累计损失份额" width="100%"></a><br><strong>Focal Loss 累计损失份额</strong><br><code>loss_cdf</code><br><sub><a href="https://arxiv.org/pdf/1708.02002#page=7">focal · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="reliability.png"><img src="reliability.png" alt="置信度直方图与可靠性图" width="100%"></a><br><strong>置信度直方图与可靠性图</strong><br><code>reliability</code><br><sub><a href="https://proceedings.mlr.press/v70/guo17a/guo17a.pdf#page=1">cal · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="paired_roc_pr.png"><img src="paired_roc_pr.png" alt="同一分数下的 ROC 与 PR" width="100%"></a><br><strong>同一分数下的 ROC 与 PR</strong><br><code>paired_roc_pr</code><br><sub><a href="https://mark.goadrich.com/articles/davisgoadrichpr.pdf#page=2">pr · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="am_risk.png"><img src="am_risk.png" alt="KNN 验证集的类别等权错误风险" width="100%"></a><br><strong>KNN 验证集的类别等权错误风险</strong><br><code>am_risk</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf#page=10">syn · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pr.png"><img src="pr.png" alt="精确率与召回率曲线" width="100%"></a><br><strong>精确率与召回率曲线</strong><br><code>pr</code><br><sub><a href="https://mark.goadrich.com/articles/davisgoadrichpr.pdf">pr · Fig. 1；插值参见作者长版 Fig. 10</a></sub></td>
<td width="50%" align="center" valign="top"><a href="roc.png"><img src="roc.png" alt="受试者工作特征曲线" width="100%"></a><br><strong>受试者工作特征曲线</strong><br><code>roc</code><br><sub><a href="https://mark.goadrich.com/articles/davisgoadrichpr.pdf">pr · Fig. 1</a> · <a href="https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf">adg · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="confusion.png"><img src="confusion.png" alt="混淆矩阵与类内错误率" width="100%"></a><br><strong>混淆矩阵与类内错误率</strong><br><code>confusion</code><br><sub><a href="https://proceedings.mlr.press/v162/guo22e/guo22e.pdf">adapt · Fig. 3(a,b)</a> · <a href="https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf">wei · 作者合并版附录 Fig. 7，PDF p. 12</a></sub></td>
<td width="50%" align="center" valign="top"><a href="calibration.png"><img src="calibration.png" alt="少数类概率校准" width="100%"></a><br><strong>少数类概率校准</strong><br><code>calibration</code><br><sub><a href="https://proceedings.mlr.press/v70/guo17a/guo17a.pdf">cal · Fig. 1</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Long tails / 长尾分布 (11)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="effective_n.png"><img src="effective_n.png" alt="实际样本数与有效样本数" width="100%"></a><br><strong>实际样本数与有效样本数</strong><br><code>effective_n</code><br><sub><a href="https://arxiv.org/pdf/1901.05555#page=7">cb · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="weight_norm.png"><img src="weight_norm.png" alt="按训练频次排列的分类头范数" width="100%"></a><br><strong>按训练频次排列的分类头范数</strong><br><code>weight_norm</code><br><sub><a href="https://arxiv.org/pdf/2007.07314#page=4">logit · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="class_confusion.png"><img src="class_confusion.png" alt="长尾多方法逐类混淆矩阵" width="100%"></a><br><strong>长尾多方法逐类混淆矩阵</strong><br><code>class_confusion</code><br><sub><a href="https://arxiv.org/pdf/2207.09052#page=16">bcl · Supplement Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="lt_grid.png"><img src="lt_grid.png" alt="头尾类别比与不平衡率网格" width="100%"></a><br><strong>头尾类别比与不平衡率网格</strong><br><code>lt_grid</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf#page=2">soup · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="lt_average.png"><img src="lt_average.png" alt="跨头尾配置的边际准确率" width="100%"></a><br><strong>跨头尾配置的边际准确率</strong><br><code>lt_average</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf#page=5">soup · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="expert_usage.png"><img src="expert_usage.png" alt="按训练频次分组的专家调用量" width="100%"></a><br><strong>按训练频次分组的专家调用量</strong><br><code>expert_usage</code><br><sub><a href="https://arxiv.org/pdf/2010.01809#page=9">ride · Fig. 6</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="class_mass.png"><img src="class_mass.png" alt="长尾预测类别概率质量" width="100%"></a><br><strong>长尾预测类别概率质量</strong><br><code>class_mass</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2020/file/2ba61cc3a8f44143e1f2f13b2b729ab3-Paper.pdf#page=6">balne · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="class_accuracy.png"><img src="class_accuracy.png" alt="逐类与总体准确率联图" width="100%"></a><br><strong>逐类与总体准确率联图</strong><br><code>class_accuracy</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/eeffa70bcbbd43f6bd067edebc6595e8-Paper-Conference.pdf#page=4">resample · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="head_sampler.png"><img src="head_sampler.png" alt="表征采样策略与分类头" width="100%"></a><br><strong>表征采样策略与分类头</strong><br><code>head_sampler</code><br><sub><a href="https://arxiv.org/pdf/1910.09217#page=6">dec · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="tail.png"><img src="tail.png" alt="训练频次与逐类召回率" width="100%"></a><br><strong>训练频次与逐类召回率</strong><br><code>tail</code><br><sub><a href="https://arxiv.org/pdf/1906.07413">ldam · Figs. 2, 4</a> · <a href="https://arxiv.org/pdf/1910.09217">dec · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="shot.png"><img src="shot.png" alt="不同训练频次组的测试表现" width="100%"></a><br><strong>不同训练频次组的测试表现</strong><br><code>shot</code><br><sub><a href="https://arxiv.org/pdf/1910.09217">dec · Fig. 1</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Graphs and text / 图与文本 (5)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="node_counts.png"><img src="node_counts.png" alt="图节点增补规模" width="100%"></a><br><strong>图节点增补规模</strong><br><code>node_counts</code><br><sub><a href="https://ojs.aaai.org/index.php/AAAI/article/download/25622/25394#page=7">graphsr · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="scale_auc.png"><img src="scale_auc.png" alt="图过采样尺度敏感性" width="100%"></a><br><strong>图过采样尺度敏感性</strong><br><code>scale_auc</code><br><sub><a href="https://par.nsf.gov/servlets/purl/10249487#page=7">graphsmote · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="emco_gamma.png"><img src="emco_gamma.png" alt="稀有文本类别的生成参数敏感性" width="100%"></a><br><strong>稀有文本类别的生成参数敏感性</strong><br><code>emco_gamma</code><br><sub><a href="https://jmlr.org/papers/volume27/24-0428/24-0428.pdf#page=16">emc · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="topology_sweep.png"><img src="topology_sweep.png" alt="图拓扑冲突敏感性" width="100%"></a><br><strong>图拓扑冲突敏感性</strong><br><code>topology_sweep</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2021/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf#page=8">renode · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="graph_margin.png"><img src="graph_margin.png" alt="图节点间隔作用范围" width="100%"></a><br><strong>图节点间隔作用范围</strong><br><code>graph_margin</code><br><sub><a href="https://proceedings.mlr.press/v162/song22a/song22a.pdf#page=8">tam · Fig. 3</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Costs and metrics / 代价与评估 (8)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="grade_cost.png"><img src="grade_cost.png" alt="有序误判与预设代价" width="100%"></a><br><strong>有序误判与预设代价</strong><br><code>grade_cost</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=6">pitfalls · Fig. 4(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="cost_curve.png"><img src="cost_curve.png" alt="归一化误判代价曲线" width="100%"></a><br><strong>归一化误判代价曲线</strong><br><code>cost_curve</code><br><sub><a href="https://www.lamda.nju.edu.cn/publication/tkde06.pdf#page=8">cost · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pr_gain.png"><img src="pr_gain.png" alt="PR 与精确率召回率增益" width="100%"></a><br><strong>PR 与精确率召回率增益</strong><br><code>pr_gain</code><br><sub><a href="https://proceedings.neurips.cc/paper/2015/file/33e8075e9970de0cfea955afd4644bb2-Paper.pdf#page=5">prg · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="metric_paths.png"><img src="metric_paths.png" alt="优化目标与不同阳性率子群的 AUROC" width="100%"></a><br><strong>优化目标与不同阳性率子群的 AUROC</strong><br><code>metric_paths</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/4df3510ad02a86d69dc32388d91606f8-Paper-Conference.pdf#page=6">aurocn · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="roc_envelope.png"><img src="roc_envelope.png" alt="ROC 上凸包与错误率下包络" width="100%"></a><br><strong>ROC 上凸包与错误率下包络</strong><br><code>roc_envelope</code><br><sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=12">pcf_nrc · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="sampling_cost.png"><img src="sampling_cost.png" alt="过采样与欠采样的代价适用区间" width="100%"></a><br><strong>过采样与欠采样的代价适用区间</strong><br><code>sampling_cost</code><br><sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=23">pcf_nrc · Fig. 10</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="cost_interval.png"><img src="cost_interval.png" alt="单一分类器代价的条件抽样区间" width="100%"></a><br><strong>单一分类器代价的条件抽样区间</strong><br><code>cost_interval</code><br><sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=31">pcf_nrc · Fig. 16</a></sub></td>
<td width="50%" align="center" valign="top"><a href="cost_difference.png"><img src="cost_difference.png" alt="两个分类器的配对代价差与区间" width="100%"></a><br><strong>两个分类器的配对代价差与区间</strong><br><code>cost_difference</code><br><sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=35">pcf_nrc · Figs. 19–20</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Multi-label data / 多标签与文本 (3)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="label_sampling.png"><img src="label_sampling.png" alt="标签共现与类均衡采样后果" width="100%"></a><br><strong>标签共现与类均衡采样后果</strong><br><code>label_sampling</code><br><sub><a href="https://arxiv.org/pdf/2007.09654#page=11">dbl · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="text_cooccurrence.png"><img src="text_cooccurrence.png" alt="多标签文本频数与共现" width="100%"></a><br><strong>多标签文本频数与共现</strong><br><code>text_cooccurrence</code><br><sub><a href="https://aclanthology.org/2021.emnlp-main.643.pdf#page=2">mltext · Fig. 2</a> · <a href="https://aclanthology.org/2021.emnlp-main.643.pdf#page=8">mltext · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="label_confidence.png"><img src="label_confidence.png" alt="正负标签的训练置信度" width="100%"></a><br><strong>正负标签的训练置信度</strong><br><code>label_confidence</code><br><sub><a href="https://arxiv.org/pdf/2009.14119#page=5">asl · Fig. 4</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Semi-supervision and shift / 半监督与偏移 (8)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="soft_pseudo.png"><img src="soft_pseudo.png" alt="DARP 软伪标签矩阵" width="100%"></a><br><strong>DARP 软伪标签矩阵</strong><br><code>soft_pseudo</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2020/file/a7968b4339a1b85b7dbdb362dc44f9c4-Paper.pdf#page=9">darp · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="label_shift.png"><img src="label_shift.png" alt="先验偏移强度与黑盒校正" width="100%"></a><br><strong>先验偏移强度与黑盒校正</strong><br><code>label_shift</code><br><sub><a href="https://proceedings.mlr.press/v80/lipton18a/lipton18a.pdf#page=6">bbse · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pu_risk.png"><img src="pu_risk.png" alt="正例与未标注学习的风险轨迹" width="100%"></a><br><strong>正例与未标注学习的风险轨迹</strong><br><code>pu_risk</code><br><sub><a href="https://proceedings.neurips.cc/paper/2017/file/7cce53cf90577442771720a370c3c723-Paper.pdf#page=4">nnpu · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ssl_grid.png"><img src="ssl_grid.png" alt="有标签与无标签不平衡率交叉图" width="100%"></a><br><strong>有标签与无标签不平衡率交叉图</strong><br><code>ssl_grid</code><br><sub><a href="https://proceedings.mlr.press/v162/guo22e/guo22e.pdf#page=7">adapt · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="prior_path.png"><img src="prior_path.png" alt="无标签类先验从同向到反向" width="100%"></a><br><strong>无标签类先验从同向到反向</strong><br><code>prior_path</code><br><sub><a href="https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf#page=7">wei · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ssl_test.png"><img src="ssl_test.png" alt="均匀与反向长尾下的测试混淆" width="100%"></a><br><strong>均匀与反向长尾下的测试混淆</strong><br><code>ssl_test</code><br><sub><a href="https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf#page=12">wei · Appendix Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pu_f1.png"><img src="pu_f1.png" alt="不平衡 PU 学习的逐轮 F1" width="100%"></a><br><strong>不平衡 PU 学习的逐轮 F1</strong><br><code>pu_f1</code><br><sub><a href="https://www.ijcai.org/proceedings/2021/0412.pdf#page=6">imbpu · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="pu_meta_f1.png"><img src="pu_meta_f1.png" alt="带元学习的 PU 逐轮 F1" width="100%"></a><br><strong>带元学习的 PU 逐轮 F1</strong><br><code>pu_meta_f1</code><br><sub><a href="https://www.ijcai.org/proceedings/2021/0412.pdf#page=6">imbpu · Fig. 3</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Open sets and anomalies / 开放集与异常 (4)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="open_gain.png"><img src="open_gain.png" alt="开放长尾逐类 F1 增益" width="100%"></a><br><strong>开放长尾逐类 F1 增益</strong><br><code>open_gain</code><br><sub><a href="https://arxiv.org/pdf/1904.05160#page=6">oltr · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="anomaly_labels.png"><img src="anomaly_labels.png" alt="异常标注量与检测性能" width="100%"></a><br><strong>异常标注量与检测性能</strong><br><code>anomaly_labels</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/cf93972b116ca5268827d575f2cc226b-Paper-Datasets_and_Benchmarks.pdf#page=7">adbench · Fig. 4(b)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="ood_errors.png"><img src="ood_errors.png" alt="长尾检测中的错拒与误收" width="100%"></a><br><strong>长尾检测中的错拒与误收</strong><br><code>ood_errors</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf#page=2">lt_ood · Fig. 1(a)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ood_adapt.png"><img src="ood_adapt.png" alt="测试时适应的分布外混合比例" width="100%"></a><br><strong>测试时适应的分布外混合比例</strong><br><code>ood_adapt</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/ee657707107aa886da19ef6c4b311975-Paper-Conference.pdf#page=10">noda · Fig. 3</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Federation and groups / 联邦与群体 (22)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="grab_trace.png"><img src="grab_trace.png" alt="固定类别的累积正负梯度差" width="100%"></a><br><strong>固定类别的累积正负梯度差</strong><br><code>grab_trace</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2">fgrab · Fig. 1(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="grab_matrix.png"><img src="grab_matrix.png" alt="全局长尾条带与局部类别热图" width="100%"></a><br><strong>全局长尾条带与局部类别热图</strong><br><code>grab_matrix</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2">fgrab · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="grab_clients.png"><img src="grab_clients.png" alt="跨客户端的梯度差均值与标准差" width="100%"></a><br><strong>跨客户端的梯度差均值与标准差</strong><br><code>grab_clients</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">fgrab · Fig. 4(a)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="grab_prior.png"><img src="grab_prior.png" alt="先验向量距离与尾类识别率" width="100%"></a><br><strong>先验向量距离与尾类识别率</strong><br><code>grab_prior</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">fgrab · Fig. 4(b)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="grab_scope.png"><img src="grab_scope.png" alt="全局先验和本地先验的逐轮对照" width="100%"></a><br><strong>全局先验和本地先验的逐轮对照</strong><br><code>grab_scope</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">fgrab · Fig. 4(c)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="grab_class.png"><img src="grab_class.png" alt="局部训练频数与两种逐类准确率" width="100%"></a><br><strong>局部训练频数与两种逐类准确率</strong><br><code>grab_class</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">fgrab · Fig. 5(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="grab_suffix.png"><img src="grab_suffix.png" alt="按尾部连续区间启用梯度平衡" width="100%"></a><br><strong>按尾部连续区间启用梯度平衡</strong><br><code>grab_suffix</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">fgrab · Fig. 5(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="grab_target.png"><img src="grab_target.png" alt="固定控制目标的敏感性曲线" width="100%"></a><br><strong>固定控制目标的敏感性曲线</strong><br><code>grab_target</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9">fgrab · Fig. 6(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="grab_pid.png"><img src="grab_pid.png" alt="比例积分微分参数的梯度轨迹" width="100%"></a><br><strong>比例积分微分参数的梯度轨迹</strong><br><code>grab_pid</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9">fgrab · Fig. 6(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="grab_sweep.png"><img src="grab_sweep.png" alt="多档全局失衡比下的联邦方法对比" width="100%"></a><br><strong>多档全局失衡比下的联邦方法对比</strong><br><code>grab_sweep</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9">fgrab · Fig. 6(c)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="fal_selectors.png"><img src="fal_selectors.png" alt="全局或本地模型选择标注样本" width="100%"></a><br><strong>全局或本地模型选择标注样本</strong><br><code>fal_selectors</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=3">factive · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="fal_groups.png"><img src="fal_groups.png" alt="查询样本中头中尾三组的累计占比" width="100%"></a><br><strong>查询样本中头中尾三组的累计占比</strong><br><code>fal_groups</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=4">factive · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="fal_clients.png"><img src="fal_clients.png" alt="客户端异质性与全局长尾的气泡矩阵" width="100%"></a><br><strong>客户端异质性与全局长尾的气泡矩阵</strong><br><code>fal_clients</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=13">factive · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="fal_benchmark.png"><img src="fal_benchmark.png" alt="联邦主动学习的多数据集预算网格" width="100%"></a><br><strong>联邦主动学习的多数据集预算网格</strong><br><code>fal_benchmark</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=7">factive · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="fal_optimizer.png"><img src="fal_optimizer.png" alt="切换联邦优化器后的标注收益" width="100%"></a><br><strong>切换联邦优化器后的标注收益</strong><br><code>fal_optimizer</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=16">factive · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="fal_population.png"><img src="fal_population.png" alt="客户端数量与标注预算的交叉比较" width="100%"></a><br><strong>客户端数量与标注预算的交叉比较</strong><br><code>fal_population</code><br><sub><a href="https://arxiv.org/pdf/2603.10341#page=17">factive · Fig. 6</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="federated_mix.png"><img src="federated_mix.png" alt="联邦轮次中的全局类别构成估计" width="100%"></a><br><strong>联邦轮次中的全局类别构成估计</strong><br><code>federated_mix</code><br><sub><a href="https://cdn.aaai.org/ojs/17219/17219-13-20713-1-2-20210518.pdf#page=6">fldetaaai · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="worst_group.png"><img src="worst_group.png" alt="整体错误与最差子群错误" width="100%"></a><br><strong>整体错误与最差子群错误</strong><br><code>worst_group</code><br><sub><a href="https://proceedings.mlr.press/v119/sagawa20a/sagawa20a.pdf#page=4">sagawa · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="client_counts.png"><img src="client_counts.png" alt="客户端标签偏斜双热图" width="100%"></a><br><strong>客户端标签偏斜双热图</strong><br><code>client_counts</code><br><sub><a href="https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=6">fedlc · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="aggregate_accuracy.png"><img src="aggregate_accuracy.png" alt="联邦聚合前后的逐类表现" width="100%"></a><br><strong>联邦聚合前后的逐类表现</strong><br><code>aggregate_accuracy</code><br><sub><a href="https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=8">fedlc · Fig. 6</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="group_penalty.png"><img src="group_penalty.png" alt="正则强度与四子群泛化轨迹" width="100%"></a><br><strong>正则强度与四子群泛化轨迹</strong><br><code>group_penalty</code><br><sub><a href="https://arxiv.org/pdf/1911.08731#page=5">gdro · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="group_adjustment.png"><img src="group_adjustment.png" alt="子群调整强度与训练验证差距" width="100%"></a><br><strong>子群调整强度与训练验证差距</strong><br><code>group_adjustment</code><br><sub><a href="https://arxiv.org/pdf/1911.08731#page=7">gdro · Fig. 3</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Regression / 不平衡回归 (6)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="label_error.png"><img src="label_error.png" alt="同频数下的分类与回归误差" width="100%"></a><br><strong>同频数下的分类与回归误差</strong><br><code>label_error</code><br><sub><a href="https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=3">dir · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="target_surface.png"><img src="target_surface.png" alt="二维回归目标与预测分布" width="100%"></a><br><strong>二维回归目标与预测分布</strong><br><code>target_surface</code><br><sub><a href="https://arxiv.org/pdf/2203.16427#page=6">bmse · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="feature_cosine.png"><img src="feature_cosine.png" alt="连续目标特征统计相似性" width="100%"></a><br><strong>连续目标特征统计相似性</strong><br><code>feature_cosine</code><br><sub><a href="https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=4">dir · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="dir_zero_gain.png"><img src="dir_zero_gain.png" alt="训练缺口与插值、外推 MAE 改善" width="100%"></a><br><strong>训练缺口与插值、外推 MAE 改善</strong><br><code>dir_zero_gain</code><br><sub><a href="https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=7">dir · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="rank_zero_gain.png"><img src="rank_zero_gain.png" alt="零样本目标上的 RankSim 相对表现" width="100%"></a><br><strong>零样本目标上的 RankSim 相对表现</strong><br><code>rank_zero_gain</code><br><sub><a href="https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8">ranksim · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rank_matrices.png"><img src="rank_matrices.png" alt="按测试批平均的标签与特征排名矩阵" width="100%"></a><br><strong>按测试批平均的标签与特征排名矩阵</strong><br><code>rank_matrices</code><br><sub><a href="https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8">ranksim · Fig. 3</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Data streams / 数据流与漂移 (3)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="online_recall.png"><img src="online_recall.png" alt="在线类别比例变化与分段召回率" width="100%"></a><br><strong>在线类别比例变化与分段召回率</strong><br><code>online_recall</code><br><sub><a href="https://pure-oai.bham.ac.uk/ws/files/17789377/Wang_Resampling_based_ensemble_methods_IEEE_Transactions_Knowledge_Data_Engineering_2014.pdf#page=10">streamtop · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="stream_gmean.png"><img src="stream_gmean.png" alt="多类漂移过程与局部 G-mean" width="100%"></a><br><strong>多类漂移过程与局部 G-mean</strong><br><code>stream_gmean</code><br><sub><a href="https://proceedings.mlr.press/v183/lipska22a/lipska22a.pdf#page=8">stream · Figs. 1–2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="decayed_gmean.png"><img src="decayed_gmean.png" alt="数据流的时间衰减 G-mean" width="100%"></a><br><strong>数据流的时间衰减 G-mean</strong><br><code>decayed_gmean</code><br><sub><a href="https://pure-oai.bham.ac.uk/ws/files/58275152/Wang_et_al_2018_A_systematic_study_of_online_class_imbalance_IEEE_Transactions_on_Neural_Networks_and_Learning_Systems.pdf#page=17">drift · Fig. 3</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Local errors and ensembles / 局部失败与集成 (5)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="rule_coverage.png"><img src="rule_coverage.png" alt="低覆盖规则的累积错误分布" width="100%"></a><br><strong>低覆盖规则的累积错误分布</strong><br><code>rule_coverage</code><br><sub><a href="https://storm.cis.fordham.edu/gweiss/papers/ml95.pdf#page=4">weiss95 · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="kappa_plane.png"><img src="kappa_plane.png" alt="集成差异性与分类表现" width="100%"></a><br><strong>集成差异性与分类表现</strong><br><code>kappa_plane</code><br><sub><a href="https://doi.org/10.1016/j.neucom.2026.133891">disj · Fig. 11</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="disjunct_bins.png"><img src="disjunct_bins.png" alt="按小析取项规模分箱的测试计数" width="100%"></a><br><strong>按小析取项规模分箱的测试计数</strong><br><code>disjunct_bins</code><br><sub><a href="https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2">weiss00 · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="error_concentration.png"><img src="error_concentration.png" alt="小析取项错误集中度 EC" width="100%"></a><br><strong>小析取项错误集中度 EC</strong><br><code>error_concentration</code><br><sub><a href="https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2">weiss00 · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="type_ranks.png"><img src="type_ranks.png" alt="少数类类型占比与重采样排名" width="100%"></a><br><strong>少数类类型占比与重采样排名</strong><br><code>type_ranks</code><br><sub><a href="https://arxiv.org/pdf/1906.00452#page=12">rbu · Fig. 6</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Long-tailed generation / 长尾生成 (2)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="generated_mix.png"><img src="generated_mix.png" alt="长尾生成的类别覆盖与 FID" width="100%"></a><br><strong>长尾生成的类别覆盖与 FID</strong><br><code>generated_mix</code><br><sub><a href="https://proceedings.mlr.press/v161/rangwani21a/rangwani21a.pdf#page=2">cbgan · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="diffusion_field.png"><img src="diffusion_field.png" alt="长尾扩散模型的得分拟合误差" width="100%"></a><br><strong>长尾扩散模型的得分拟合误差</strong><br><code>diffusion_field</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf#page=9">ltgen · Fig. 1</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Recommendation / 推荐与曝光 (4)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="popularity.png"><img src="popularity.png" alt="评分量驱动的物品头中尾" width="100%"></a><br><strong>评分量驱动的物品头中尾</strong><br><code>popularity</code><br><sub><a href="https://arxiv.org/pdf/2006.04275#page=3">pop · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="item_drift.png"><img src="item_drift.png" alt="物品热度的相邻与累积漂移" width="100%"></a><br><strong>物品热度的相邻与累积漂移</strong><br><code>item_drift</code><br><sub><a href="https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=3">pda · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="recommendation_rate.png"><img src="recommendation_rate.png" alt="十个热度组的推荐份额与离散度" width="100%"></a><br><strong>十个热度组的推荐份额与离散度</strong><br><code>recommendation_rate</code><br><sub><a href="https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=7">pda · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="item_overlap.png"><img src="item_overlap.png" alt="推荐列表与热门榜的交并比" width="100%"></a><br><strong>推荐列表与热门榜的交并比</strong><br><code>item_overlap</code><br><sub><a href="https://fi.ee.tsinghua.edu.cn/~gaochen/papers/WWW2021-DICE.pdf#page=9">dice · Fig. 5(a)</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Active learning / 主动学习 (4)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="query_accuracy.png"><img src="query_accuracy.png" alt="标注预算与样本池平衡准确率" width="100%"></a><br><strong>标注预算与样本池平衡准确率</strong><br><code>query_accuracy</code><br><sub><a href="https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8">galaxy · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="query_yield.png"><img src="query_yield.png" alt="标注预算与累计发现的目标类样本" width="100%"></a><br><strong>标注预算与累计发现的目标类样本</strong><br><code>query_yield</code><br><sub><a href="https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8">galaxy · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="query_noise.png"><img src="query_noise.png" alt="标注噪声下的查询效率" width="100%"></a><br><strong>标注噪声下的查询效率</strong><br><code>query_noise</code><br><sub><a href="https://raw.githubusercontent.com/mlresearch/v267/main/assets/nuggehalli25a/nuggehalli25a.pdf#page=8">active25 · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="query_tail.png"><img src="query_tail.png" alt="标注策略在长尾频次段上的表现" width="100%"></a><br><strong>标注策略在长尾频次段上的表现</strong><br><code>query_tail</code><br><sub><a href="https://raw.githubusercontent.com/mlresearch/v267/main/assets/nuggehalli25a/nuggehalli25a.pdf#page=9">active25 · Fig. 7</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Rare text labels / 文本与长尾 (2)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="label_inventory.png"><img src="label_inventory.png" alt="完整词表中的稀有与未出现标签" width="100%"></a><br><strong>完整词表中的稀有与未出现标签</strong><br><code>label_inventory</code><br><sub><a href="https://aclanthology.org/D18-1352.pdf#page=1">fewtext · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="fewshot_recall.png"><img src="fewshot_recall.png" alt="少样本文本标签的组内 Recall@k" width="100%"></a><br><strong>少样本文本标签的组内 Recall@k</strong><br><code>fewshot_recall</code><br><sub><a href="https://aclanthology.org/D18-1352.pdf#page=8">fewtext · Fig. 3</a></sub></td>
</tr>
</table>

</details>

<details>
<summary><strong>Generative evaluation / 长尾生成与评估 (5)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="fid_gain.png"><img src="fid_gain.png" alt="逐类 FID 的带符号改善" width="100%"></a><br><strong>逐类 FID 的带符号改善</strong><br><code>fid_gain</code><br><sub><a href="https://arxiv.org/pdf/2305.00562v2#page=6">cbdm · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="diffusion_weight.png"><img src="diffusion_weight.png" alt="正则化权重的 FID 与 IS" width="100%"></a><br><strong>正则化权重的 FID 与 IS</strong><br><code>diffusion_weight</code><br><sub><a href="https://arxiv.org/pdf/2305.00562v2#page=8">cbdm · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="guidance_curve.png"><img src="guidance_curve.png" alt="引导强度的 FID 与 IS 双曲线" width="100%"></a><br><strong>引导强度的 FID 与 IS 双曲线</strong><br><code>guidance_curve</code><br><sub><a href="https://arxiv.org/pdf/2305.00562v2#page=8">cbdm · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="fid_by_class.png"><img src="fid_by_class.png" alt="固定平衡参考集的逐类 FID" width="100%"></a><br><strong>固定平衡参考集的逐类 FID</strong><br><code>fid_by_class</code><br><sub><a href="https://arxiv.org/pdf/2506.15933v2#page=9">coral · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="fid_progress.png"><img src="fid_progress.png" alt="少样本生成质量随训练进度变化" width="100%"></a><br><strong>少样本生成质量随训练进度变化</strong><br><code>fid_progress</code><br><sub><a href="https://arxiv.org/pdf/2402.17065v2#page=4">tailgan · Fig. 2（上方曲线）</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Subpopulation shift / 子群偏移 (3)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="shift_profile.png"><img src="shift_profile.png" alt="四类子群偏移诊断点阵" width="100%"></a><br><strong>四类子群偏移诊断点阵</strong><br><code>shift_profile</code><br><sub><a href="https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5">subpop · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="worst_gain.png"><img src="worst_gain.png" alt="各类偏移下相对 ERM 的得分变化" width="100%"></a><br><strong>各类偏移下相对 ERM 的得分变化</strong><br><code>worst_gain</code><br><sub><a href="https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5">subpop · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="stage_balance.png"><img src="stage_balance.png" alt="表征与分类头均衡策略的四组热图" width="100%"></a><br><strong>表征与分类头均衡策略的四组热图</strong><br><code>stage_balance</code><br><sub><a href="https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6">subpop · Fig. 3</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Detection and segmentation / 检测与分割 (43)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="voxel_budget.png"><img src="voxel_budget.png" alt="训练量下降时的分割过拟合" width="100%"></a><br><strong>训练量下降时的分割过拟合</strong><br><code>voxel_budget</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=4">voxelbias · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="voxel_shift.png"><img src="voxel_shift.png" alt="二分类前景和背景的 logit 位移" width="100%"></a><br><strong>二分类前景和背景的 logit 位移</strong><br><code>voxel_shift</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=5">voxelbias · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="organ_shift.png"><img src="organ_shift.png" alt="三类体素的联合 logit 位移" width="100%"></a><br><strong>三类体素的联合 logit 位移</strong><br><code>organ_shift</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=5">voxelbias · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="lesion_shift.png"><img src="lesion_shift.png" alt="四档训练量的病灶激活" width="100%"></a><br><strong>四档训练量的病灶激活</strong><br><code>lesion_shift</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=6">voxelbias · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="voxel_methods.png"><img src="voxel_methods.png" alt="不同正则化下的双类激活网格" width="100%"></a><br><strong>不同正则化下的双类激活网格</strong><br><code>voxel_methods</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=11">voxelbias · Fig. 7</a></sub></td>
<td width="50%" align="center" valign="top"><a href="organ_methods.png"><img src="organ_methods.png" alt="固定训练量的多类激活对照" width="100%"></a><br><strong>固定训练量的多类激活对照</strong><br><code>organ_methods</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=11">voxelbias · Fig. 8</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="voxel_delta.png"><img src="voxel_delta.png" alt="只给类均值偏移时的训练量比较" width="100%"></a><br><strong>只给类均值偏移时的训练量比较</strong><br><code>voxel_delta</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=5">voxelbias · Fig. 3</a> · <a href="https://arxiv.org/pdf/2102.10365#page=5">voxelbias · Fig. 4</a> · <a href="https://arxiv.org/pdf/2102.10365#page=6">voxelbias · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="voxel_focal.png"><img src="voxel_focal.png" alt="焦点交叉熵与 DSC 的真类分量" width="100%"></a><br><strong>焦点交叉熵与 DSC 的真类分量</strong><br><code>voxel_focal</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=14">voxelbias · Fig. 9</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="voxel_intensity.png"><img src="voxel_intensity.png" alt="各通道的条件强度直方图" width="100%"></a><br><strong>各通道的条件强度直方图</strong><br><code>voxel_intensity</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=16">voxelbias · Fig. 10</a></sub></td>
<td width="50%" align="center" valign="top"><a href="voxel_counts.png"><img src="voxel_counts.png" alt="极端前景稀疏的像素计数" width="100%"></a><br><strong>极端前景稀疏的像素计数</strong><br><code>voxel_counts</code><br><sub><a href="https://arxiv.org/pdf/2102.10365#page=16">voxelbias · Fig. 11</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="region_radar.png"><img src="region_radar.png" alt="按任务独立刻度的分割雷达图" width="100%"></a><br><strong>按任务独立刻度的分割雷达图</strong><br><code>region_radar</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=3">regionsize · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="region_penalties.png"><img src="region_penalties.png" alt="区域大小的四种偏置曲线" width="100%"></a><br><strong>区域大小的四种偏置曲线</strong><br><code>region_penalties</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=10">regionsize · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="region_lambda.png"><img src="region_lambda.png" alt="分割复合损失的权重敏感性" width="100%"></a><br><strong>分割复合损失的权重敏感性</strong><br><code>region_lambda</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=15">regionsize · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="dsc_violin.png"><img src="dsc_violin.png" alt="配对病例的分割分数小提琴图" width="100%"></a><br><strong>配对病例的分割分数小提琴图</strong><br><code>dsc_violin</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=16">regionsize · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mask_overlay.png"><img src="mask_overlay.png" alt="同一图像的分割轮廓与区域对照" width="100%"></a><br><strong>同一图像的分割轮廓与区域对照</strong><br><code>mask_overlay</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=17">regionsize · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="region_temperature.png"><img src="region_temperature.png" alt="前景概率的温度锐化" width="100%"></a><br><strong>前景概率的温度锐化</strong><br><code>region_temperature</code><br><sub><a href="https://arxiv.org/pdf/2104.08717#page=29">regionsize · Fig. C.6</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mask_hits.png"><img src="mask_hits.png" alt="掩膜重叠与小目标漏检" width="100%"></a><br><strong>掩膜重叠与小目标漏检</strong><br><code>mask_hits</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5">pitfalls · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mask_edges.png"><img src="mask_edges.png" alt="相同 Dice 下的边界差异" width="100%"></a><br><strong>相同 Dice 下的边界差异</strong><br><code>mask_edges</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=6">pitfalls · Fig. 4(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mask_size.png"><img src="mask_size.png" alt="单像素改变的尺度效应" width="100%"></a><br><strong>单像素改变的尺度效应</strong><br><code>mask_size</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=14">pitfalls · Extended Data Fig. 1(a)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mask_artifact.png"><img src="mask_artifact.png" alt="离群标注与边界距离" width="100%"></a><br><strong>离群标注与边界距离</strong><br><code>mask_artifact</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7">pitfalls · Fig. 5(c)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="empty_cases.png"><img src="empty_cases.png" alt="空参考或空预测的八种匹配情形" width="100%"></a><br><strong>空参考或空预测的八种匹配情形</strong><br><code>empty_cases</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=15">pitfalls · Extended Data Fig. 2(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ap_ties.png"><img src="ap_ties.png" alt="同分检测对平均精度的影响" width="100%"></a><br><strong>同分检测对平均精度的影响</strong><br><code>ap_ties</code><br><sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">pitfalls · Fig. 6(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="object_centers.png"><img src="object_centers.png" alt="归一化实例中心密度" width="100%"></a><br><strong>归一化实例中心密度</strong><br><code>object_centers</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=6">lvis · Fig. 5</a></sub></td>
<td width="50%" align="center" valign="top"><a href="image_cardinality.png"><img src="image_cardinality.png" alt="单图标注类别数分布" width="100%"></a><br><strong>单图标注类别数分布</strong><br><code>image_cardinality</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=7">lvis · Fig. 6(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="instance_ranks.png"><img src="instance_ranks.png" alt="按实例数排序的共享类别长尾" width="100%"></a><br><strong>按实例数排序的共享类别长尾</strong><br><code>instance_ranks</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=7">lvis · Fig. 6(b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="mask_scale.png"><img src="mask_scale.png" alt="实例掩膜相对尺度分布" width="100%"></a><br><strong>实例掩膜相对尺度分布</strong><br><code>mask_scale</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=7">lvis · Fig. 6(c)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mask_agreement.png"><img src="mask_agreement.png" alt="重复标注的匹配质量和识别一致性" width="100%"></a><br><strong>重复标注的匹配质量和识别一致性</strong><br><code>mask_agreement</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=7">lvis · Fig. 7(a,b)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="category_growth.png"><img src="category_growth.png" alt="标注规模与动态类别发现" width="100%"></a><br><strong>标注规模与动态类别发现</strong><br><code>category_growth</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=8">lvis · Fig. 9</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="subset_mix.png"><img src="subset_mix.png" alt="固定训练频次下的子集类别构成" width="100%"></a><br><strong>固定训练频次下的子集类别构成</strong><br><code>subset_mix</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=11">lvis · Appendix Fig. 12</a></sub></td>
<td width="50%" align="center" valign="top"><a href="evaluation_caps.png"><img src="evaluation_caps.png" alt="正负评估图像上限与掩膜 AP 波动" width="100%"></a><br><strong>正负评估图像上限与掩膜 AP 波动</strong><br><code>evaluation_caps</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=8">lvis · Fig. 8(a,b)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="mask_budget.png"><img src="mask_budget.png" alt="训练图像预算与检测器性能" width="100%"></a><br><strong>训练图像预算与检测器性能</strong><br><code>mask_budget</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=8">lvis · Fig. 8(c)</a></sub></td>
<td width="50%" align="center" valign="top"><a href="ap_subset.png"><img src="ap_subset.png" alt="极低正例率下评估规模与 AP 偏差" width="100%"></a><br><strong>极低正例率下评估规模与 AP 偏差</strong><br><code>ap_subset</code><br><sub><a href="https://arxiv.org/pdf/1908.03195#page=12">lvis · Appendix Fig. 13(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="image_tail.png"><img src="image_tail.png" alt="按正图数划分的头尾边界" width="100%"></a><br><strong>按正图数划分的头尾边界</strong><br><code>image_tail</code><br><sub><a href="https://arxiv.org/pdf/2104.00885#page=1">acsl · Fig. 1</a></sub></td>
<td width="50%" align="center" valign="top"><a href="instance_thresholds.png"><img src="instance_thresholds.png" alt="不同词表的实例长尾和阈值" width="100%"></a><br><strong>不同词表的实例长尾和阈值</strong><br><code>instance_thresholds</code><br><sub><a href="https://arxiv.org/pdf/2104.00885#page=4">acsl · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="ap_windows.png"><img src="ap_windows.png" alt="头中尾类别窗口的逐类 AP" width="100%"></a><br><strong>头中尾类别窗口的逐类 AP</strong><br><code>ap_windows</code><br><sub><a href="https://arxiv.org/pdf/2104.00885#page=6">acsl · Fig. 4</a></sub></td>
<td width="50%" align="center" valign="top"><a href="weight_gradients.png"><img src="weight_gradients.png" alt="末层权重的正负梯度范数" width="100%"></a><br><strong>末层权重的正负梯度范数</strong><br><code>weight_gradients</code><br><sub><a href="https://arxiv.org/pdf/2003.05176#page=1">eql_v1 · Fig. 1</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="positive_proposals.png"><img src="positive_proposals.png" alt="正提议的真类预测概率" width="100%"></a><br><strong>正提议的真类预测概率</strong><br><code>positive_proposals</code><br><sub><a href="https://arxiv.org/pdf/2003.05176#page=2">eql_v1 · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="logit_balance.png"><img src="logit_balance.png" alt="全训练期正负 logit 梯度比" width="100%"></a><br><strong>全训练期正负 logit 梯度比</strong><br><code>logit_balance</code><br><sub><a href="https://arxiv.org/pdf/2008.10032#page=9">seesaw · Appendix Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pixel_tail.png"><img src="pixel_tail.png" alt="像素频次与选定尾类 IoU" width="100%"></a><br><strong>像素频次与选定尾类 IoU</strong><br><code>pixel_tail</code><br><sub><a href="https://arxiv.org/pdf/2306.02061#page=7">blv · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="validation_dice.png"><img src="validation_dice.png" alt="区域与边界损失的验证 Dice 轨迹" width="100%"></a><br><strong>区域与边界损失的验证 Dice 轨迹</strong><br><code>validation_dice</code><br><sub><a href="https://arxiv.org/pdf/1812.07032#page=13">bound_med · Fig. 3</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="dice_schedule.png"><img src="dice_schedule.png" alt="边界损失权重策略的训练与验证 Dice" width="100%"></a><br><strong>边界损失权重策略的训练与验证 Dice</strong><br><code>dice_schedule</code><br><sub><a href="https://arxiv.org/pdf/1812.07032#page=18">bound_med · Fig. 7</a></sub></td>
<td width="50%" align="center" valign="top"><a href="gradient_ratio.png"><img src="gradient_ratio.png" alt="长尾检测正负梯度累积比" width="100%"></a><br><strong>长尾检测正负梯度累积比</strong><br><code>gradient_ratio</code><br><sub><a href="https://arxiv.org/pdf/2012.08548#page=7">eql · Fig. 2</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="segmentation.png"><img src="segmentation.png" alt="语义分割 mIoU 与损失轨迹" width="100%"></a><br><strong>语义分割 mIoU 与损失轨迹</strong><br><code>segmentation</code><br><sub><a href="https://arxiv.org/pdf/2112.11554#page=8">segcal · Fig. 2</a></sub></td>
<td width="50%"></td>
</tr>
</table>

</details>

<details>
<summary><strong>Time-series anomalies / 时序异常 (16)</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top"><a href="range_scores.png"><img src="range_scores.png" alt="事件和逐点指标对比" width="100%"></a><br><strong>事件和逐点指标对比</strong><br><code>range_scores</code><br><sub><a href="https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf#page=6">tatrange · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="pa_trace.png"><img src="pa_trace.png" alt="点调整前的分数与调整后的预测" width="100%"></a><br><strong>点调整前的分数与调整后的预测</strong><br><code>pa_trace</code><br><sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=1">rigor · Fig. 1(a)</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="pa_sweep.png"><img src="pa_sweep.png" alt="覆盖率阈值与点调整 F1" width="100%"></a><br><strong>覆盖率阈值与点调整 F1</strong><br><code>pa_sweep</code><br><sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7">rigor · Fig. 6</a></sub></td>
<td width="50%" align="center" valign="top"><a href="pa_correlation.png"><img src="pa_correlation.png" alt="两种 F1 的方法间相关性" width="100%"></a><br><strong>两种 F1 的方法间相关性</strong><br><code>pa_correlation</code><br><sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=6">rigor · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="uniform_pa.png"><img src="uniform_pa.png" alt="随机得分和异常段长度的影响" width="100%"></a><br><strong>随机得分和异常段长度的影响</strong><br><code>uniform_pa</code><br><sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=3">rigor · Fig. 2</a></sub></td>
<td width="50%" align="center" valign="top"><a href="window_fone.png"><img src="window_fone.png" alt="输入窗口长度与逐点 F1" width="100%"></a><br><strong>输入窗口长度与逐点 F1</strong><br><code>window_fone</code><br><sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7">rigor · Fig. 5</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="event_timeline.png"><img src="event_timeline.png" alt="异常事件全程与局部放大" width="100%"></a><br><strong>异常事件全程与局部放大</strong><br><code>event_timeline</code><br><sub><a href="https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=6">affiliation · Fig. 3</a></sub></td>
<td width="50%" align="center" valign="top"><a href="zone_scores.png"><img src="zone_scores.png" alt="事件占比与单点告警位置" width="100%"></a><br><strong>事件占比与单点告警位置</strong><br><code>zone_scores</code><br><sub><a href="https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=9">affiliation · Fig. 4</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="series_examples.png"><img src="series_examples.png" alt="单通道异常片段矩阵" width="100%"></a><br><strong>单通道异常片段矩阵</strong><br><code>series_examples</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=19">tsbad · Appendix Fig. 9</a></sub></td>
<td width="50%" align="center" valign="top"><a href="series_leaders.png"><img src="series_leaders.png" alt="按平均得分选出的序列检测方法" width="100%"></a><br><strong>按平均得分选出的序列检测方法</strong><br><code>series_leaders</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=9">tsbad · Fig. 7</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="series_ranks.png"><img src="series_ranks.png" alt="平均秩与分数分布的双基准对照" width="100%"></a><br><strong>平均秩与分数分布的双基准对照</strong><br><code>series_ranks</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26">tsbad · Appendix Fig. 11</a></sub></td>
<td width="50%" align="center" valign="top"><a href="series_groups.png"><img src="series_groups.png" alt="不同异常类型下的排名与分布" width="100%"></a><br><strong>不同异常类型下的排名与分布</strong><br><code>series_groups</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=29">tsbad · Appendix Fig. 12</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="anomaly_ratio.png"><img src="anomaly_ratio.png" alt="异常点比例与检测得分相关性" width="100%"></a><br><strong>异常点比例与检测得分相关性</strong><br><code>anomaly_ratio</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=30">tsbad · Appendix Figs. 13–14</a></sub></td>
<td width="50%" align="center" valign="top"><a href="vus_pair.png"><img src="vus_pair.png" alt="同一批序列的两种 VUS-PR 得分" width="100%"></a><br><strong>同一批序列的两种 VUS-PR 得分</strong><br><code>vus_pair</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=31">tsbad · Appendix Fig. 16</a></sub></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="series_runtime.png"><img src="series_runtime.png" alt="单变量与多变量序列的平均耗时" width="100%"></a><br><strong>单变量与多变量序列的平均耗时</strong><br><code>series_runtime</code><br><sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=31">tsbad · Appendix Fig. 17</a></sub></td>
<td width="50%" align="center" valign="top"><a href="rank_entropy.png"><img src="rank_entropy.png" alt="评价指标间的秩与秩熵" width="100%"></a><br><strong>评价指标间的秩与秩熵</strong><br><code>rank_entropy</code><br><sub><a href="https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf#page=12">vus · Fig. 11</a></sub></td>
</tr>
</table>

</details>
