# 从实验问题选图

235 种画法，27 个可交叉筛选的方向，97 篇公开来源。本地稿不计入公开论文。研讨会、改编和原图对照分别标注。公开来源包括通用统计方法论文。

先按问题找模板，再在技能根目录运行 `python scripts/gallery.py --describe 图型` 查看版本、计算、近似和限制。用 `python scripts/gallery.py out/sample --only 图型` 查看模拟 CSV 和绘图示例。方括号表示可选字段。页码按核对的 PDF 版本从 1 起计，链接可能指向出版页。不同协议不能直接比较。

[字段与统计口径](guide.md) · [样式与配色](styling.md) · [完整图源记录](atlas.json)

## 研究方向

用 `--list --domain 方向名` 精确筛选；同一图可以属于多个方向。按文献查图见下方[论文索引](#论文索引)。

- **不平衡回归**：`label_error`、`target_surface`、`feature_cosine`、`dir_zero_gain`、`rank_zero_gain`、`rank_matrices`
- **主动学习与标注预算**：`fal_selectors`、`fal_groups`、`fal_clients`、`fal_benchmark`、`fal_optimizer`、`fal_population`、`category_growth`、`query_accuracy`、`query_yield`、`query_noise`、`query_tail`
- **代价敏感与阈值**：`grade_cost`、`range_scores`、`pa_sweep`、`uniform_pa`、`paired_roc_pr`、`cost_curve`、`pr_gain`、`am_risk`、`metric_paths`、`roc_envelope`、`sampling_cost`、`cost_interval`、`cost_difference`、`pr`、`roc`、`confusion`
- **医学图像不平衡**：`voxel_budget`、`voxel_shift`、`organ_shift`、`lesion_shift`、`voxel_methods`、`organ_methods`、`voxel_delta`、`voxel_focal`、`voxel_intensity`、`voxel_counts`、`region_radar`、`region_penalties`、`region_lambda`、`dsc_violin`、`mask_overlay`、`region_temperature`、`mask_hits`、`mask_edges`、`mask_size`、`mask_artifact`、`rare_matrix`、`ece_size`、`patient_means`、`patient_dots`、`empty_cases`、`ap_ties`、`grade_cost`、`validation_dice`、`dice_schedule`
- **半监督与伪标签**：`node_counts`、`soft_pseudo`、`anomaly_labels`、`pu_risk`、`ssl_grid`、`prior_path`、`ssl_test`、`topology_sweep`、`pu_f1`、`pu_meta_f1`、`confusion`
- **图学习**：`node_counts`、`scale_auc`、`topology_sweep`、`graph_margin`
- **多标签学习**：`image_cardinality`、`label_sampling`、`text_cooccurrence`、`label_confidence`、`label_inventory`、`fewshot_recall`
- **子群不平衡**：`patient_means`、`patient_dots`、`worst_group`、`group_penalty`、`group_adjustment`、`metric_paths`、`shift_profile`、`worst_gain`、`stage_balance`
- **小析取与类内不平衡**：`rb_regions`、`rb_methods`、`rule_coverage`、`disjunct_bins`、`error_concentration`
- **开放集与异常检测**：`range_scores`、`pa_trace`、`pa_sweep`、`pa_correlation`、`uniform_pa`、`window_fone`、`event_timeline`、`zone_scores`、`series_examples`、`series_leaders`、`series_ranks`、`series_groups`、`anomaly_ratio`、`vus_pair`、`series_runtime`、`rank_entropy`、`open_gain`、`anomaly_labels`、`ood_errors`、`ood_adapt`
- **推荐与曝光偏差**：`popularity`、`item_drift`、`recommendation_rate`、`item_overlap`
- **数据流与概念漂移**：`online_recall`、`stream_gmean`、`item_drift`、`decayed_gmean`
- **文本分类**：`emco_gamma`、`text_cooccurrence`、`label_inventory`、`fewshot_recall`
- **时序异常检测**：`range_scores`、`pa_trace`、`pa_sweep`、`pa_correlation`、`uniform_pa`、`window_fone`、`event_timeline`、`zone_scores`、`series_examples`、`series_leaders`、`series_ranks`、`series_groups`、`anomaly_ratio`、`vus_pair`、`series_runtime`、`rank_entropy`
- **标签分布偏移**：`grab_matrix`、`fal_clients`、`object_centers`、`subset_mix`、`pixel_tail`、`class_mass`、`label_shift`、`ssl_grid`、`prior_path`、`ssl_test`、`ood_adapt`、`client_counts`、`budget_prior`、`roc_envelope`、`sampling_cost`、`shift_profile`、`worst_gain`
- **标签噪声与稳健性**：`mc_comparison`、`mc_noise`、`mc_noisy_counts`、`mc_affected`、`climb_robust`、`mask_agreement`、`difficulty`、`noise_auc`、`noise_kde`、`majority_error`、`rule_coverage`、`query_noise`、`minority_types`、`type_ranks`
- **检测与语义分割**：`voxel_budget`、`voxel_shift`、`organ_shift`、`lesion_shift`、`voxel_methods`、`organ_methods`、`voxel_delta`、`voxel_focal`、`voxel_intensity`、`voxel_counts`、`region_radar`、`region_penalties`、`region_lambda`、`dsc_violin`、`mask_overlay`、`region_temperature`、`mask_hits`、`mask_edges`、`mask_size`、`mask_artifact`、`empty_cases`、`ap_ties`、`object_centers`、`image_cardinality`、`instance_ranks`、`mask_scale`、`mask_agreement`、`category_growth`、`subset_mix`、`evaluation_caps`、`mask_budget`、`ap_subset`、`image_tail`、`instance_thresholds`、`ap_windows`、`weight_gradients`、`positive_proposals`、`logit_balance`、`pixel_tail`、`validation_dice`、`dice_schedule`、`loss_cdf`、`gradient_ratio`、`segmentation`
- **概率校准与错误诊断**：`voxel_shift`、`region_temperature`、`rare_matrix`、`ece_size`、`empty_cases`、`ap_ties`、`pa_trace`、`event_timeline`、`zone_scores`、`series_examples`、`anomaly_ratio`、`evaluation_caps`、`ap_subset`、`positive_proposals`、`reliability`、`paired_roc_pr`、`class_confusion`、`pr_gain`、`class_mass`、`smote_recall`、`ssl_test`、`error_concentration`、`metric_paths`、`decayed_gmean`、`cost_interval`、`cost_difference`、`confusion`、`calibration`
- **正例与未标注学习**：`pu_risk`、`pu_f1`、`pu_meta_f1`
- **类增量学习**：`incremental`、`replay_gradients`、`exemplar_sweep`、`lws_weights`、`task_gradients`
- **联邦学习**：`grab_trace`、`grab_matrix`、`grab_clients`、`grab_prior`、`grab_scope`、`grab_class`、`grab_suffix`、`grab_target`、`grab_pid`、`grab_sweep`、`fal_selectors`、`fal_groups`、`fal_clients`、`fal_benchmark`、`fal_optimizer`、`fal_population`、`federated_mix`、`client_counts`、`aggregate_accuracy`
- **训练与计算预算**：`fal_optimizer`、`fal_population`、`voxel_budget`、`region_lambda`、`climb_fone_time`、`climb_bac_time`、`window_fone`、`series_runtime`、`mask_budget`、`cost_tradeoff`、`climb_runtime`、`phase_error`、`smote_tree`、`mesa_budget`、`group_penalty`、`group_adjustment`、`pu_f1`、`query_accuracy`、`query_yield`、`overlap_auc`、`diffusion_weight`、`guidance_curve`、`fid_progress`、`rbu_sweep`、`budget_prior`、`exemplar_sweep`、`learning`、`budget`
- **跨数据集统计**：`fal_benchmark`、`region_radar`、`dsc_violin`、`mc_clean_counts`、`mc_noisy_counts`、`simple_fone`、`simple_mcc`、`simple_sweep`、`climb_inventory`、`climb_robust`、`rb_radar`、`rb_energy`、`pa_correlation`、`series_leaders`、`series_ranks`、`series_groups`、`vus_pair`、`rank_entropy`、`pblo_significance`、`chre_box`、`pairwise`、`win_matrix`、`win_stack`、`posthoc_pair`、`nb_outcomes`、`type_ranks`、`ablation`、`rankmap`、`cd`、`holm`
- **采样与类重叠**：`voxel_intensity`、`mc_orbits`、`mc_binary`、`mc_decomposition`、`mc_comparison`、`mc_clean_counts`、`mc_noise`、`mc_noisy_counts`、`simple_shapes`、`simple_fone`、`simple_mcc`、`simple_sweep`、`phoneme_diversity`、`absolute_distance`、`rb_radar`、`rb_energy`、`rb_spheres`、`rb_regions`、`rb_methods`、`pblo_density`、`pblo_marginal`、`pblo_sensitivity`、`rbu_field`、`difficulty`、`chre_samples`、`diversity`、`minority_field`、`smote_tree`、`smote_recall`、`sampler_panels`、`am_risk`、`hardness_bins`、`overlap_auc`、`minority_types`、`rbu_sweep`、`nb_outcomes`、`type_ranks`、`budget_prior`、`sampling_cost`、`stage_balance`、`samples`、`boundary`、`marginal`、`overlap`、`sensitivity`
- **长尾多分类**：`grab_trace`、`grab_matrix`、`grab_clients`、`grab_prior`、`grab_scope`、`grab_class`、`grab_suffix`、`grab_target`、`grab_pid`、`grab_sweep`、`fal_groups`、`organ_shift`、`voxel_counts`、`mc_decomposition`、`mc_affected`、`climb_inventory`、`instance_ranks`、`image_tail`、`instance_thresholds`、`ap_windows`、`weight_gradients`、`logit_balance`、`effective_n`、`phase_error`、`weight_norm`、`class_confusion`、`lt_grid`、`lt_average`、`expert_usage`、`class_mass`、`class_accuracy`、`incremental`、`head_sampler`、`graph_margin`、`ood_errors`、`ood_adapt`、`aggregate_accuracy`、`query_tail`、`replay_gradients`、`fid_gain`、`fid_by_class`、`exemplar_sweep`、`lws_weights`、`tail`、`shot`
- **长尾生成模型**：`generated_mix`、`diffusion_field`、`fid_gain`、`diffusion_weight`、`guidance_curve`、`fid_by_class`、`fid_progress`
- **集成与专家模型**：`climb_robust`、`climb_fone_time`、`climb_bac_time`、`pairwise`、`cost_tradeoff`、`win_matrix`、`climb_runtime`、`expert_usage`、`win_stack`、`kappa_plane`、`mesa_budget`、`hardness_bins`、`overlap_auc`、`budget`

## 论文索引

例如 `python scripts/gallery.py --list --paper smote --mode source` 仅列 SMOTE 的正式论文对照。省略 `--mode` 也会列出明确引用该论文的通用改编。年份按所列出版版本记录。

| 编号 | 论文与版本 | 直接对照 | 通用改编 |
|---|---|---|---|
| `acsl` | [Adaptive Class Suppression Loss for Long-Tail Object Detection](https://arxiv.org/pdf/2104.00885) · [作者代码与结果](https://github.com/CASIA-IVA-Lab/ACSL/blob/dd84144a7200f2d755e506d45ee53901f471baa7/tools/eval_lvis_per_class.py)<br>Wang et al. · CVPR 2021 | `image_tail`、`instance_thresholds`、`ap_windows` | 无 |
| `active25` | [Improved Algorithm for Deep Active Learning under Imbalance via Optimal Separation](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nuggehalli25a/nuggehalli25a.pdf)<br>Nuggehalli et al. · ICML 2025 | `query_noise`、`query_tail` | 无 |
| `adapt` | [Class-Imbalanced Semi-Supervised Learning with Adaptive Thresholding](https://proceedings.mlr.press/v162/guo22e/guo22e.pdf)<br>Guo et al. · ICML 2022 | `ssl_grid` | `confusion` |
| `adbench` | [ADBench: Anomaly Detection Benchmark](https://proceedings.neurips.cc/paper_files/paper/2022/file/cf93972b116ca5268827d575f2cc226b-Paper-Datasets_and_Benchmarks.pdf)<br>Han et al. · NeurIPS · Datasets and Benchmarks 2022 | `anomaly_labels` | 无 |
| `adg` | [Absent Data Generating Classifier for Imbalanced Class Sizes](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf)<br>Pourhabib et al. · JMLR 2015 | `sampler_panels` | `samples`、`marginal`、`rankmap`、`roc` |
| `affiliation` | [Local Evaluation of Time Series Anomaly Detection Algorithms](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf) · [作者代码与结果](https://github.com/ahstat/affiliation-metrics-py/tree/8d8449858096bbade6a6e70848d05c9cc9b846fe/data)<br>Huet et al. · KDD 2022 | `event_timeline`、`zone_scores` | 无 |
| `anchor` | [Potential Anchoring for imbalanced data classification](https://arxiv.org/pdf/2104.08548)<br>Koziarski · Pattern Recognition 2021 | `difficulty` | 无 |
| `asl` | [Asymmetric Loss for Multi-Label Classification](https://arxiv.org/pdf/2009.14119)<br>Ridnik et al. · ICCV 2021 | `label_confidence` | 无 |
| `aurocn` | [A Closer Look at AUROC and AUPRC under Class Imbalance](https://proceedings.neurips.cc/paper_files/paper/2024/file/4df3510ad02a86d69dc32388d91606f8-Paper-Conference.pdf)<br>McDermott et al. · NeurIPS 2024 | `metric_paths` | 无 |
| `balne` | [Balanced Meta-Softmax for Long-Tailed Visual Recognition](https://proceedings.neurips.cc/paper_files/paper/2020/file/2ba61cc3a8f44143e1f2f13b2b729ab3-Paper.pdf)<br>Ren et al. · NeurIPS 2020 | `class_mass` | 无 |
| `bbse` | [Detecting and Correcting for Label Shift with Black Box Predictors](https://proceedings.mlr.press/v80/lipton18a/lipton18a.pdf)<br>Lipton et al. · ICML 2018 | `label_shift` | 无 |
| `bcl` | [Balanced Contrastive Learning for Long-Tailed Visual Recognition](https://arxiv.org/pdf/2207.09052)<br>Zhu et al. · CVPR 2022 | `class_confusion` | 无 |
| `blv` | [Balancing Logit Variation for Long-tailed Semantic Segmentation](https://arxiv.org/pdf/2306.02061) · [作者代码与结果](https://github.com/grantword8/BLV/blob/e08cc6cbfe158fedbfaecc82196a8c2ff5725b70/fully_sup/configs/pspnet/pspnet_r50-d8_512x1024_40k_cityscapes_blv.py)<br>Wang et al. · CVPR 2023 | `pixel_tail` | 无 |
| `bmse` | [Balanced MSE for Imbalanced Visual Regression](https://arxiv.org/pdf/2203.16427)<br>Ren et al. · CVPR 2022 | `target_surface` | 无 |
| `bound_med` | [Boundary loss for highly unbalanced segmentation](https://arxiv.org/pdf/1812.07032) · [作者代码与结果](https://github.com/LIVIAETS/boundary-loss/blob/171c32d88a4ce59af8be46fb88b96d3637b9515b/plot.py)<br>Kervadec et al. · Medical Image Analysis 2021 | `validation_dice`、`dice_schedule` | 无 |
| `cal` | [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf)<br>Guo et al. · ICML 2017 | `reliability` | `calibration` |
| `cb` | [Class-Balanced Loss Based on Effective Number of Samples](https://arxiv.org/pdf/1901.05555)<br>Cui et al. · CVPR 2019 | `effective_n` | `sensitivity`、`learning` |
| `cbdm` | [Class-Balancing Diffusion Models](https://arxiv.org/pdf/2305.00562v2)<br>Qin et al. · CVPR 2023 | `fid_gain`、`diffusion_weight`、`guidance_curve` | 无 |
| `cbgan` | [Class Balancing GAN with a Classifier in the Loop](https://proceedings.mlr.press/v161/rangwani21a/rangwani21a.pdf)<br>Rangwani et al. · UAI 2021 | `generated_mix` | 无 |
| `chre` | [Contribution-based imbalanced hybrid resampling ensemble](https://doi.org/10.1016/j.patcog.2025.111553)<br>Zhao et al. · Pattern Recognition 2025 | `chre_samples`、`chre_box`、`noise_auc`、`noise_kde` | 无 |
| `cilhe` | [Gradient Reweighting: Towards Imbalanced Class-Incremental Learning](https://arxiv.org/pdf/2402.18528)<br>He & Zhu · CVPR 2024 | `replay_gradients` | 无 |
| `climb` | [CLIMB: Class-imbalanced Learning Benchmark on Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf) · [作者代码与结果](https://github.com/ZhiningLiu1998/imbalanced-ensemble/blob/58faeb44ece1a791120f288de3b51a186204905b/imbens/datasets/_openml_datainfo.csv)<br>Liu et al. · NeurIPS · Datasets and Benchmarks 2025 | `climb_inventory`、`climb_robust`、`climb_fone_time`、`climb_bac_time`、`win_matrix`、`climb_runtime` | 无 |
| `coral` | [CORAL: Disentangling Latent Representations in Long-Tailed Diffusion](https://arxiv.org/pdf/2506.15933v2)<br>Rodriguez et al. · NeurIPS 2025 | `fid_by_class` | 无 |
| `cost` | [Training Cost-Sensitive Neural Networks with Methods Addressing the Class Imbalance Problem](https://www.lamda.nju.edu.cn/publication/tkde06.pdf)<br>Zhou & Liu · IEEE TKDE 2006 | `cost_curve` | 无 |
| `darp` | [Distribution Aligning Refinery of Pseudo-label for Imbalanced Semi-supervised Learning](https://proceedings.neurips.cc/paper_files/paper/2020/file/a7968b4339a1b85b7dbdb362dc44f9c4-Paper.pdf)<br>Kim et al. · NeurIPS 2020 | `soft_pseudo` | 无 |
| `dbl` | [Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets](https://arxiv.org/pdf/2007.09654)<br>Wu et al. · ECCV 2020 | `label_sampling` | 无 |
| `dec` | [Decoupling Representation and Classifier for Long-Tailed Recognition](https://arxiv.org/pdf/1910.09217)<br>Kang et al. · ICLR 2020 | `head_sampler` | `tail`、`shot` |
| `dem` | [Statistical Comparisons of Classifiers over Multiple Data Sets](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)<br>Demšar · JMLR 2006 | `posthoc_pair` | `rankmap`、`cd`、`holm` |
| `dice` | [Disentangling User Interest and Conformity for Recommendation with Causal Embedding](https://fi.ee.tsinghua.edu.cn/~gaochen/papers/WWW2021-DICE.pdf)<br>Zheng et al. · WWW 2021 | `item_overlap` | 无 |
| `dir` | [Delving into Deep Imbalanced Regression](https://proceedings.mlr.press/v139/yang21m/yang21m.pdf)<br>Yang et al. · ICML 2021 | `label_error`、`feature_cosine`、`dir_zero_gain` | 无 |
| `disj` | [Pure prototype-based evolutionary imbalanced oversampling for small disjuncts](https://doi.org/10.1016/j.neucom.2026.133891)<br>Zhao et al. · Neurocomputing 2026 | `win_stack`、`kappa_plane` | 无 |
| `drift` | [A Systematic Study of Online Class Imbalance Learning With Concept Drift](https://pure-oai.bham.ac.uk/ws/files/58275152/Wang_et_al_2018_A_systematic_study_of_online_class_imbalance_IEEE_Transactions_on_Neural_Networks_and_Learning_Systems.pdf)<br>Wang et al. · IEEE TNNLS 2018 | `decayed_gmean` | 无 |
| `emc` | [Extrapolated Markov Chain Oversampling Method for Imbalanced Text Classification](https://jmlr.org/papers/volume27/24-0428/24-0428.pdf)<br>Avela & Ilmonen · JMLR 2026 | `emco_gamma` | `sensitivity` |
| `eql` | [Equalization Loss v2: A New Gradient Balance Approach for Long-Tailed Object Detection](https://arxiv.org/pdf/2012.08548)<br>Tan et al. · CVPR 2021 | `gradient_ratio` | 无 |
| `eql_v1` | [Equalization Loss for Long-Tailed Object Recognition](https://arxiv.org/pdf/2003.05176)<br>Tan et al. · CVPR 2020 | `weight_gradients`、`positive_proposals` | 无 |
| `factive` | [Federated Active Learning Under Extreme Non-IID and Global Class Imbalance](https://arxiv.org/pdf/2603.10341) · [作者代码与结果](https://github.com/chenchenzong/FairFAL/tree/ca14e07bad60c1d1d29a5cb1d6bc8ff81269e87e)<br>Zong & Huang · CVPR 2026 | `fal_selectors`、`fal_groups`、`fal_clients`、`fal_benchmark`、`fal_optimizer`、`fal_population` | 无 |
| `fedlc` | [Federated Learning with Label Distribution Skew via Logits Calibration](https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf)<br>Zhang et al. · ICML 2022 | `client_counts`、`aggregate_accuracy` | 无 |
| `fewtext` | [Few-Shot and Zero-Shot Multi-Label Learning for Structured Label Spaces](https://aclanthology.org/D18-1352.pdf)<br>Rios & Kavuluru · EMNLP 2018 | `label_inventory`、`fewshot_recall` | 无 |
| `fgrab` | [Fed-GraB: Federated Long-tailed Learning with Self-Adjusting Gradient Balancer](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf) · [作者代码与结果](https://github.com/ZackZikaiXiao/FedGraB/tree/7394da67dc313ee2dddf82bf19ba100778709100)<br>Xiao et al. · NeurIPS 2023 | `grab_trace`、`grab_matrix`、`grab_clients`、`grab_prior`、`grab_scope`、`grab_class`、`grab_suffix`、`grab_target`、`grab_pid`、`grab_sweep` | 无 |
| `fldetaaai` | [Addressing Class Imbalance in Federated Learning](https://cdn.aaai.org/ojs/17219/17219-13-20713-1-2-20210518.pdf)<br>Wang et al. · AAAI 2021 | `federated_mix` | 无 |
| `focal` | [Focal Loss for Dense Object Detection](https://arxiv.org/pdf/1708.02002)<br>Lin et al. · ICCV 2017 | `loss_cdf` | 无 |
| `galaxy` | [GALAXY: Graph-based Active Learning at the Extreme](https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf)<br>Zhang et al. · ICML 2022 | `query_accuracy`、`query_yield` | 无 |
| `gdro` | [Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/pdf/1911.08731)<br>Sagawa et al. · ICLR 2020 | `group_penalty`、`group_adjustment` | 无 |
| `graphsmote` | [GraphSMOTE: Imbalanced Node Classification on Graphs with Graph Neural Networks](https://par.nsf.gov/servlets/purl/10249487)<br>Zhao et al. · WSDM 2021 | `scale_auc` | 无 |
| `graphsr` | [GraphSR: A Data Augmentation Algorithm for Imbalanced Node Classification](https://ojs.aaai.org/index.php/AAAI/article/download/25622/25394)<br>Zhou & Gong · AAAI 2023 | `node_counts` | 无 |
| `guocil` | [Dealing with Cross-Task Class Discrimination in Online Continual Learning](https://www.cs.uic.edu/~liub/publications/CVPR-2023-Yidou-Guo.pdf)<br>Guo et al. · CVPR 2023 | `task_gradients` | 无 |
| `imbpu` | [Positive-Unlabeled Learning from Imbalanced Data](https://www.ijcai.org/proceedings/2021/0412.pdf)<br>Su et al. · IJCAI 2021 | `pu_f1`、`pu_meta_f1` | 无 |
| `kcue` | [Knowledge Coverage-Guided Undersampling Ensemble for imbalanced classification](https://doi.org/10.1016/j.patcog.2026.115232)<br>Zhao et al. · Pattern Recognition 2027（在线 2026-10-23） | `pairwise`、`cost_tradeoff` | 无 |
| `ldam` | [Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss](https://arxiv.org/pdf/1906.07413)<br>Cao et al. · NeurIPS 2019 | `phase_error` | `tail`、`learning` |
| `logit` | [Long-Tail Learning via Logit Adjustment](https://arxiv.org/pdf/2007.07314)<br>Menon et al. · ICLR 2021 | `weight_norm` | 无 |
| `lt_ood` | [Rethinking Out-of-Distribution Detection on Imbalanced Data Distribution](https://proceedings.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf)<br>Liu et al. · NeurIPS 2024 | `ood_errors` | 无 |
| `ltcil` | [Long-Tailed Class Incremental Learning](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf)<br>Liu et al. · ECCV 2022 | `incremental`、`exemplar_sweep`、`lws_weights` | 无 |
| `ltgen` | [Principled Long-Tailed Generative Modeling via Diffusion Models](https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf)<br>Das et al. · NeurIPS 2025 | `diffusion_field` | 无 |
| `lvis` | [LVIS: A Dataset for Large Vocabulary Instance Segmentation](https://arxiv.org/pdf/1908.03195)<br>Gupta et al. · CVPR 2019 | `object_centers`、`image_cardinality`、`instance_ranks`、`mask_scale`、`mask_agreement`、`category_growth`、`subset_mix`、`evaluation_caps`、`mask_budget`、`ap_subset` | 无 |
| `mcccr` | [Combined Cleaning and Resampling Algorithm for Multi-Class Imbalanced Data with Label Noise](https://arxiv.org/pdf/2004.03406) · [作者代码与结果](https://github.com/michalkoziarski/MC-CCR/tree/94f9395ceec18738a538f21c7ecd8b120661bf4a)<br>Koziarski et al. · Knowledge-Based Systems 2020 | `mc_orbits`、`mc_binary`、`mc_decomposition`、`mc_comparison`、`mc_clean_counts`、`mc_noise`、`mc_noisy_counts`、`mc_affected` | 无 |
| `mesa` | [MESA: Boost Ensemble Imbalanced Learning with MEta-SAmpler](https://proceedings.neurips.cc/paper/2020/file/a64bd53139f71961c5c31a9af03d775e-Paper.pdf)<br>Liu et al. · NeurIPS 2020 | `mesa_budget` | `budget` |
| `mltext` | [Balancing Methods for Multi-label Text Classification with Long-Tailed Class Distribution](https://aclanthology.org/2021.emnlp-main.643.pdf)<br>Huang et al. · EMNLP 2021 | `text_cooccurrence` | 无 |
| `nnpu` | [Positive-Unlabeled Learning with Non-Negative Risk Estimator](https://proceedings.neurips.cc/paper/2017/file/7cce53cf90577442771720a370c3c723-Paper.pdf)<br>Kiryo et al. · NeurIPS 2017 | `pu_risk` | 无 |
| `noda` | [Long-Tailed Out-of-Distribution Detection via Normalized Outlier Distribution Adaptation](https://proceedings.neurips.cc/paper_files/paper/2024/file/ee657707107aa886da19ef6c4b311975-Paper-Conference.pdf)<br>Miao et al. · NeurIPS 2024 | `ood_adapt` | 无 |
| `oltr` | [Large-Scale Long-Tailed Recognition in an Open World](https://arxiv.org/pdf/1904.05160)<br>Liu et al. · CVPR 2019 | `open_gain` | 无 |
| `pblo` | PBLO · 研究者提供的实验图与绘图记录<br>PBLO · 本地研究稿 | `pblo_density`、`pblo_marginal`、`pblo_significance`、`pblo_sensitivity` | 无 |
| `pcf_nrc` | [Cost Curves: An Improved Method for Visualizing Classifier Performance](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b)<br>Drummond & Holte · Machine Learning 2006 | `roc_envelope`、`sampling_cost`、`cost_interval`、`cost_difference` | 无 |
| `pda` | [Causal Intervention for Leveraging Popularity Bias in Recommendation](https://hexiangnan.github.io/papers/sigir21-PDA.pdf)<br>Zhang et al. · SIGIR 2021 | `item_drift`、`recommendation_rate` | 无 |
| `pitfalls` | [Understanding metric-related pitfalls in image analysis validation](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf)<br>Reinke et al. · Nature Methods 2024 | `mask_hits`、`mask_edges`、`mask_size`、`mask_artifact`、`rare_matrix`、`ece_size`、`patient_means`、`patient_dots`、`empty_cases`、`ap_ties`、`grade_cost` | 无 |
| `pop` | [Connecting User and Item Perspectives in Popularity Debiasing for Collaborative Recommendation](https://arxiv.org/pdf/2006.04275)<br>Boratto et al. · Information Processing & Management 2021 | `popularity` | 无 |
| `pr` | [The Relationship Between Precision-Recall and ROC Curves](https://mark.goadrich.com/articles/davisgoadrichpr.pdf)<br>Davis & Goadrich · ICML 2006 | `paired_roc_pr` | `pr`、`roc` |
| `prg` | [Precision-Recall-Gain Curves: PR Analysis Done Right](https://proceedings.neurips.cc/paper/2015/file/33e8075e9970de0cfea955afd4644bb2-Paper.pdf)<br>Flach & Kull · NeurIPS 2015 | `pr_gain` | 无 |
| `ranksim` | [RankSim: Ranking Similarity Regularization for Deep Imbalanced Regression](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf) · [作者代码与结果](https://github.com/BorealisAI/ranksim-imbalanced-regression/tree/9e1c862906e9c4c699803e0fece8b843ba6f3bc2/imdb-wiki-dir)<br>Gong et al. · ICML 2022 | `rank_zero_gain`、`rank_matrices` | 无 |
| `rbccr` | [RB-CCR: Radial-Based Combined Cleaning and Resampling algorithm for imbalanced data classification](https://arxiv.org/pdf/2105.04009) · [作者代码与结果](https://github.com/michalkoziarski/RB-CCR/tree/198b79df02c4df1ce37ce0e2cad070a7c582990c)<br>Koziarski et al. · Machine Learning 2021 | `rb_radar`、`rb_energy`、`rb_spheres`、`rb_regions`、`rb_methods`、`minority_field` | 无 |
| `rbu` | [Radial-Based Undersampling for Imbalanced Data Classification](https://arxiv.org/pdf/1906.00452) · [作者代码与结果](https://github.com/michalkoziarski/RBU/tree/a2eb82d2fdb8eb205b829070a0ce3790220ddab6)<br>Koziarski · Pattern Recognition 2020 | `rbu_field`、`minority_types`、`rbu_sweep`、`nb_outcomes`、`type_ranks` | 无 |
| `regionsize` | [Do we really need dice? The hidden region-size biases of segmentation losses](https://arxiv.org/pdf/2104.08717) · [作者代码与结果](https://github.com/by-liu/SegLossBias/tree/81fb0a47748f3151f656b40b92f93cf27801f289)<br>Liu et al. · Medical Image Analysis 2024 | `region_radar`、`region_penalties`、`region_lambda`、`dsc_violin`、`mask_overlay`、`region_temperature` | 无 |
| `ren` | [Learning to Reweight Examples for Robust Deep Learning](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf)<br>Ren et al. · ICML 2018 | `majority_error` | 无 |
| `renode` | [Topology-Imbalance Learning for Semi-Supervised Node Classification](https://proceedings.neurips.cc/paper_files/paper/2021/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf)<br>Chen et al. · NeurIPS 2021 | `topology_sweep` | 无 |
| `resample` | [How Re-sampling Helps for Long-Tail Learning?](https://proceedings.neurips.cc/paper_files/paper/2023/file/eeffa70bcbbd43f6bd067edebc6595e8-Paper-Conference.pdf)<br>Shi et al. · NeurIPS 2023 | `class_accuracy` | 无 |
| `ride` | [Long-Tailed Recognition by Routing Diverse Distribution-Aware Experts](https://arxiv.org/pdf/2010.01809)<br>Wang et al. · ICLR 2021 | `expert_usage` | 无 |
| `rigor` | [Towards a Rigorous Evaluation of Time-Series Anomaly Detection](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf)<br>Kim et al. · AAAI 2022 | `pa_trace`、`pa_sweep`、`pa_correlation`、`uniform_pa`、`window_fone` | 无 |
| `sagawa` | [An Investigation of Why Overparameterization Exacerbates Spurious Correlations](https://proceedings.mlr.press/v119/sagawa20a/sagawa20a.pdf)<br>Sagawa et al. · ICML 2020 | `worst_group` | 无 |
| `sakho` | [Do We Need Rebalancing Strategies? A Theoretical and Empirical Study Around SMOTE and Its Variants](https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf) · [作者代码与结果](https://github.com/artefactory/smote_strategies_study/tree/476f902a7aafbea99432d0ac5de95509e2ff275a)<br>Sakho et al. · AISTATS 2026 | `phoneme_diversity`、`absolute_distance`、`diversity` | 无 |
| `seesaw` | [Seesaw Loss for Long-Tailed Instance Segmentation](https://arxiv.org/pdf/2008.10032)<br>Wang et al. · CVPR 2021 | `logit_balance` | 无 |
| `segcal` | [Distribution-Aware Margin Calibration for Semantic Segmentation in Images](https://arxiv.org/pdf/2112.11554)<br>Yu et al. · IJCV 2022 | `segmentation` | 无 |
| `simplesmote` | [Simplicial SMOTE: Oversampling Solution to the Imbalanced Learning Problem](https://arxiv.org/pdf/2503.03418) · [作者代码与结果](https://github.com/av-savchenko/simplical-smote/tree/ce709778fd9ab646e554f800de1a7556ba6fd9af)<br>Kachan et al. · KDD 2025 | `simple_shapes`、`simple_fone`、`simple_mcc`、`simple_sweep` | 无 |
| `smote` | [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/pdf/1106.1813)<br>Chawla et al. · JAIR 2002 | `smote_tree`、`smote_recall` | `samples`、`boundary` |
| `soup` | [LT-Soups: Bridging Head and Tail Classes via Subsampled Model Soups](https://proceedings.neurips.cc/paper_files/paper/2025/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf)<br>Aminbeidokhti et al. · NeurIPS 2025 | `lt_grid`、`lt_average` | 无 |
| `spe` | [Self-Paced Ensemble for Highly Imbalanced Massive Data Classification](https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300a841/290300a841.pdf)<br>Liu et al. · ICDE 2020 | `hardness_bins`、`overlap_auc` | 无 |
| `stream` | [The Influence of Multiple Classes on Learning from Imbalanced Data Streams](https://proceedings.mlr.press/v183/lipska22a/lipska22a.pdf)<br>Lipska & Stefanowski · LIDTA · Workshop 2022 | `stream_gmean` | 无 |
| `streamtop` | [Resampling-Based Ensemble Methods for Online Class Imbalance Learning](https://pure-oai.bham.ac.uk/ws/files/17789377/Wang_Resampling_based_ensemble_methods_IEEE_Transactions_Knowledge_Data_Engineering_2014.pdf)<br>Wang et al. · IEEE TKDE 2015 | `online_recall` | 无 |
| `subpop` | [Change is Hard: A Closer Look at Subpopulation Shift](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf) · [作者代码与结果](https://github.com/YyzHarry/SubpopBench/blob/4d3dbbe21029666ef19d040e110ec22908640c5b/subpopbench/scripts/collect_results.py)<br>Yang et al. · ICML 2023 | `shift_profile`、`worst_gain`、`stage_balance` | 无 |
| `syn` | [Concentration and excess risk bounds for imbalanced classification with synthetic oversampling](https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf)<br>Ahmad et al. · NeurIPS 2025 | `am_risk` | `overlap`、`ablation` |
| `tailgan` | [Taming the Tail in Class-Conditional GANs: Knowledge Sharing via Unconditional Training at Lower Resolutions](https://arxiv.org/pdf/2402.17065v2)<br>Khorram et al. · CVPR 2024 | `fid_progress` | 无 |
| `tam` | [TAM: Topology-Aware Margin Loss for Class-Imbalanced Node Classification](https://proceedings.mlr.press/v162/song22a/song22a.pdf)<br>Song et al. · ICML 2022 | `graph_margin` | 无 |
| `tatrange` | [Precision and Recall for Time Series](https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf)<br>Tatbul et al. · NeurIPS 2018 | `range_scores` | 无 |
| `treeprior` | [Learning When Training Data are Costly: The Effect of Class Distribution on Tree Induction](https://fosterprovost.com/wp-content/uploads/2019/07/Learning-when-training-data-are-costly.pdf)<br>Weiss & Provost · JAIR 2003 | `budget_prior` | 无 |
| `tsbad` | [The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) · [作者代码与结果](https://github.com/TheDatumOrg/TSB-AD/tree/82484f04427cb1a6f9265063a7a81594310d5d8a/benchmark_exp)<br>Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 | `series_examples`、`series_leaders`、`series_ranks`、`series_groups`、`anomaly_ratio`、`vus_pair`、`series_runtime` | 无 |
| `voxelbias` | [Analyzing Overfitting Under Class Imbalance in Neural Networks for Image Segmentation](https://arxiv.org/pdf/2102.10365) · [作者代码与结果](https://github.com/ZerojumpLine/OverfittingUnderClassImbalance/tree/1d4e4fe0c4303d4330d5538364b22e097137dec5)<br>Li et al. · IEEE Transactions on Medical Imaging 2021 | `voxel_budget`、`voxel_shift`、`organ_shift`、`lesion_shift`、`voxel_methods`、`organ_methods`、`voxel_delta`、`voxel_focal`、`voxel_intensity`、`voxel_counts` | 无 |
| `vus` | [Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf) · [作者代码与结果](https://github.com/TheDatumOrg/VUS/tree/42b0d135398d8a45234614e01ddfb7a6f71be58e/experiments/entropyAnalysis)<br>Paparrizos et al. · PVLDB 2022 | `rank_entropy` | 无 |
| `wei` | [Towards Realistic Long-Tailed Semi-Supervised Learning: Consistency Is All You Need](https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf)<br>Wei et al. · CVPR 2023 | `prior_path`、`ssl_test` | `confusion` |
| `weiss00` | [A Quantitative Study of Small Disjuncts](https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf)<br>Weiss & Hirsh · AAAI 2000 | `disjunct_bins`、`error_concentration` | 无 |
| `weiss95` | [Learning with Rare Cases and Small Disjuncts](https://storm.cis.fordham.edu/gweiss/papers/ml95.pdf)<br>Weiss · ICML 1995 | `rule_coverage` | 无 |

## 联邦与群体

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 同一类别的带符号差值在三种更新规则下如何漂移？<br>`grab_trace` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 1(b) · PDF p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2) | `method iteration delta basis` |
| 哪些类别在全局常见，却在部分客户端近乎缺失？<br>`grab_matrix` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 2 · PDF p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2) | `dataset client label count` |
| 均值接近零时，不同客户端的轨迹是否仍分散？<br>`grab_clients` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 4(a) · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | `method iteration delta sd basis` |
| 先验估计误差下降时，真实尾类是否也更容易被识别？<br>`grab_prior` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 4(b) · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | `ratio round metric value basis` |
| 把全局先验改成本地频数后，同一轮次的测试表现怎样变化？<br>`grab_scope` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 4(c) · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | `method round accuracy ratio basis` |
| 局部样本少的类别，在接收全局模型并更新后是否仍识别较差？<br>`grab_class` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 5(a) · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | `label count baseline proposed basis` |
| 只在末尾若干类别启用平衡器，与使用先验的完整配置相比如何？<br>`grab_suffix` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 5(b) · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | `first last accuracy dpa basis` |
| 改变控制目标时，准确率相对固定 FedAvg 参考怎样变化？<br>`grab_target` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 6(a) · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9) | `target accuracy fedavg basis` |
| 逐步加入比例、微分和积分项后，梯度差如何围绕零波动？<br>`grab_pid` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 6(b) · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9) | `method iteration delta basis` |
| 全局类别先验越来越偏斜时，三种算法的测试表现如何变化？<br>`grab_sweep` | 正式论文对照<br>[Xiao et al. · NeurIPS 2023 · Fig. 6(c) · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=9) | `method ratio accuracy basis` |
| 同一选择策略和标注预算下，全局查询器与本地查询器哪个更好？<br>`fal_selectors` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 1 · PDF p. 3](https://arxiv.org/pdf/2603.10341#page=3) | `alpha rho strategy selector seed fraction accuracy` |
| 两个查询器在同样预算下分别积累了多少头部、中间和尾部样本？<br>`fal_groups` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 2 · PDF p. 4](https://arxiv.org/pdf/2603.10341#page=4) | `alpha rho selector seed cycle group basis value` |
| 全局类别均衡时，单个客户端仍可能完全没有某些类别吗？<br>`fal_clients` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 4 · PDF p. 13](https://arxiv.org/pdf/2603.10341#page=13) | `alpha rho client label count` |
| 不同数据集上，全局与本地选样的预算曲线如何变化？<br>`fal_benchmark` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 3 · PDF p. 7](https://arxiv.org/pdf/2603.10341#page=7) | `alpha rho dataset method selector seed fraction accuracy` |
| 更换联邦训练框架，主动选样的相对收益是否稳定？<br>`fal_optimizer` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 5 · PDF p. 16](https://arxiv.org/pdf/2603.10341#page=16) | `alpha rho optimizer method selector seed fraction accuracy` |
| 改为更多客户端后，在相同标注比例下谁的表现变化更大？<br>`fal_population` | 正式论文对照<br>[Zong & Huang · CVPR 2026 · Fig. 6 · PDF p. 17](https://arxiv.org/pdf/2603.10341#page=17) | `alpha rho clients method selector seed fraction accuracy` |
| 估计的全局类别构成是否跟随真实的轮间变化？<br>`federated_mix` | 正式论文对照<br>[Wang et al. · AAAI 2021 · Fig. 2 · PDF p. 6](https://cdn.aaai.org/ojs/17219/17219-13-20713-1-2-20210518.pdf#page=6) | `dataset round class estimate actual` |
| 模型变大时，平均错误下降是否伴随最差组泛化改善？<br>`worst_group` | 正式论文对照<br>[Sagawa et al. · ICML 2020 · Fig. 3 · PDF p. 4](https://proceedings.mlr.press/v119/sagawa20a/sagawa20a.pdf#page=4) | `dataset dimension size phase group errors total` |
| 同一个训练集按分片或按类别随机分配，哪些客户端缺少哪些类？<br>`client_counts` | 正式论文对照<br>[Zhang et al. · ICML 2022 · Fig. 4 · PDF p. 6](https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=6) | `partition client label count` |
| 同一全局模型初始化下，局部更新和聚合后的逐类表现有何差异？<br>`aggregate_accuracy` | 正式论文对照<br>[Zhang et al. · ICML 2022 · Fig. 6 · PDF p. 8](https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=8) | `stage method client label correct test_n` |
| 整体训练准确率很高时，稀少交叉子群的验证准确率是否也高？<br>`group_penalty` | 正式论文对照<br>[Sagawa et al. · ICLR 2020 · Fig. 2 · PDF p. 5](https://arxiv.org/pdf/1911.08731#page=5) | `setting group partition step correct support` |
| 增加组调整系数会改善低频子群，还是损害其他子群？<br>`group_adjustment` | 正式论文对照<br>[Sagawa et al. · ICLR 2020 · Fig. 3 · PDF p. 7](https://arxiv.org/pdf/1911.08731#page=7) | `setting group partition step correct support` |

## 检测与分割

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 缩减训练病例时，分割退化来自敏感度还是精确率？<br>`voxel_budget` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 1 · PDF p. 4](https://arxiv.org/pdf/2102.10365#page=4) | `dataset model target protocol fraction n_train test_dsc sensitivity precision train_dsc` |
| 测试前景是否跨过判别边界，背景是否发生相似位移？<br>`voxel_shift` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 3 · PDF p. 5](https://arxiv.org/pdf/2102.10365#page=5) | `subject voxel phase fraction label class_name z0 z1` |
| 稀有器官目标的激活偏移是否不同于常见前景和背景？<br>`organ_shift` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 4 · PDF p. 5](https://arxiv.org/pdf/2102.10365#page=5) | `subject voxel phase fraction label class_name z0 z1 z2` |
| 同一批病灶在四档训练量下，测试分数如何相对训练分数移动？<br>`lesion_shift` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 5 · PDF p. 6](https://arxiv.org/pdf/2102.10365#page=6) | `subject voxel phase fraction label class_name z0 z1` |
| 固定训练量后，各策略对二类样本的分布和判别间隔有什么影响？<br>`voxel_methods` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 7 · PDF p. 11](https://arxiv.org/pdf/2102.10365#page=11) | `subject voxel phase fraction label class_name z0 z1 method` |
| 固定训练量后，各策略对三类样本的分布和判别间隔有什么影响？<br>`organ_methods` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 8 · PDF p. 11](https://arxiv.org/pdf/2102.10365#page=11) | `subject voxel phase fraction label class_name z0 z1 z2 method` |
| 没有散点日志时，能从训练量曲线核验哪些有符号差值？<br>`voxel_delta` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 3 · PDF p. 5](https://arxiv.org/pdf/2102.10365#page=5)<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 4 · PDF p. 5](https://arxiv.org/pdf/2102.10365#page=5)<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 5 · PDF p. 6](https://arxiv.org/pdf/2102.10365#page=6) | `dataset fraction label class_name shift` |
| 相同聚焦指数在交叉熵与 DSC 的真类项上如何改变损失？<br>`voxel_focal` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 9 · PDF p. 14](https://arxiv.org/pdf/2102.10365#page=14) | `probability` |
| 在固定强度分箱下，稀有类和背景的边缘分布重合到什么程度？<br>`voxel_intensity` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 10 · PDF p. 16](https://arxiv.org/pdf/2102.10365#page=16) | `dataset channel label left right count` |
| 如何同时看清远多于前景的背景和各个小类的实际数量？<br>`voxel_counts` | 正式论文对照<br>[Li et al. · IEEE Transactions on Medical Imaging 2021 · Fig. 11 · PDF p. 16](https://arxiv.org/pdf/2102.10365#page=16) | `index label count rare` |
| 同一方法在六个任务上是否都领先，还是由某个较窄的量程放大优势？<br>`region_radar` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. 1 · PDF p. 3](https://arxiv.org/pdf/2104.08717#page=3) | `dataset method phase network dsc low high` |
| 真实前景只占少数时，哪一种区域项在真实比例处最小？<br>`region_penalties` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. 2 · PDF p. 10](https://arxiv.org/pdf/2104.08717#page=10) | `predicted target` |
| 不同数据集的分割方法对正则权重是否同样敏感？<br>`region_lambda` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. 3 · PDF p. 15](https://arxiv.org/pdf/2104.08717#page=15) | `dataset method phase network weight dsc` |
| 平均 DSC 接近时，病例级失败和离散程度是否相同？<br>`dsc_violin` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. 4 · PDF p. 16](https://arxiv.org/pdf/2104.08717#page=16) | `dataset method phase network unit case dsc` |
| 在相同切片和视野下，方法在哪些小区域漏分或多分？<br>`mask_overlay` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. 5 · PDF p. 17](https://arxiv.org/pdf/2104.08717#page=17) | `case label display role method png` |
| 区域估计使用乘法温度时，概率对同一个 logit 差有多敏感？<br>`region_temperature` | 正式论文对照<br>[Liu et al. · Medical Image Analysis 2024 · Fig. C.6 · PDF p. 29](https://arxiv.org/pdf/2104.08717#page=29) | `tau gap` |
| 像素级 Dice 较高时，会不会仍然漏掉独立的小目标？<br>`mask_hits` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 3 · PDF p. 5](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5) | `row col reference first second` |
| 重叠面积相同时，模型保留的是目标轮廓还是内部？<br>`mask_edges` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 4(a) · PDF p. 6](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=6) | `row col reference first second` |
| 两个预测只差一个像素时，目标尺寸会怎样改变 DSC 差距？<br>`mask_size` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Extended Data Fig. 1(a) · PDF p. 14](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=14) | `size row col reference first second` |
| 少量位置异常的参考点对 HD 与 HD95 有多大影响？<br>`mask_artifact` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 5(c) · PDF p. 7](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7) | `row col reference prediction flag` |
| 当这一幅图没有真目标或没有预测时，哪些指标没有定义？<br>`empty_cases` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Extended Data Fig. 2(b) · PDF p. 15](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=15) | `tp fp fn` |
| 相同置信度逐项处理还是合并处理，会改变多少面积？<br>`ap_ties` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 6(a) · PDF p. 8](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8) | `role id x y width height score match` |
| 目标是否总在图像中央，多个数据集之间的空间分布有何差异？<br>`object_centers` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 5 · PDF p. 6](https://arxiv.org/pdf/1908.03195#page=6) | `dataset id center_x center_y` |
| 类别多样性是在少数图像内集中，还是普遍存在？<br>`image_cardinality` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 6(a) · PDF p. 7](https://arxiv.org/pdf/1908.03195#page=7) | `dataset image classes` |
| 在长尾上，另一个基准词表的共有类别主要处于哪些位置？<br>`instance_ranks` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 6(b) · PDF p. 7](https://arxiv.org/pdf/1908.03195#page=7) | `class instances shared` |
| 小目标占比和尺度尾部是否随数据集改变？<br>`mask_scale` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 6(c) · PDF p. 7](https://arxiv.org/pdf/1908.03195#page=7) | `dataset id mask_area image_area` |
| 重复标注中，差异来自边界不合，还是实例漏标与多标？<br>`mask_agreement` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 7(a,b) · PDF p. 7](https://arxiv.org/pdf/1908.03195#page=7) | `image class iou_matrix` |
| 新增标注时，目前少样本的类有多少，哪些统计会因增量标注改变？<br>`category_growth` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 9 · PDF p. 8](https://arxiv.org/pdf/1908.03195#page=8) | `image classes` |
| 扩大抽取的评估规模时，能见到多少训练稀有类？<br>`subset_mix` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Appendix Fig. 12 · PDF p. 11](https://arxiv.org/pdf/1908.03195#page=11) | `image classes` |
| 同一检测器的 AP 是否受各类别正负图像评估上限影响？<br>`evaluation_caps` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 8(a,b) · PDF p. 8](https://arxiv.org/pdf/1908.03195#page=8) | `detector vary max_pos max_neg trial ap_pct` |
| 训练图像变少后，经过各预算调参的掩膜 AP 如何变化？<br>`mask_budget` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Fig. 8(c) · PDF p. 8](https://arxiv.org/pdf/1908.03195#page=8) | `images ap_pct` |
| 分类器的条件分数分布固定时，小评估集中的 AP 会如何波动？<br>`ap_subset` | 正式论文对照<br>[Gupta et al. · CVPR 2019 · Appendix Fig. 13(a) · PDF p. 12](https://arxiv.org/pdf/1908.03195#page=12) | `design fraction size trial positives ap seed` |
| 硬切分是否将图像频次接近的类别分到不同训练策略中？<br>`image_tail` | 正式论文对照<br>[Wang et al. · CVPR 2021 · Fig. 1 · PDF p. 1](https://arxiv.org/pdf/2104.00885#page=1) | `class train_images head_min` |
| 相同的实例数阈值切分两个训练词表时，有多少类别落在阈值下？<br>`instance_thresholds` | 正式论文对照<br>[Wang et al. · CVPR 2021 · Fig. 2 · PDF p. 4](https://arxiv.org/pdf/2104.00885#page=4) | `dataset class train_instances` |
| 在预先声明的训练频次窗口内，基线与 ACSL 的逐类结果差异有多大？<br>`ap_windows` | 正式论文对照<br>[Wang et al. · CVPR 2021 · Fig. 4 · PDF p. 6](https://arxiv.org/pdf/2104.00885#page=6) | `class position train_images baseline_ap acsl_ap` |
| 尾类分类权重受到的负梯度量级是否高于正梯度？<br>`weight_gradients` | 正式论文对照<br>[Tan et al. · CVPR 2020 · Fig. 1 · PDF p. 1](https://arxiv.org/pdf/2003.05176#page=1) | `class train_instances window positive_l2 negative_l2 eql_negative_l2` |
| 同一训练频次排序下，EQL 是否改变正提议的真类分数？<br>`positive_proposals` | 正式论文对照<br>[Tan et al. · CVPR 2020 · Fig. 2 · PDF p. 2](https://arxiv.org/pdf/2003.05176#page=2) | `class train_instances window baseline_n baseline_sum eql_n eql_sum` |
| 交叉熵和 Seesaw 下，正负梯度的累计平衡随类别频次如何改变？<br>`logit_balance` | 正式论文对照<br>[Wang et al. · CVPR 2021 · Appendix Fig. 3 · PDF p. 9](https://arxiv.org/pdf/2008.10032#page=9) | `class train_instances window ce_pos ce_neg seesaw_pos seesaw_neg` |
| 像素占比较低的类别，在同一评估设置下是否均有改善？<br>`pixel_tail` | 正式论文对照<br>[Wang et al. · CVPR 2023 · Fig. 3 · PDF p. 7](https://arxiv.org/pdf/2306.02061#page=7) | `class short train_pixels inset_order baseline_iou_pct blv_iou_pct` |
| 在不同基准损失下，边界项对两套病灶分割验证轨迹有何影响？<br>`validation_dice` | 正式论文对照<br>[Kervadec et al. · Medical Image Analysis 2021 · Fig. 3 · PDF p. 13](https://arxiv.org/pdf/1812.07032#page=13) | `dataset loss epoch dsc` |
| 权重日程不同，训练轨迹接近时验证趋势是否也一致？<br>`dice_schedule` | 正式论文对照<br>[Kervadec et al. · Medical Image Analysis 2021 · Fig. 7 · PDF p. 18](https://arxiv.org/pdf/1812.07032#page=18) | `phase strategy epoch dsc` |
| 哪些类别的正样本梯度被大量负例淹没？<br>`gradient_ratio` | 正式论文对照<br>[Tan et al. · CVPR 2021 · Fig. 2 · PDF p. 7](https://arxiv.org/pdf/2012.08548#page=7) | `method step class train_n pos_abs neg_abs` |
| 不同优化目标下训练与验证差距是否扩大？<br>`segmentation` | 正式论文对照<br>[Yu et al. · IJCV 2022 · Fig. 2 · PDF p. 8](https://arxiv.org/pdf/2112.11554#page=8) | `method epoch train_miou val_miou train_loss val_loss` |

## 预测与误差

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 极低基率下，准确率和平均召回都不低时为什么仍有大量误报？<br>`rare_matrix` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 5(a) · PDF p. 7](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7) | `tp fn fp tn` |
| 校准机制不变时，有限样本上测得的 ECE 是否会变化？<br>`ece_size` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 5(b) · PDF p. 7](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=7) | `n id confidence correct` |
| 样本数量不同的病例中，图像多的病例会在均值中占多大权重？<br>`patient_means` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 6(b) · PDF p. 8](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8) | `patient image count dice` |
| 汇总箱线图是否遮住了特定病例的成簇低分？<br>`patient_dots` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 6(c) · PDF p. 8](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8) | `patient image value` |
| 损失是否主要集中在少量难分的背景样本？<br>`loss_cdf` | 正式论文对照<br>[Lin et al. · ICCV 2017 · Fig. 4 · PDF p. 7](https://arxiv.org/pdf/1708.02002#page=7) | `id truth score` |
| 模型对自己所预测的类别有多自信，实际正确率有多高？<br>`reliability` | 正式论文对照<br>[Guo et al. · ICML 2017 · Fig. 1 · PDF p. 1](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf#page=1) | `id method truth prediction confidence` |
| 同一组阈值在两个坐标空间中呈现何种差异？<br>`paired_roc_pr` | 正式论文对照<br>[Davis & Goadrich · ICML 2006 · Fig. 1 · PDF p. 2](https://mark.goadrich.com/articles/davisgoadrichpr.pdf#page=2) | `id truth score` |
| 固定和交叉验证选择 K 时，不同过采样方案的类别等权风险如何？<br>`am_risk` | 正式论文对照<br>[Ahmad et al. · NeurIPS 2025 · Fig. 4 · PDF p. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf#page=10) | `dataset method tp fn tn fp` |
| 为找回更多少数类样本，要付出多少误报代价？<br>`pr` | 通用改编<br>[Davis & Goadrich · ICML 2006 · Fig. 1；插值参见作者长版 Fig. 10](https://mark.goadrich.com/articles/davisgoadrichpr.pdf) | `method id truth score` |
| 在相同假阳性率下，哪种方法能找回更多正例？<br>`roc` | 通用改编<br>[Davis & Goadrich · ICML 2006 · Fig. 1](https://mark.goadrich.com/articles/davisgoadrichpr.pdf)<br>[Pourhabib et al. · JMLR 2015 · Fig. 4](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf) | `method id truth score` |
| 错分主要发生在哪一类？<br>`confusion` | 通用改编<br>[Guo et al. · ICML 2022 · Fig. 3(a,b)](https://proceedings.mlr.press/v162/guo22e/guo22e.pdf)<br>[Wei et al. · CVPR 2023 · 作者合并版附录 Fig. 7，PDF p. 12](https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf) | `method id truth pred` |
| 模型给出 0.8 的概率时，实际正例占比是多少？<br>`calibration` | 通用改编<br>[Guo et al. · ICML 2017 · Fig. 1](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf) | `method id truth score` |

## 代价与评估

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 同样数量的误判跨越不同等级时，准确率和代价是否一致？<br>`grade_cost` | 正式论文对照<br>[Reinke et al. · Nature Methods 2024 · Fig. 4(b) · PDF p. 6](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=6) | `id truth first second cost_first cost_second` |
| 误报和漏报的相对代价变化后，哪些分类器优于恒定预测？<br>`cost_curve` | 正式论文对照<br>[Zhou & Liu · IEEE TKDE 2006 · Fig. 2 · PDF p. 8](https://www.lamda.nju.edu.cn/publication/tkde06.pdf#page=8) | `dataset method prior cost_fn cost_fp fnr fpr` |
| 类别先验变化如何影响 PR 的几何解释？<br>`pr_gain` | 正式论文对照<br>[Flach & Kull · NeurIPS 2015 · Fig. 2 · PDF p. 5](https://proceedings.neurips.cc/paper/2015/file/33e8075e9970de0cfea955afd4644bb2-Paper.pdf#page=5) | `id truth score` |
| 优化整体 AUROC 或 AUPRC 时，不同阳性率子群的 AUROC 怎样变化？<br>`metric_paths` | 正式论文对照<br>[McDermott et al. · NeurIPS 2024 · Fig. 2 · PDF p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/4df3510ad02a86d69dc32388d91606f8-Paper-Conference.pdf#page=6) | `procedure objective prevalence draw step auroc` |
| 若部署类别比例变化，哪些固定决策在某一段先验范围内确实更优？<br>`roc_envelope` | 正式论文对照<br>[Drummond & Holte · Machine Learning 2006 · Fig. 4 · PDF p. 12](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=12) | `candidate tp fn fp tn` |
| 某个误报与漏报代价比下，训练过的采样方案是否有一个优于恒定预测？<br>`sampling_cost` | 正式论文对照<br>[Drummond & Holte · Machine Learning 2006 · Fig. 10 · PDF p. 23](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=23) | `sampling ratio prior tp fn fp tn` |
| 固定正负测试样本数时，一条代价线的抽样波动有多大？<br>`cost_interval` | 正式论文对照<br>[Drummond & Holte · Machine Learning 2006 · Fig. 16 · PDF p. 31](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=31) | `tp fn fp tn draws` |
| 两模型错误率均不变，出错样本重合程度会怎样改变差值的不确定性？<br>`cost_difference` | 正式论文对照<br>[Drummond & Holte · Machine Learning 2006 · Figs. 19–20 · PDF p. 35](https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=35) | `scenario id truth first second` |

## 采样与重叠

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 多数类进入作用球后，扩展代价与平移方向怎样变化？<br>`mc_orbits` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 1 · PDF p. 5](https://arxiv.org/pdf/2004.03406#page=5) | `id role x y radius` |
| 多个作用球同时覆盖一个多数类点时，各平移怎样合成？<br>`mc_binary` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 2 · PDF p. 7](https://arxiv.org/pdf/2004.03406#page=7) | `id role x y radius` |
| 如何合并两个较大类，又不丢失被临时排除的类别和未抽中的行？<br>`mc_decomposition` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 3 · PDF p. 7](https://arxiv.org/pdf/2004.03406#page=7) | `id role x y selected dx dy` |
| 在同一带噪背景上，叠加点是否进入了多数类密集区？<br>`mc_comparison` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 4 · PDF p. 8](https://arxiv.org/pdf/2004.03406#page=8) | `method id role x y` |
| 相同失衡比下，少数类呈弯月、螺旋或环形时，全局插值会跨越哪些区域？<br>`simple_shapes` | 正式论文对照<br>[Kachan et al. · KDD 2025 · Fig. 3 · PDF p. 5](https://arxiv.org/pdf/2503.03418#page=5) | `shape id role x y` |
| 放大邻域后，插值点能否覆盖未参与插值的少数类子样本？<br>`phoneme_diversity` | 正式论文对照<br>[Sakho et al. · AISTATS 2026 · Fig. 2 · PDF p. 17](https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17) | `n rule repeat m synthetic_dist fresh_dist` |
| 随原始点数增加，新点到最近原点的距离怎样收缩？<br>`absolute_distance` | 正式论文对照<br>[Sakho et al. · AISTATS 2026 · Fig. 3 · PDF p. 17](https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17) | `n rule repeat m synthetic_dist [fresh_dist]` |
| 种子附近的多数类移动后，作用半径与新增点覆盖如何变化？<br>`rb_spheres` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 4 · PDF p. 8](https://arxiv.org/pdf/2105.04009#page=8) | `energy id role x y radius` |
| 作用半径不变时，按少数类势高低限定候选点会改变哪些填充区域？<br>`rb_regions` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 5 · PDF p. 8](https://arxiv.org/pdf/2105.04009#page=8) | `region id role x y radius` |
| 插值、局部势引导与联合清洗各自在少数簇之间留下哪些合成点？<br>`rb_methods` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 7 · PDF p. 9](https://arxiv.org/pdf/2105.04009#page=9) | `method id role x y` |
| 合成点落在原少数类附近，还是扩展到两类交界？<br>`pblo_density` | 本地稿件<br>PBLO · Fig. 4 · PDF p. 11 | `method role x y [gmean]` |
| 哪些差异只沿某个投影方向出现？<br>`pblo_marginal` | 本地稿件<br>PBLO · Fig. 6 · PDF p. 17 | `method role x y` |
| 不同核宽度下，哪些多数类样本会被优先删除？<br>`rbu_field` | 正式论文对照<br>[Koziarski · Pattern Recognition 2020 · Fig. 3 · PDF p. 6](https://arxiv.org/pdf/1906.00452#page=6) | `id role x y` |
| 全局类别比例相近时，局部邻域有多难？<br>`difficulty` | 正式论文对照<br>[Koziarski · Pattern Recognition 2021 · Fig. 4 · PDF p. 7](https://arxiv.org/pdf/2104.08548#page=7) | `scenario id role x y` |
| 哪些原始点保留下来，哪些是新生成的？<br>`chre_samples` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2025 · Fig. 4 · PDF p. 8](https://doi.org/10.1016/j.patcog.2025.111553) | `method role x y` |
| 新点是否几乎复制了原始少数类？<br>`diversity` | 正式论文对照<br>[Sakho et al. · AISTATS 2026 · Fig. 1 · PDF p. 5](https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=5) | `n rule repeat m synthetic_dist fresh_dist` |
| 哪些区域真正受到少数类支持，核宽会改变判断吗？<br>`minority_field` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 3 · PDF p. 8](https://arxiv.org/pdf/2105.04009#page=8) | `id role x y` |
| 相同新增少数类数量下，复制和合成分别带来多大的决策树？<br>`smote_tree` | 正式论文对照<br>[Chawla et al. · JAIR 2002 · Fig. 4 · PDF p. 10](https://arxiv.org/pdf/1106.1813#page=10) | `method degree fold nodes` |
| 增加合成点是否仍能提高未见少数类的召回？<br>`smote_recall` | 正式论文对照<br>[Chawla et al. · JAIR 2002 · Fig. 5 · PDF p. 11](https://arxiv.org/pdf/1106.1813#page=11) | `method degree fold minority_correct minority_total` |
| 合成算法填充了哪些区域，哪些区域可能越过多数类？<br>`sampler_panels` | 正式论文对照<br>[Pourhabib et al. · JMLR 2015 · Fig. 1 · PDF p. 15](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf#page=15) | `method id role x y` |
| 不同自步因子下，容易样本和困难样本各保留多少、贡献多少总难度？<br>`hardness_bins` | 正式论文对照<br>[Liu et al. · ICDE 2020 · Fig. 3 · PDF p. 5](https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300a841/290300a841.pdf#page=5) | `id hardness alpha0 alpha01 alpha_inf` |
| 类别比例不变时，不同程度的重叠怎样影响集成测试表现？<br>`overlap_auc` | 正式论文对照<br>[Liu et al. · ICDE 2020 · Fig. 5 · PDF p. 7](https://conferences.computer.org/icde/2020/pdfs/ICDE2020-5acyuqhpJ6L9P042wmjY1p/290300a841/290300a841.pdf#page=7) | `cov method iteration aucprc majority_n minority_n` |
| 相同的不平衡率下，安全、边界、稀少与离群少数样本各在哪里？<br>`minority_types` | 正式论文对照<br>[Koziarski · Pattern Recognition 2020 · Fig. 2 · PDF p. 4](https://arxiv.org/pdf/1906.00452#page=4) | `panel dataset space id role x y [same5]` |
| 核宽度和欠采样比例分别影响哪些指标，分类器有何不同？<br>`rbu_sweep` | 正式论文对照<br>[Koziarski · Pattern Recognition 2020 · Fig. 4 · PDF p. 9](https://arxiv.org/pdf/1906.00452#page=9) | `dataset classifier fold sweep setting metric value` |
| 在相同可用预算下，改变训练集类比例对错误率与 AUC 的影响是否相同？<br>`budget_prior` | 正式论文对照<br>[Weiss & Provost · JAIR 2003 · Figs. 4–5 · PDF p. 19](https://fosterprovost.com/wp-content/uploads/2019/07/Learning-when-training-data-are-costly.pdf#page=19) | `budget minority_pct natural_pct error_pct auc` |
| 新样本落在哪里，哪些点被清洗？<br>`samples` | 通用改编<br>[Pourhabib et al. · JMLR 2015 · Fig. 1](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf)<br>[Chawla et al. · JAIR 2002 · Fig. 3](https://arxiv.org/pdf/1106.1813) | `method role x y` |
| 新增样本改变了哪一段边界？<br>`boundary` | 通用改编<br>[Chawla et al. · JAIR 2002 · Fig. 3](https://arxiv.org/pdf/1106.1813) | `method role x y score` |
| 生成样本是否过度集中在某个特征区间？<br>`marginal` | 通用改编<br>[Pourhabib et al. · JMLR 2015 · Fig. 1](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf) | `method role x y` |
| 类别比例改变时，哪些数据集的重叠指标也发生变化？<br>`overlap` | 通用改编<br>[Ahmad et al. · NeurIPS 2025 · Figs. 2–4](https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf) | `dataset ir_before ir_after r_before r_after` |

## 跨数据集比较

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 无额外标签噪声时，每个分类器和指标分别有多少任务支持优势？<br>`mc_clean_counts` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 5 · PDF p. 11](https://arxiv.org/pdf/2004.03406#page=11) | `classifier metric baseline better unresolved worse` |
| 跨训练标签噪声水平后，显著优于各基线的条件有多少？<br>`mc_noisy_counts` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 7 · PDF p. 15](https://arxiv.org/pdf/2004.03406#page=15) | `classifier metric baseline better unresolved worse` |
| 方法在少数类 F1 上跨数据集的相对次序如何？<br>`simple_fone` | 正式论文对照<br>[Kachan et al. · KDD 2025 · Fig. 4 · PDF p. 7](https://arxiv.org/pdf/2503.03418#page=7)<br>[Kachan et al. · KDD 2025 · Fig. 5 · PDF p. 8](https://arxiv.org/pdf/2503.03418#page=8) | `dataset method metric value` |
| 换成同时考虑混淆矩阵四个单元的 MCC，哪些方法仍排在前面？<br>`simple_mcc` | 正式论文对照<br>[Kachan et al. · KDD 2025 · Figs. 9–10 · PDF p. 14](https://arxiv.org/pdf/2503.03418#page=14) | `dataset method metric value` |
| 一套基准究竟覆盖哪些样本规模、特征维度、偏斜程度和任务类型？<br>`climb_inventory` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 2 · PDF p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=4) | `dataset samples features ir target` |
| 方法在召回、特异度和综合指标上的排名如何随分类器变化？<br>`rb_radar` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 8 · PDF p. 17](https://arxiv.org/pdf/2105.04009#page=17) | `dataset fold classifier method metric value` |
| 整体排序和相对指定方法的比较是否一致？<br>`pblo_significance` | 本地稿件<br>PBLO · Fig. 5(a,b) · PDF p. 16 | `dataset method value` |
| 改善跨越了多少种数据集和分类器？<br>`chre_box` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2025 · Fig. 5 · PDF p. 12](https://doi.org/10.1016/j.patcog.2025.111553) | `dataset classifier method metric value` |
| 哪些数据集上目标方法落后，差距有多大？<br>`pairwise` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2027 · Fig. 3 · PDF p. 7](https://doi.org/10.1016/j.patcog.2026.115232) | `dataset method value` |
| 哪一类方法在更多数据集上严格胜过另一类？<br>`win_matrix` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 5 · PDF p. 17](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=17) | `dataset method family auprc` |
| 固定对照相对各基线的优势是否依赖分类器？<br>`win_stack` | 正式论文对照<br>[Zhao et al. · Neurocomputing 2026 · Fig. 6 · PDF p. 23](https://doi.org/10.1016/j.neucom.2026.133891) | `dataset classifier control method outcome` |
| 所有方法两两比较和只对照一个方法时，临界差分别是多少？<br>`posthoc_pair` | 正式论文对照<br>[Demšar · JMLR 2006 · Fig. 1(a,b) · PDF p. 16](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf#page=16) | `dataset method rank` |
| 同一欠采样对照在朴素贝叶斯下，对不同基线分别赢了几个数据集？<br>`nb_outcomes` | 正式论文对照<br>[Koziarski · Pattern Recognition 2020 · Fig. 5 · PDF p. 10](https://arxiv.org/pdf/1906.00452#page=10) | `dataset classifier method fold metric value` |
| 平均排名是否掩盖某些数据集上的失败？<br>`rankmap` | 通用改编<br>[Demšar · JMLR 2006 · §3.2.2, Fig. 1](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)<br>[Pourhabib et al. · JMLR 2015 · Fig. 2](https://www.jmlr.org/papers/volume16/pourhabib15a/pourhabib15a.pdf) | `dataset method value` |
| 所有方法两两比较，哪些秩差未超过临界差？<br>`cd` | 通用改编<br>[Demšar · JMLR 2006 · Fig. 1(a), §3.2.4](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf) | `dataset method value` |
| 只比较目标方法和各基线时，哪些差异值得关注？<br>`holm` | 通用改编<br>[Demšar · JMLR 2006 · §3.2.2, Fig. 1(b)](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf) | `dataset method value` |

## 噪声与稳健性

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 当训练标签按比例均匀翻转时，各任务的 CBA 如何变化？<br>`mc_noise` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 6 · PDF p. 14](https://arxiv.org/pdf/2004.03406#page=14) | `dataset method noise_pct cba` |
| 当误标扩展到更多类别时，按五个非零噪声水平平均的识别能力怎样变化？<br>`mc_affected` | 正式论文对照<br>[Koziarski et al. · Knowledge-Based Systems 2020 · Fig. 8 · PDF p. 15](https://arxiv.org/pdf/2004.03406#page=15) | `method metric affected noise_pct value` |
| 只改变一个困难因素时，各方法族对哪些扰动敏感？<br>`climb_robust` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 4 · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=8) | `dataset family method factor level auprc` |
| 训练标签被污染后，测试性能下降多快？<br>`noise_auc` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2025 · Fig. 6 · PDF p. 12](https://doi.org/10.1016/j.patcog.2025.111553) | `dataset method noise auc` |
| 样本贡献能否区分原少数类与被翻转的多数类？<br>`noise_kde` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2025 · Fig. 7 · PDF p. 13](https://doi.org/10.1016/j.patcog.2025.111553) | `dataset noise group id v` |
| 多数类占比从 90% 变成 99.5% 时，错误率如何变化？<br>`majority_error` | 正式论文对照<br>[Ren et al. · ICML 2018 · Fig. 2 · PDF p. 6](https://proceedings.mlr.press/v80/ren18a/ren18a.pdf#page=6) | `method majority_share repeat error` |

## 消融与参数

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 相对同一邻居数的 SMOTE，改变最大团大小会如何影响验证 F1？<br>`simple_sweep` | 正式论文对照<br>[Kachan et al. · KDD 2025 · Fig. 6 · PDF p. 10](https://arxiv.org/pdf/2503.03418#page=10)<br>[Kachan et al. · KDD 2025 · Fig. 7 · PDF p. 11](https://arxiv.org/pdf/2503.03418#page=11) | `dataset k p f1 smote_f1` |
| 清洗能量提高时，哪类分类器的召回和特异度发生相反变化？<br>`rb_energy` | 正式论文对照<br>[Koziarski et al. · Machine Learning 2021 · Fig. 9 · PDF p. 25](https://arxiv.org/pdf/2105.04009#page=25) | `dataset fold classifier energy metric value` |
| 目标不平衡率改变，三项指标分别变动多少？<br>`pblo_sensitivity` | 本地稿件<br>PBLO · Fig. 7 · PDF p. 18 | `dataset target_ir metric value` |
| 去掉一个模块后，哪些数据集表现更好或更差？<br>`ablation` | 通用改编<br>[Ahmad et al. · NeurIPS 2025 · Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/e715ad3d527e246af3ab286c3f3d367c-Paper-Conference.pdf) | `dataset method metric value` |
| 不同目标比例下，性能相对基准变化多少？<br>`sensitivity` | 通用改编<br>[Cui et al. · CVPR 2019 · Fig. 5](https://arxiv.org/pdf/1901.05555)<br>[Avela & Ilmonen · JMLR 2026 · Fig. 2](https://jmlr.org/papers/volume27/24-0428/24-0428.pdf) | `unit series x value` |

## 训练与成本

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 在不同原始 IR 档位，多花训练时间能换来更高的 Macro-F1 吗？<br>`climb_fone_time` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 6 · PDF p. 21](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21) | `dataset ir method family seconds macro_f1` |
| 在不同原始 IR 档位，多花训练时间能换来更高的 Balanced Accuracy 吗？<br>`climb_bac_time` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 7 · PDF p. 21](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21) | `dataset ir method family seconds bac` |
| 额外资源消耗换来了多少性能？<br>`cost_tradeoff` | 正式论文对照<br>[Zhao et al. · Pattern Recognition 2027 · Figs. 8–9 · PDF p. 10](https://doi.org/10.1016/j.patcog.2026.115232) | `dataset method gmean f1 mcc cost resource` |
| 在不同 IR 条件下，运行时间和 AUPRC 怎样变化？<br>`climb_runtime` | 正式论文对照<br>[Liu et al. · NeurIPS · Datasets and Benchmarks 2025 · Fig. 3 · PDF p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=7) | `dataset ir method family seconds auprc` |
| 同一训练过程中训练和测试错误率如何分离？<br>`phase_error` | 正式论文对照<br>[Cao et al. · NeurIPS 2019 · Fig. 3 · PDF p. 9](https://arxiv.org/pdf/1906.07413#page=9) | `method epoch train_error test_error` |
| 相同已见类别数下，按频次到达和随机到达的长尾任务有什么不同？<br>`incremental` | 正式论文对照<br>[Liu et al. · ECCV 2022 · Fig. 4 · PDF p. 9](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=9) | `scenario method seen class correct total` |
| 在各自实际消耗的样本预算上，哪些集成算法更快达到高 AUCPRC？<br>`mesa_budget` | 正式论文对照<br>[Liu et al. · NeurIPS 2020 · Fig. 4 · PDF p. 8](https://proceedings.neurips.cc/paper/2020/file/a64bd53139f71961c5c31a9af03d775e-Paper.pdf#page=8) | `dataset ir method instances repeat aucprc` |
| 旧类回放与新类的样本数差异，是否对应于分类头梯度范数的差异？<br>`replay_gradients` | 正式论文对照<br>[He & Zhu · CVPR 2024 · Fig. 2 · PDF p. 3](https://arxiv.org/pdf/2402.18528#page=3) | `task class_index observation train_n grad_l2` |
| 同一方法在三种到达顺序下，增加每类回放数都能提高表现吗？<br>`exemplar_sweep` | 正式论文对照<br>[Liu et al. · ECCV 2022 · Fig. 7 · PDF p. 12](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=12) | `scenario method variant exemplars seen accuracy_pct` |
| 最终学习到的分类头缩放系数如何随类别到达任务改变？<br>`lws_weights` | 正式论文对照<br>[Liu et al. · ECCV 2022 · Fig. 8 · PDF p. 13](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=13) | `scenario class index introduced scale` |
| 旧类别在后续回放中的正负 logit 梯度比和准确率怎样变化？<br>`task_gradients` | 正式论文对照<br>[Guo et al. · CVPR 2023 · Fig. 1 · PDF p. 4](https://www.cs.uic.edu/~liub/publications/CVPR-2023-Yidou-Guo.pdf#page=4) | `dataset origin task class pos_mean neg_mean correct total` |
| 训练与验证表现何时开始分离？<br>`learning` | 通用改编<br>[Cao et al. · NeurIPS 2019 · Fig. 3](https://arxiv.org/pdf/1906.07413)<br>[Cui et al. · CVPR 2019 · Fig. 7](https://arxiv.org/pdf/1901.05555) | `unit series x value` |
| 考虑重采样增加的训练量后，哪种方法更早达到目标性能？<br>`budget` | 通用改编<br>[Liu et al. · NeurIPS 2020 · Fig. 4](https://proceedings.neurips.cc/paper/2020/file/a64bd53139f71961c5c31a9af03d775e-Paper.pdf) | `unit series x value` |

## 时序异常

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 同一批预测里，按点命中和按事件覆盖得出的结论是否一致？<br>`range_scores` | 正式论文对照<br>[Tatbul et al. · NeurIPS 2018 · Fig. 3 · PDF p. 6](https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf#page=6) | `dataset method step truth prediction` |
| 为什么两种差异很大的分数能得到完全一样的调整后预测？<br>`pa_trace` | 正式论文对照<br>[Kim et al. · AAAI 2022 · Fig. 1(a) · PDF p. 1](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=1) | `method step truth score threshold` |
| 要求命中更大比例的异常段后，检测性能还稳定吗？<br>`pa_sweep` | 正式论文对照<br>[Kim et al. · AAAI 2022 · Fig. 6 · PDF p. 7](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7) | `method step truth score threshold` |
| 点调整后，方法的排序和原有分数相关吗？<br>`pa_correlation` | 正式论文对照<br>[Kim et al. · AAAI 2022 · Fig. 4 · PDF p. 6](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=6) | `dataset method f1 f1_pa` |
| 没有任何预测能力的均匀随机分数能在多长的异常段上获得高调整 F1？<br>`uniform_pa` | 正式论文对照<br>[Kim et al. · AAAI 2022 · Fig. 2 · PDF p. 3](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=3) | `design prevalence length threshold` |
| 窗口变长会怎样影响直接用输入大小打分的基线？<br>`window_fone` | 正式论文对照<br>[Kim et al. · AAAI 2022 · Fig. 5 · PDF p. 7](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7) | `dataset window f1` |
| 长区间和碎片化告警在同一条信号上如何对应？<br>`event_timeline` | 正式论文对照<br>[Huet et al. · KDD 2022 · Fig. 3 · PDF p. 6](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=6) | `step value truth trivial prediction threshold zoom_start zoom_stop` |
| 真实事件宽度增大时，只有一个告警点能达到多高的局部召回率？<br>`zone_scores` | 正式论文对照<br>[Huet et al. · KDD 2022 · Fig. 4 · PDF p. 9](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=9) | `proportion` |
| 点异常与持续异常在多条原始信号中是什么形状？<br>`series_examples` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Fig. 9 · PDF p. 19](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=19) | `dataset series channel step value truth` |
| 排名靠前的方法在不同序列上的表现是否集中？<br>`series_leaders` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Fig. 7 · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=9) | `dataset series method vus_pr` |
| 得分均值最高和在单条序列中更常靠前的是同一个模型吗？<br>`series_ranks` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Fig. 11 · PDF p. 26](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26) | `dataset series method vus_pr` |
| 同一组方法在单点、连续、单事件和多事件条件下如何变化？<br>`series_groups` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Fig. 12 · PDF p. 29](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=29) | `series method point_event sequence_event events vus_pr` |
| 序列的异常比例和某方法的 VUS-PR 有多强的线性关系？<br>`anomaly_ratio` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Figs. 13–14 · PDF p. 30](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=30) | `series method steps anomaly_steps vus_pr` |
| 微调后，提升是否在配对序列上普遍出现？<br>`vus_pair` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Fig. 16 · PDF p. 31](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=31) | `series baseline candidate baseline_vus candidate_vus` |
| 相同方法池和评估范围下平均耗时相差几个量级？<br>`series_runtime` | 正式论文对照<br>[Liu & Paparrizos · NeurIPS Datasets and Benchmarks 2024 · Appendix Fig. 17 · PDF p. 31](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=31) | `dataset series method device seconds` |
| 改变评价指标以后，检测方法在同类序列内的名次是否更稳定？<br>`rank_entropy` | 正式论文对照<br>[Paparrizos et al. · PVLDB 2022 · Fig. 11 · PDF p. 12](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf#page=12) | `dataset series method metric run value focus` |

## 长尾分布

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 训练频次很高时，增加样本对应的有效量是否趋于饱和？<br>`effective_n` | 正式论文对照<br>[Cui et al. · CVPR 2019 · Fig. 6 · PDF p. 7](https://arxiv.org/pdf/1901.05555#page=7) | `dataset class train_n` |
| 不同优化器下分类头权重大小是否随类别频次变化？<br>`weight_norm` | 正式论文对照<br>[Menon et al. · ICLR 2021 · Fig. 1 · PDF p. 4](https://arxiv.org/pdf/2007.07314#page=4) | `dataset optimizer run class train_n component weight` |
| 尾类错误是否更多流向特定头类？<br>`class_confusion` | 正式论文对照<br>[Zhu et al. · CVPR 2022 · Supplement Fig. 1 · PDF p. 16](https://arxiv.org/pdf/2207.09052#page=16) | `method id truth prediction` |
| 固定最大最小类频数之比后，改变头尾类别数会怎样？<br>`lt_grid` | 正式论文对照<br>[Aminbeidokhti et al. · NeurIPS 2025 · Fig. 1 · PDF p. 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf#page=2) | `rho eta method group accuracy` |
| 不同不平衡率下，对头尾结构取平均后的性能怎样？<br>`lt_average` | 正式论文对照<br>[Aminbeidokhti et al. · NeurIPS 2025 · Fig. 2 · PDF p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/6dddcff5b115b40c998a08fbd1cea4d7-Paper-Conference.pdf#page=5) | `rho eta method group accuracy` |
| 哪些频次组的测试样本需要更多专家？<br>`expert_usage` | 正式论文对照<br>[Wang et al. · ICLR 2021 · Fig. 6 · PDF p. 9](https://arxiv.org/pdf/2010.01809#page=9) | `id class train_n capacity used` |
| 预测概率是否向训练集头类偏斜？<br>`class_mass` | 正式论文对照<br>[Ren et al. · NeurIPS 2020 · Fig. 1 · PDF p. 6](https://proceedings.neurips.cc/paper_files/paper/2020/file/2ba61cc3a8f44143e1f2f13b2b729ab3-Paper.pdf#page=6) | `factor method class train_n test_n score_sum` |
| 重采样对头尾类和整体准确率的影响一致吗？<br>`class_accuracy` | 正式论文对照<br>[Shi et al. · NeurIPS 2023 · Fig. 4 · PDF p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/eeffa70bcbbd43f6bd067edebc6595e8-Paper-Conference.pdf#page=4) | `dataset method class correct total` |
| 不同训练类频次下，更换分类头与更换表征采样方式有何差别？<br>`head_sampler` | 正式论文对照<br>[Kang et al. · ICLR 2020 · Fig. 1 · PDF p. 6](https://arxiv.org/pdf/1910.09217#page=6) | `sampler head class train_n correct total` |
| 哪些尾部类别的召回率偏低？<br>`tail` | 通用改编<br>[Cao et al. · NeurIPS 2019 · Figs. 2, 4](https://arxiv.org/pdf/1906.07413)<br>[Kang et al. · ICLR 2020 · Fig. 2](https://arxiv.org/pdf/1910.09217) | `method group train_n test_n correct` |
| 头部、中部和尾部类中，哪组受益最多？<br>`shot` | 通用改编<br>[Kang et al. · ICLR 2020 · Fig. 1](https://arxiv.org/pdf/1910.09217) | `method group train_n test_n correct` |

## 图与文本

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 不同骨干为各少数类增加了多少节点？<br>`node_counts` | 正式论文对照<br>[Zhou & Gong · AAAI 2023 · Fig. 3 · PDF p. 7](https://ojs.aaai.org/index.php/AAAI/article/download/25622/25394#page=7) | `dataset architecture class labeled added` |
| 生成规模增加后 ROC-AUC 是否继续上升？<br>`scale_auc` | 正式论文对照<br>[Zhao et al. · WSDM 2021 · Fig. 3 · PDF p. 7](https://par.nsf.gov/servlets/purl/10249487#page=7) | `scale method repeat auc` |
| 固定采样率时，召回、真负率与精确率如何权衡？<br>`emco_gamma` | 正式论文对照<br>[Avela & Ilmonen · JMLR 2026 · Fig. 2 · PDF p. 16](https://jmlr.org/papers/volume27/24-0428/24-0428.pdf#page=16) | `text frequency category gamma repeat recall tnr precision sampling` |
| 各类标签数固定时，训练节点的位置是否改变加权 F1？<br>`topology_sweep` | 正式论文对照<br>[Chen et al. · NeurIPS 2021 · Fig. 5 · PDF p. 8](https://proceedings.neurips.cc/paper_files/paper/2021/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf#page=8) | `dataset method partition conflict weighted_f1` |
| 仅调整少数类间隔与同时调整全部类有何差别？<br>`graph_margin` | 正式论文对照<br>[Song et al. · ICML 2022 · Fig. 3 · PDF p. 8](https://proceedings.mlr.press/v162/song22a/song22a.pdf#page=8) | `dataset rho method repeat bacc f1` |

## 多标签与文本

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 按标签均匀抽取后，为什么头部标签仍被过采样？<br>`label_sampling` | 正式论文对照<br>[Wu et al. · ECCV 2020 · Fig. 5 · PDF p. 11](https://arxiv.org/pdf/2007.09654#page=11) | `dataset id label` |
| 稀有主题更常与哪些高频主题同时出现？<br>`text_cooccurrence` | 正式论文对照<br>[Huang et al. · EMNLP 2021 · Fig. 2 · PDF p. 2](https://aclanthology.org/2021.emnlp-main.643.pdf#page=2)<br>[Huang et al. · EMNLP 2021 · Fig. 3 · PDF p. 8](https://aclanthology.org/2021.emnlp-main.643.pdf#page=8) | `dataset id label [encoding]` |
| 大量负标签是否令模型过早偏向阴性？<br>`label_confidence` | 正式论文对照<br>[Ridnik et al. · ICCV 2021 · Fig. 4 · PDF p. 5](https://arxiv.org/pdf/2009.14119#page=5) | `method iteration positives negatives sum_positive sum_negative` |

## 半监督与偏移

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 分布校正和去除小概率项是否缓解伪标签头部偏差？<br>`soft_pseudo` | 正式论文对照<br>[Kim et al. · NeurIPS 2020 · Fig. 2 · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2020/file/a7968b4339a1b85b7dbdb362dc44f9c4-Paper.pdf#page=9) | `stage id truth label probability` |
| 不同标签先验偏移下，权重估计精度与目标域分类准确率如何随样本量变化？<br>`label_shift` | 正式论文对照<br>[Lipton et al. · ICML 2018 · Fig. 2 · PDF p. 6](https://proceedings.mlr.press/v80/lipton18a/lipton18a.pdf#page=6) | `alpha n method metric mean low high runs` |
| 有标签测试风险上升时，无偏 PU 训练估计是否已降至负值？<br>`pu_risk` | 正式论文对照<br>[Kiryo et al. · NeurIPS 2017 · Fig. 1 · PDF p. 4](https://proceedings.neurips.cc/paper/2017/file/7cce53cf90577442771720a370c3c723-Paper.pdf#page=4) | `model learner epoch prior pos_pos neg_neg pos_neg unl_neg test_pos test_neg` |
| 改变无标签集偏斜程度的效果是否取决于有标签样本量及其偏斜程度？<br>`ssl_grid` | 正式论文对照<br>[Guo et al. · ICML 2022 · Fig. 2 · PDF p. 7](https://proceedings.mlr.press/v162/guo22e/guo22e.pdf#page=7) | `n1 labeled_ir unlabeled_ir method accuracy` |
| 无标签分布从训练同向、均匀变为反向时，两种模型准确率如何变化？<br>`prior_path` | 正式论文对照<br>[Wei et al. · CVPR 2023 · Fig. 3 · PDF p. 7](https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf#page=7) | `method repeat ratio_num ratio_den accuracy` |
| 当无标签分布反向时，哪些真实类别在测试时被系统性混淆？<br>`ssl_test` | 正式论文对照<br>[Wei et al. · CVPR 2023 · Appendix Fig. 7 · PDF p. 12](https://palm.seu.edu.cn/weit/paper/CVPR2023_ACR.pdf#page=12) | `setting method id truth prediction` |
| 正类只有一种时，不使用元学习的方法在训练过程中如何变化？<br>`pu_f1` | 正式论文对照<br>[Su et al. · IJCAI 2021 · Fig. 2 · PDF p. 6](https://www.ijcai.org/proceedings/2021/0412.pdf#page=6) | `positive method trial epoch tp fp fn test_n` |
| 加入元学习的 PU 方法在三种正类定义下表现是否稳定？<br>`pu_meta_f1` | 正式论文对照<br>[Su et al. · IJCAI 2021 · Fig. 3 · PDF p. 6](https://www.ijcai.org/proceedings/2021/0412.pdf#page=6) | `positive method trial epoch tp fp fn test_n` |

## 开放集与异常

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 已知头尾类和训练从未出现的类别分别受益多少？<br>`open_gain` | 正式论文对照<br>[Liu et al. · CVPR 2019 · Fig. 6 · PDF p. 6](https://arxiv.org/pdf/1904.05160#page=6) | `class train_n base_f1 method_f1` |
| 当训练异常中有更多已知标签时，半监督和监督方法分别受益多少？<br>`anomaly_labels` | 正式论文对照<br>[Han et al. · NeurIPS · Datasets and Benchmarks 2022 · Fig. 4(b) · PDF p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/cf93972b116ca5268827d575f2cc226b-Paper-Datasets_and_Benchmarks.pdf#page=7) | `dataset method regime labeled repeat auroc` |
| 已知类被误拒与未知样本被误收，分别集中在哪些类？<br>`ood_errors` | 正式论文对照<br>[Liu et al. · NeurIPS 2024 · Fig. 1(a) · PDF p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf#page=2) | `method label train_n id_rejected ood_accepted` |
| 输入适应算法的真实分布外样本占比如何影响平均检测 AUC？<br>`ood_adapt` | 正式论文对照<br>[Miao et al. · NeurIPS 2024 · Fig. 3 · PDF p. 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/ee657707107aa886da19ef6c4b311975-Paper-Conference.pdf#page=10) | `method ood_set ood_fraction auc` |

## 不平衡回归

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 在相同标签频数下，连续目标误差与训练支持度的关系是否不同？<br>`label_error` | 正式论文对照<br>[Yang et al. · ICML 2021 · Fig. 2 · PDF p. 3](https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=3) | `bin train_n categorical_error continuous_error categorical_n continuous_n` |
| 训练偏态是否在预测的二维边缘分布中重现？<br>`target_surface` | 正式论文对照<br>[Ren et al. · CVPR 2022 · Fig. 3 · PDF p. 6](https://arxiv.org/pdf/2203.16427#page=6) | `series id y1 y2` |
| 年龄相隔较远的稀疏区是否出现异常相似的特征统计量？<br>`feature_cosine` | 正式论文对照<br>[Yang et al. · ICML 2021 · Fig. 4 · PDF p. 4](https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=4) | `age train_n component mean variance` |
| 训练中间缺失的目标值和两端未见的目标值，误差改善是否不同？<br>`dir_zero_gain` | 正式论文对照<br>[Yang et al. · ICML 2021 · Fig. 7 · PDF p. 7](https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=7) | `target train_n test_n baseline_abs proposed_abs` |
| 相同 SQINV 重加权下，RankSim 相对 LDS + FDS 在哪些目标区间反而变差？<br>`rank_zero_gain` | 正式论文对照<br>[Gong et al. · ICML 2022 · Fig. 5 · PDF p. 8](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8) | `target train_n test_n baseline_abs proposed_abs` |
| 训练不平衡后，邻居在标签空间与特征空间的相对次序还一致吗？<br>`rank_matrices` | 正式论文对照<br>[Gong et al. · ICML 2022 · Fig. 3 · PDF p. 8](https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8) | `regime model batch id target vector` |

## 数据流与漂移

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 突变或渐变后，正负类召回分别何时恢复？<br>`online_recall` | 正式论文对照<br>[Wang et al. · IEEE TKDE 2015 · Fig. 1 · PDF p. 10](https://pure-oai.bham.ac.uk/ws/files/17789377/Wang_Resampling_based_ensemble_methods_IEEE_Transactions_Knowledge_Data_Engineering_2014.pdf#page=10) | `scenario method repeat step truth prediction` |
| 不同漂移场景下，是否有类别的局部召回率跌至零？<br>`stream_gmean` | 研讨会补充<br>[Lipska & Stefanowski · LIDTA · Workshop 2022 · Figs. 1–2 · PDF p. 8](https://proceedings.mlr.press/v183/lipska22a/lipska22a.pdf#page=8) | `scenario method step class recall` |
| 不知道真实漂移时刻时，两类召回的平衡表现怎样随时间改变？<br>`decayed_gmean` | 正式论文对照<br>[Wang et al. · IEEE TNNLS 2018 · Fig. 3 · PDF p. 17](https://pure-oai.bham.ac.uk/ws/files/58275152/Wang_et_al_2018_A_systematic_study_of_online_class_imbalance_IEEE_Transactions_on_Neural_Networks_and_Learning_Systems.pdf#page=17) | `dataset method repeat step truth prediction` |

## 局部失败与集成

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 少量训练支持的叶子覆盖了多少测试样本，又承担了多少错误？<br>`rule_coverage` | 正式论文对照<br>[Weiss · ICML 1995 · Fig. 1 · PDF p. 4](https://storm.cis.fordham.edu/gweiss/papers/ml95.pdf#page=4) | `repeat rule train_correct test_n errors` |
| 成员一致性较低时，三个性能指标是否仍然可接受？<br>`kappa_plane` | 正式论文对照<br>[Zhao et al. · Neurocomputing 2026 · Fig. 11 · PDF p. 28](https://doi.org/10.1016/j.neucom.2026.133891) | `dataset method point kappa auc gmean f1` |
| 训练正确覆盖量很小的规则承接了多少留出样本，错了多少？<br>`disjunct_bins` | 正式论文对照<br>[Weiss & Hirsh · AAAI 2000 · Fig. 1 · PDF p. 2](https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2) | `fold rule train_correct test_n errors` |
| 错误相对正确预测，是否更集中于低覆盖规则？<br>`error_concentration` | 正式论文对照<br>[Weiss & Hirsh · AAAI 2000 · Fig. 2 · PDF p. 2](https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2) | `fold rule train_correct test_n errors` |
| 哪类少数样本占比上升时，某种采样方法的相对排名会改善或变差？<br>`type_ranks` | 正式论文对照<br>[Koziarski · Pattern Recognition 2020 · Fig. 6 · PDF p. 12](https://arxiv.org/pdf/1906.00452#page=12) | `dataset classifier method fold metric value scope safe borderline rare outlier` |

## 长尾生成

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 生成样本的类别覆盖趋向均衡时，质量指标是否也改善？<br>`generated_mix` | 正式论文对照<br>[Rangwani et al. · UAI 2021 · Fig. 1 · PDF p. 2](https://proceedings.mlr.press/v161/rangwani21a/rangwani21a.pdf#page=2) | `series class count fid` |
| 在头类和尾类的低密度区，两种得分模型分别在哪里偏离目标？<br>`diffusion_field` | 正式论文对照<br>[Das et al. · NeurIPS 2025 · Fig. 1 · PDF p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf#page=9) | `group time x density target_score mutual_score vanilla_score` |

## 推荐与曝光

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 少数热门物品集中了多大比例的用户反馈？<br>`popularity` | 正式论文对照<br>[Boratto et al. · Information Processing & Management 2021 · Fig. 1 · PDF p. 3](https://arxiv.org/pdf/2006.04275#page=3) | `dataset item ratings` |
| 热度是在相邻时间段突变，还是长期逐步偏离起初的分布？<br>`item_drift` | 正式论文对照<br>[Zhang et al. · SIGIR 2021 · Fig. 2 · PDF p. 3](https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=3) | `dataset stage item interactions` |
| 推荐算法给热门物品的份额，是否比其训练交互份额更高？<br>`recommendation_rate` | 正式论文对照<br>[Zhang et al. · SIGIR 2021 · Fig. 4 · PDF p. 7](https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=7) | `dataset method item train_n recommended` |
| 推荐结果与纯热门榜有多相似，截断位置改变后结论是否变化？<br>`item_overlap` | 正式论文对照<br>[Zheng et al. · WWW 2021 · Fig. 5(a) · PDF p. 9](https://fi.ee.tsinghua.edu.cn/~gaochen/papers/WWW2021-DICE.pdf#page=9) | `user method rank item` |

## 主动学习

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 有限的标注预算下，每类等权的识别表现如何变化？<br>`query_accuracy` | 正式论文对照<br>[Zhang et al. · ICML 2022 · Fig. 4 · PDF p. 8](https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8) | `scenario method run budget label support correct` |
| 花费同样的标注预算，实际发现了多少目标类样本？<br>`query_yield` | 正式论文对照<br>[Zhang et al. · ICML 2022 · Fig. 5 · PDF p. 8](https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8) | `method run budget added_in` |
| 查询标签被污染时，相同的标签预算能达到怎样的平衡准确率？<br>`query_noise` | 正式论文对照<br>[Nuggehalli et al. · ICML 2025 · Fig. 6 · PDF p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nuggehalli25a/nuggehalli25a.pdf#page=8) | `noise method run budget label support correct` |
| 主动学习的总体变化由哪些训练频次段贡献？<br>`query_tail` | 正式论文对照<br>[Nuggehalli et al. · ICML 2025 · Fig. 7 · PDF p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/nuggehalli25a/nuggehalli25a.pdf#page=9) | `method class_index train_n correct total` |

## 文本与长尾

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 给定完整词表，有多少标签只出现过几次，多少从未出现？<br>`label_inventory` | 正式论文对照<br>[Rios & Kavuluru · EMNLP 2018 · Fig. 1 · PDF p. 1](https://aclanthology.org/D18-1352.pdf#page=1) | `label count` |
| 仅在训练中出现 1 至 5 次的标签内排序，文档真标签排在多靠前？<br>`fewshot_recall` | 正式论文对照<br>[Rios & Kavuluru · EMNLP 2018 · Fig. 3 · PDF p. 8](https://aclanthology.org/D18-1352.pdf#page=8) | `doc method label train_n truth score` |

## 长尾生成与评估

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 生成质量改善覆盖哪些类别，平滑后的趋势会不会遮住退化？<br>`fid_gain` | 正式论文对照<br>[Qin et al. · CVPR 2023 · Fig. 4 · PDF p. 6](https://arxiv.org/pdf/2305.00562v2#page=6) | `class_index train_n ddpm_fid cbdm_fid` |
| 正则化过强或过弱时，两个生成指标是否同向变化？<br>`diffusion_weight` | 正式论文对照<br>[Qin et al. · CVPR 2023 · Fig. 5 · PDF p. 8](https://arxiv.org/pdf/2305.00562v2#page=8) | `tau_ratio generated_n fid inception` |
| 增加分类器无关引导强度时，DDPM 与 CBDM 如何权衡两项指标？<br>`guidance_curve` | 正式论文对照<br>[Qin et al. · CVPR 2023 · Fig. 6 · PDF p. 8](https://arxiv.org/pdf/2305.00562v2#page=8) | `method omega generated_n fid inception` |
| 对稀有类别生成的图像，与该类平衡参考样本的分布差多少？<br>`fid_by_class` | 正式论文对照<br>[Rodriguez et al. · NeurIPS 2025 · Fig. 3 · PDF p. 9](https://arxiv.org/pdf/2506.15933v2#page=9) | `method label real_n generated_n fid` |
| 训练更久会改善还是损害少样本子集的生成质量？<br>`fid_progress` | 正式论文对照<br>[Khorram et al. · CVPR 2024 · Fig. 2（上方曲线） · PDF p. 4](https://arxiv.org/pdf/2402.17065v2#page=4) | `method reals fid_fs subset real_per_class` |

## 子群偏移

| 问题与模板 | 依据 | CSV 表头 |
|---|---|---|
| 哪些数据集存在属性与标签相关、属性不均、类别不均或训练未见组合？<br>`shift_profile` | 正式论文对照<br>[Yang et al. · ICML 2023 · Fig. 2 · PDF p. 5](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5) | `dataset attribute label train_n test_n [unseen]` |
| 不同方法在哪类偏移下会降低最差组或指定测试指标的表现？<br>`worst_gain` | 正式论文对照<br>[Yang et al. · ICML 2023 · Fig. 1 · PDF p. 5](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5) | `dataset shift method measure score_pct error_type error_pp` |
| 平衡表征训练和只平衡分类头，哪个环节在不同偏移下更有帮助？<br>`stage_balance` | 正式论文对照<br>[Yang et al. · ICML 2023 · Fig. 3 · PDF p. 6](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6) | `[dataset] shift representation classifier_rule wga_pct [scope]` |

由 `scripts/catalogue.py` 从 atlas.json 生成，修改图源后需同步更新。
