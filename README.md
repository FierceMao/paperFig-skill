<div align="center">

# paperFig Skill

### Choose a figure that answers your research question.

**Give Codex an experiment question or a CSV. Look up the figure and calculation in a paper, then plot your data as PDF, SVG and PNG.**

**English** · [简体中文](README.zh-CN.md)

<p>
  <img src="https://img.shields.io/badge/Agent-Codex-006D63?style=flat-square" alt="Codex Skill">
  <img src="https://img.shields.io/badge/Python-3.10%2B-376A9A?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Gallery-Offline%20HTML-26776C?style=flat-square" alt="Offline HTML">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-80591C?style=flat-square" alt="MIT License"></a>
</p>

<table width="100%">
  <tr>
    <td width="25%" align="center"><strong>Choose</strong><br><sub>What data do I need?</sub></td>
    <td width="25%" align="center"><strong>Check the paper</strong><br><sub>How is it calculated?</sub></td>
    <td width="25%" align="center"><strong>Restyle</strong><br><sub>How do I match other figures?</sub></td>
    <td width="25%" align="center"><strong>Verify</strong><br><sub>Do the numbers agree?</sub></td>
  </tr>
</table>

[Examples](#examples) · [More previews](#more-previews) · [Quick start](#quick-start) · [Your data](#your-data) · [Styling](#styling) · [Source checks](#source-checks) · [Development](#development)

[**Browse all 231 previews**](examples/previews/README.md) · [Find a paper or a question](skills/paperfig-skill/references/catalogue.md)

</div>

## Examples

**Did oversampling make the minority class easier to recognize?** Inspect the generated points, check what the fitted model predicts, evaluate held-out scores and compare methods across datasets. These four DEMOs show different inputs, not four results from one experiment.

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Which points were generated?</strong><br>
<a href="examples/previews/chre_samples.png"><img src="examples/previews/chre_samples.png" alt="Which points were generated?" width="100%"></a><br>
<code>chre_samples</code> · <sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">Zhao et al. · Fig. 4</a></sub><br>
Compare the original and resampled sets on shared axes. Dark blue stars mark synthetic points.
</td>
<td width="50%" align="center" valign="top">
<strong>Did the classifier change its decisions?</strong><br>
<a href="examples/previews/boundary.png"><img src="examples/previews/boundary.png" alt="Did the classifier change its decisions?" width="100%"></a><br>
<code>boundary</code> · <sub>Adapted from <a href="https://arxiv.org/pdf/1106.1813">Chawla et al. · Fig. 3</a></sub><br>
Scores on a shared grid locate the model’s 0.5 contour.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>What does higher recall cost?</strong><br>
<a href="examples/previews/paired_roc_pr.png"><img src="examples/previews/paired_roc_pr.png" alt="What does higher recall cost?" width="100%"></a><br>
<code>paired_roc_pr</code> · <sub><a href="https://mark.goadrich.com/articles/davisgoadrichpr.pdf#page=2">Davis & Goadrich · Fig. 1</a></sub><br>
Both views use one ranking and update tied scores together.
</td>
<td width="50%" align="center" valign="top">
<strong>Which rank differences clear the threshold?</strong><br>
<a href="examples/previews/posthoc_pair.png"><img src="examples/previews/posthoc_pair.png" alt="Which rank differences clear the threshold?" width="100%"></a><br>
<code>posthoc_pair</code> · <sub><a href="https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf#page=16">Demšar · Fig. 1(a,b)</a></sub><br>
The top compares all pairs; the bottom uses one fixed control.
</td>
</tr>
</table>

*Figure 1. Sampling, decisions, predictions and ranks. Point locations alone cannot establish a better decision boundary. A mean rank can hide losses on individual datasets. The two critical-difference diagrams follow the paper’s different tests and significance levels.*

## More previews

**231 recipes, 27 overlapping topics, 97 public papers.** There are 213 journal or conference recipes, one workshop recipe, and 17 adaptations. The sources include statistical methodology. Each source-specific entry records the figure, measurement and layout, separating implementation choices from reported details.

Expand a question to see the other 52 examples. Click an image for full size or follow its source. **All previews use synthetic data, not published results.**

<details>
<summary><strong>Oversampling: which points move and which must stay fixed?</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Where do points land when the region changes?</strong><br>
<a href="examples/previews/rb_regions.png"><img src="examples/previews/rb_regions.png" alt="Where do points land when the region changes?" width="100%"></a><br>
<code>rb_regions</code> · <sub><a href="https://arxiv.org/pdf/2105.04009#page=8">Koziarski et al. · Fig. 5</a></sub><br>
Keep the training set and radii fixed; compare low, equal and high potential.
</td>
<td width="50%" align="center" valign="top">
<strong>What did cleaning and generation each change?</strong><br>
<a href="examples/previews/mc_binary.png"><img src="examples/previews/mc_binary.png" alt="What did cleaning and generation each change?" width="100%"></a><br>
<code>mc_binary</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=7">Koziarski et al. · Fig. 2</a></sub><br>
Sum shifts at the initial positions, then overlay generated points with their own IDs.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>How is a multiclass sample split and restored?</strong><br>
<a href="examples/previews/mc_decomposition.png"><img src="examples/previews/mc_decomposition.png" alt="How is a multiclass sample split and restored?" width="100%"></a><br>
<code>mc_decomposition</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=7">Koziarski et al. · Fig. 3</a></sub><br>
Follow one target class. Only selected members of larger classes may move.
</td>
<td width="50%" align="center" valign="top">
<strong>How far are new points from the training set?</strong><br>
<a href="examples/previews/phoneme_diversity.png"><img src="examples/previews/phoneme_diversity.png" alt="How far are new points from the training set?" width="100%"></a><br>
<code>phoneme_diversity</code> · <sub><a href="https://raw.githubusercontent.com/mlresearch/v300/main/assets/sakho26a/sakho26a.pdf#page=17">Sakho et al. · Fig. 2</a></sub><br>
Compare with a disjoint reference sample and average the per-trial ratios.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Comparing runtime, parameters, noise and ranks</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>What does better balanced accuracy cost?</strong><br>
<a href="examples/previews/climb_bac_time.png"><img src="examples/previews/climb_bac_time.png" alt="What does better balanced accuracy cost?" width="100%"></a><br>
<code>climb_bac_time</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=21">Liu et al. · Fig. 7</a></sub><br>
Compare training seconds across four imbalance levels. Dashed lines mark the baseline.
</td>
<td width="50%" align="center" valign="top">
<strong>Which settings were actually tested?</strong><br>
<a href="examples/previews/simple_sweep.png"><img src="examples/previews/simple_sweep.png" alt="Which settings were actually tested?" width="100%"></a><br>
<code>simple_sweep</code> · <sub><a href="https://arxiv.org/pdf/2503.03418#page=10">Kachan et al. · Figs. 6–7</a></sub><br>
Plot feasible clique sizes only. Each dashed line is SMOTE at the same neighbor count.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>What if label noise affects more classes?</strong><br>
<a href="examples/previews/mc_affected.png"><img src="examples/previews/mc_affected.png" alt="What if label noise affects more classes?" width="100%"></a><br>
<code>mc_affected</code> · <sub><a href="https://arxiv.org/pdf/2004.03406#page=15">Koziarski et al. · Fig. 8</a></sub><br>
Average five nonzero noise rates for each metric. Lower confusion entropy is better.
</td>
<td width="50%" align="center" valign="top">
<strong>Which differences were not detected?</strong><br>
<a href="examples/previews/simple_fone.png"><img src="examples/previews/simple_fone.png" alt="Which differences were not detected?" width="100%"></a><br>
<code>simple_fone</code> · <sub><a href="https://arxiv.org/pdf/2503.03418#page=7">Kachan et al. · Figs. 4–5</a></sub><br>
Recompute ranks and tests on simulated F1. A bar means no pair passed the adjusted threshold, not equivalence.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Difficult minority examples, low coverage and noise</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Minority neighborhoods</strong><br>
<a href="examples/previews/minority_types.png"><img src="examples/previews/minority_types.png" alt="Minority neighborhoods" width="100%"></a><br>
<code>minority_types</code> · <sub><a href="https://arxiv.org/pdf/1906.00452#page=4">Koziarski · Fig. 2</a></sub><br>
Count same-class neighbors after excluding the query itself.
</td>
<td width="50%" align="center" valign="top">
<strong>Are errors concentrated in small rules?</strong><br>
<a href="examples/previews/error_concentration.png"><img src="examples/previews/error_concentration.png" alt="Are errors concentrated in small rules?" width="100%"></a><br>
<code>error_concentration</code> · <sub><a href="https://cdn.aaai.org/AAAI/2000/AAAI00-102.pdf#page=2">Weiss & Hirsh · Fig. 2</a></sub><br>
Compare cumulative errors and correct predictions in training-coverage order.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Whose contribution changes with noise?</strong><br>
<a href="examples/previews/noise_kde.png"><img src="examples/previews/noise_kde.png" alt="Whose contribution changes with noise?" width="100%"></a><br>
<code>noise_kde</code> · <sub><a href="https://doi.org/10.1016/j.patcog.2025.111553">Zhao et al. · Fig. 7</a></sub><br>
Use logged label flips, not apparent outliers, to identify corrupted cases.
</td>
<td width="50%" align="center" valign="top">
<strong>Does the pattern hold across classifiers?</strong><br>
<a href="examples/previews/win_stack.png"><img src="examples/previews/win_stack.png" alt="Does the pattern hold across classifiers?" width="100%"></a><br>
<code>win_stack</code> · <sub><a href="https://doi.org/10.1016/j.neucom.2026.133891">Zhao et al. · Fig. 6</a></sub><br>
Count wins, ties and losses from a fixed perspective. A missing pair is not a tie.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Recognition, rejection and decision costs</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Which classes are confused?</strong><br>
<a href="examples/previews/class_confusion.png"><img src="examples/previews/class_confusion.png" alt="Which classes are confused?" width="100%"></a><br>
<code>class_confusion</code> · <sub><a href="https://arxiv.org/pdf/2207.09052#page=16">Zhu et al. · Supplement Fig. 1</a></sub><br>
Normalize rows by true-class support and align labels across models.
</td>
<td width="50%" align="center" valign="top">
<strong>False rejection or false acceptance?</strong><br>
<a href="examples/previews/ood_errors.png"><img src="examples/previews/ood_errors.png" alt="False rejection or false acceptance?" width="100%"></a><br>
<code>ood_errors</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c554c1305b8f4f993db4738a9c633d14-Paper-Conference.pdf#page=2">Liu et al. · Fig. 1(a)</a></sub><br>
Count rejected known examples by truth and accepted unknowns by prediction.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>When does the preferred classifier change?</strong><br>
<a href="examples/previews/cost_difference.png"><img src="examples/previews/cost_difference.png" alt="When does the preferred classifier change?" width="100%"></a><br>
<code>cost_difference</code> · <sub><a href="https://nrc-publications.canada.ca/eng/view/accepted/?id=b5356640-4abf-4fb7-b55b-1ee4e7765a5b#page=35">Drummond & Holte · Figs. 19–20</a></sub><br>
Paired predictions give pointwise intervals for the cost difference.
</td>
<td width="50%" align="center" valign="top">
<strong>Which training stage should be balanced?</strong><br>
<a href="examples/previews/stage_balance.png"><img src="examples/previews/stage_balance.png" alt="Which training stage should be balanced?" width="100%"></a><br>
<code>stage_balance</code> · <sub><a href="https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=6">Yang et al. · Fig. 3</a></sub><br>
Rows represent feature training, columns classifier training. Compare worst-group accuracy by shift.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Graphs, text, federated data and multiple labels</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Same label counts, different topology?</strong><br>
<a href="examples/previews/topology_sweep.png"><img src="examples/previews/topology_sweep.png" alt="Same label counts, different topology?" width="100%"></a><br>
<code>topology_sweep</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2021/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf#page=8">Chen et al. · Fig. 5</a></sub><br>
Compare weighted F1 at different levels of conflict with label counts held fixed.
</td>
<td width="50%" align="center" valign="top">
<strong>Which labels occur together?</strong><br>
<a href="examples/previews/text_cooccurrence.png"><img src="examples/previews/text_cooccurrence.png" alt="Which labels occur together?" width="100%"></a><br>
<code>text_cooccurrence</code> · <sub><a href="https://aclanthology.org/2021.emnlp-main.643.pdf#page=2">Huang et al. · Figs. 2–3</a></sub><br>
Count documents. The color transform reveals weak co-occurrence without changing probabilities.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>What does each client see?</strong><br>
<a href="examples/previews/client_counts.png"><img src="examples/previews/client_counts.png" alt="What does each client see?" width="100%"></a><br>
<code>client_counts</code> · <sub><a href="https://proceedings.mlr.press/v162/zhang22p/zhang22p.pdf#page=6">Zhang et al. · Fig. 4</a></sub><br>
Compare two partitions using observed client-by-class counts.
</td>
<td width="50%" align="center" valign="top">
<strong>Does balancing labels balance examples?</strong><br>
<a href="examples/previews/label_sampling.png"><img src="examples/previews/label_sampling.png" alt="Does balancing labels balance examples?" width="100%"></a><br>
<code>label_sampling</code> · <sub><a href="https://arxiv.org/pdf/2007.09654#page=11">Wu et al. · Fig. 5</a></sub><br>
Multi-label examples have several routes into the sample. Inspect the resulting variation.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Instance segmentation, pixel frequency and lesion masks</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>What changes in a larger evaluation subset?</strong><br>
<a href="examples/previews/subset_mix.png"><img src="examples/previews/subset_mix.png" alt="What changes in a larger evaluation subset?" width="100%"></a><br>
<code>subset_mix</code> · <sub><a href="https://arxiv.org/pdf/1908.03195#page=11">Gupta et al. · Appendix Fig. 12</a></sub><br>
Freeze groups on the training set and measure the mix among observed classes.
</td>
<td width="50%" align="center" valign="top">
<strong>Which low-frequency pixel classes improve?</strong><br>
<a href="examples/previews/pixel_tail.png"><img src="examples/previews/pixel_tail.png" alt="Which low-frequency pixel classes improve?" width="100%"></a><br>
<code>pixel_tail</code> · <sub><a href="https://arxiv.org/pdf/2306.02061#page=7">Wang et al. · Fig. 3</a></sub><br>
The bars use all valid training pixels. The inset compares IoU for preselected classes.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Does the boundary term depend on the base loss?</strong><br>
<a href="examples/previews/validation_dice.png"><img src="examples/previews/validation_dice.png" alt="Does the boundary term depend on the base loss?" width="100%"></a><br>
<code>validation_dice</code> · <sub><a href="https://arxiv.org/pdf/1812.07032#page=13">Kervadec et al. · Fig. 3</a></sub><br>
Two datasets share the same vertical scale, with validation fluctuations intact.
</td>
<td width="50%" align="center" valign="top">
<strong>How many target examples did labeling uncover?</strong><br>
<a href="examples/previews/query_yield.png"><img src="examples/previews/query_yield.png" alt="How many target examples did labeling uncover?" width="100%"></a><br>
<code>query_yield</code> · <sub><a href="https://proceedings.mlr.press/v162/zhang22k/zhang22k.pdf#page=8">Zhang et al. · Fig. 5</a></sub><br>
Accumulate new discoveries within each run before aligning labeling budgets.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Imaging: what changes when the metric changes?</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Can a high Dice score hide missed objects?</strong><br>
<a href="examples/previews/mask_hits.png"><img src="examples/previews/mask_hits.png" alt="Can a high Dice score hide missed objects?" width="100%"></a><br>
<code>mask_hits</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5">Reinke et al. · Fig. 3</a></sub><br>
Compare pixel overlap with the number of distinct objects hit.
</td>
<td width="50%" align="center" valign="top">
<strong>Why can one set of boxes yield four AP values?</strong><br>
<a href="examples/previews/ap_ties.png"><img src="examples/previews/ap_ties.png" alt="Why can one set of boxes yield four AP values?" width="100%"></a><br>
<code>ap_ties</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">Reinke et al. · Fig. 6(a)</a></sub><br>
Keep matches fixed. Vary tie handling and integration separately.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Should each image or each patient count equally?</strong><br>
<a href="examples/previews/patient_means.png"><img src="examples/previews/patient_means.png" alt="Should each image or each patient count equally?" width="100%"></a><br>
<code>patient_means</code> · <sub><a href="https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=8">Reinke et al. · Fig. 6(b)</a></sub><br>
Patients with more scans receive more weight in the image average.
</td>
<td width="50%" align="center" valign="top">
<strong>Which small regions were missed?</strong><br>
<a href="examples/previews/mask_overlay.png"><img src="examples/previews/mask_overlay.png" alt="Which small regions were missed?" width="100%"></a><br>
<code>mask_overlay</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=17">Liu et al. · Fig. 5</a></sub><br>
Align masks and outlines on synthetic slices. Scores describe only the displayed slice.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Segmentation: small regions and shrinking training sets</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Which loss works well on each task?</strong><br>
<a href="examples/previews/region_radar.png"><img src="examples/previews/region_radar.png" alt="Which loss works well on each task?" width="100%"></a><br>
<code>region_radar</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=3">Liu et al. · Fig. 1</a></sub><br>
Read the scores on each labeled scale, not the polygon areas.
</td>
<td width="50%" align="center" valign="top">
<strong>What does a wrong foreground fraction cost?</strong><br>
<a href="examples/previews/region_penalties.png"><img src="examples/previews/region_penalties.png" alt="What does a wrong foreground fraction cost?" width="100%"></a><br>
<code>region_penalties</code> · <sub><a href="https://arxiv.org/pdf/2104.08717#page=10">Liu et al. · Fig. 2</a></sub><br>
Fix the target fraction. Compare four terms and check sums versus means.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>How do foreground scores move with less training data?</strong><br>
<a href="examples/previews/voxel_shift.png"><img src="examples/previews/voxel_shift.png" alt="How do foreground scores move with less training data?" width="100%"></a><br>
<code>voxel_shift</code> · <sub><a href="https://arxiv.org/pdf/2102.10365#page=5">Li et al. · Fig. 3</a></sub><br>
Group by true class. The right panel plots test minus training means.
</td>
<td width="50%" align="center" valign="top">
<strong>Where do foreground and background overlap?</strong><br>
<a href="examples/previews/voxel_intensity.png"><img src="examples/previews/voxel_intensity.png" alt="Where do foreground and background overlap?" width="100%"></a><br>
<code>voxel_intensity</code> · <sub><a href="https://arxiv.org/pdf/2102.10365#page=16">Li et al. · Fig. 10</a></sub><br>
Normalize each class on shared bins. A single channel cannot establish joint separability.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Continuous targets, changing streams and exposure</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Are rare regression targets harder?</strong><br>
<a href="examples/previews/label_error.png"><img src="examples/previews/label_error.png" alt="Are rare regression targets harder?" width="100%"></a><br>
<code>label_error</code> · <sub><a href="https://proceedings.mlr.press/v139/yang21m/yang21m.pdf#page=3">Yang et al. · Fig. 2</a></sub><br>
Align training frequencies without equating classification and regression error units.
</td>
<td width="50%" align="center" valign="top">
<strong>Does the representation preserve target neighborhoods?</strong><br>
<a href="examples/previews/rank_matrices.png"><img src="examples/previews/rank_matrices.png" alt="Does the representation preserve target neighborhoods?" width="100%"></a><br>
<code>rank_matrices</code> · <sub><a href="https://proceedings.mlr.press/v162/gong22a/gong22a.pdf#page=8">Gong et al. · Fig. 3</a></sub><br>
Rank inside each test batch before averaging corresponding entries.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>How long does recovery take?</strong><br>
<a href="examples/previews/decayed_gmean.png"><img src="examples/previews/decayed_gmean.png" alt="How long does recovery take?" width="100%"></a><br>
<code>decayed_gmean</code> · <sub><a href="https://pure-oai.bham.ac.uk/ws/files/58275152/Wang_et_al_2018_A_systematic_study_of_online_class_imbalance_IEEE_Transactions_on_Neural_Networks_and_Learning_Systems.pdf#page=17">Wang et al. · Fig. 3</a></sub><br>
Predict before updating and discount older observations.
</td>
<td width="50%" align="center" valign="top">
<strong>A temporary change or a sustained shift?</strong><br>
<a href="examples/previews/item_drift.png"><img src="examples/previews/item_drift.png" alt="A temporary change or a sustained shift?" width="100%"></a><br>
<code>item_drift</code> · <sub><a href="https://hexiangnan.github.io/papers/sigir21-PDA.pdf#page=3">Zhang et al. · Fig. 2</a></sub><br>
Contrast adjacent periods with divergence from the first period.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Missing labels, new classes and generative models</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>What if negative labels are unavailable?</strong><br>
<a href="examples/previews/pu_risk.png"><img src="examples/previews/pu_risk.png" alt="What if negative labels are unavailable?" width="100%"></a><br>
<code>pu_risk</code> · <sub><a href="https://proceedings.neurips.cc/paper/2017/file/7cce53cf90577442771720a370c3c723-Paper.pdf#page=4">Kiryo et al. · Fig. 1</a></sub><br>
Compare PN, uPU and nnPU risks and identify exactly which term is clipped.
</td>
<td width="50%" align="center" valign="top">
<strong>Are the labeled and unlabeled splits similarly skewed?</strong><br>
<a href="examples/previews/ssl_grid.png"><img src="examples/previews/ssl_grid.png" alt="Are the labeled and unlabeled splits similarly skewed?" width="100%"></a><br>
<code>ssl_grid</code> · <sub><a href="https://proceedings.mlr.press/v162/guo22e/guo22e.pdf#page=7">Guo et al. · Fig. 2</a></sub><br>
Vary imbalance in labeled and unlabeled data separately.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>What happens as classes arrive?</strong><br>
<a href="examples/previews/incremental.png"><img src="examples/previews/incremental.png" alt="What happens as classes arrive?" width="100%"></a><br>
<code>incremental</code> · <sub><a href="https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136930486.pdf#page=9">Liu et al. · Fig. 4</a></sub><br>
Average over seen classes per stage. Joint training supplies an endpoint only.
</td>
<td width="50%" align="center" valign="top">
<strong>Where is the diffusion score inaccurate?</strong><br>
<a href="examples/previews/diffusion_field.png"><img src="examples/previews/diffusion_field.png" alt="Where is the diffusion score inaccurate?" width="100%"></a><br>
<code>diffusion_field</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2025/file/9ff5493d7d4a4b4002d67738237abd5b-Paper-Conference.pdf#page=9">Das et al. · Fig. 1</a></sub><br>
Compare squared errors against a known score on a shared time and state grid.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Rare events: did the detector find a point or a whole event?</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Do fragmented alarms count the same?</strong><br>
<a href="examples/previews/range_scores.png"><img src="examples/previews/range_scores.png" alt="Do fragmented alarms count the same?" width="100%"></a><br>
<code>range_scores</code> · <sub><a href="https://proceedings.neurips.cc/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf#page=6">Tatbul et al. · Fig. 3</a></sub><br>
Contrast point and event precision, recall and F1.
</td>
<td width="50%" align="center" valign="top">
<strong>Does F1 hold up at higher coverage?</strong><br>
<a href="examples/previews/pa_sweep.png"><img src="examples/previews/pa_sweep.png" alt="Does F1 hold up at higher coverage?" width="100%"></a><br>
<code>pa_sweep</code> · <sub><a href="https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf#page=7">Kim et al. · Fig. 6</a></sub><br>
Hold the score thresholds fixed and vary the rule for filling events.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Which time steps did a rule miss?</strong><br>
<a href="examples/previews/event_timeline.png"><img src="examples/previews/event_timeline.png" alt="Which time steps did a rule miss?" width="100%"></a><br>
<code>event_timeline</code> · <sub><a href="https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=6">Huet et al. · Fig. 3</a></sub><br>
Align the signal, labels, rule and predictions on the same timeline.
</td>
<td width="50%" align="center" valign="top">
<strong>Do the mean score and mean rank agree?</strong><br>
<a href="examples/previews/series_ranks.png"><img src="examples/previews/series_ranks.png" alt="Do the mean score and mean rank agree?" width="100%"></a><br>
<code>series_ranks</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26">Liu & Paparrizos · Appendix Fig. 11</a></sub><br>
Compare ranks within series above with mean VUS-PR below.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Federated active learning: who gets labeled on the same budget?</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Does global balance imply local balance?</strong><br>
<a href="examples/previews/fal_clients.png"><img src="examples/previews/fal_clients.png" alt="Does global balance imply local balance?" width="100%"></a><br>
<code>fal_clients</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=13">Zong & Huang · Fig. 4</a></sub><br>
Compare missing classes in four partitions using circle area for counts.
</td>
<td width="50%" align="center" valign="top">
<strong>Should the global or local model query labels?</strong><br>
<a href="examples/previews/fal_selectors.png"><img src="examples/previews/fal_selectors.png" alt="Should the global or local model query labels?" width="100%"></a><br>
<code>fal_selectors</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=3">Zong & Huang · Fig. 1</a></sub><br>
Compare two strategies on nine matched budgets.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>What fraction of labeled samples are in the tail?</strong><br>
<a href="examples/previews/fal_groups.png"><img src="examples/previews/fal_groups.png" alt="What fraction of labeled samples are in the tail?" width="100%"></a><br>
<code>fal_groups</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=4">Zong & Huang · Fig. 2</a></sub><br>
Accumulate within each run before averaging shares.
</td>
<td width="50%" align="center" valign="top">
<strong>Does switching the optimizer change the result?</strong><br>
<a href="examples/previews/fal_optimizer.png"><img src="examples/previews/fal_optimizer.png" alt="Does switching the optimizer change the result?" width="100%"></a><br>
<code>fal_optimizer</code> · <sub><a href="https://arxiv.org/pdf/2603.10341#page=16">Zong & Huang · Fig. 5</a></sub><br>
Separate optimizers from selectors and count shared references once.
</td>
</tr>
</table>

</details>

<details>
<summary><strong>Federated long tails: priors, gradients and class accuracy</strong></summary>

<table width="100%">
<tr>
<td width="50%" align="center" valign="top">
<strong>Which common classes are locally scarce?</strong><br>
<a href="examples/previews/grab_matrix.png"><img src="examples/previews/grab_matrix.png" alt="Which common classes are locally scarce?" width="100%"></a><br>
<code>grab_matrix</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=2">Xiao et al. · Fig. 2</a></sub><br>
Align the global counts above each client-by-class matrix.
</td>
<td width="50%" align="center" valign="top">
<strong>Can a near-zero mean hide client variation?</strong><br>
<a href="examples/previews/grab_clients.png"><img src="examples/previews/grab_clients.png" alt="Can a near-zero mean hide client variation?" width="100%"></a><br>
<code>grab_clients</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 4(a)</a></sub><br>
The band is dispersion across clients, not a confidence interval across seeds.
</td>
</tr>
<tr>
<td width="50%" align="center" valign="top">
<strong>Do better priors identify more tail classes?</strong><br>
<a href="examples/previews/grab_prior.png"><img src="examples/previews/grab_prior.png" alt="Do better priors identify more tail classes?" width="100%"></a><br>
<code>grab_prior</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 4(b)</a></sub><br>
Solid lines use the left axis. Dashed lines use the right.
</td>
<td width="50%" align="center" valign="top">
<strong>What happens to classes with few local examples?</strong><br>
<a href="examples/previews/grab_class.png"><img src="examples/previews/grab_class.png" alt="What happens to classes with few local examples?" width="100%"></a><br>
<code>grab_class</code> · <sub><a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8">Xiao et al. · Fig. 5(a)</a></sub><br>
Read local training bars separately from class accuracy.
</td>
</tr>
</table>

</details>

## Quick start

**1. Get the project.** Use Python 3.10 or newer. If you already downloaded the repository, run only the install command from its root.

```powershell
git clone https://github.com/FierceMao/paperFig-skill.git
cd paperFig-skill
python -m pip install -r skills/paperfig-skill/scripts/requirements.txt
```

**2. Generate four examples.** No dataset or Codex installation is required.

```powershell
python skills/paperfig-skill/scripts/gallery.py out/quick --only chre_samples boundary paired_roc_pr posthoc_pair
```

Open `out/quick/index.html`. Expand **论文出处与绘制方法** under a figure to see the source, fields, calculation and redraw command. The gallery works offline; paper links need a connection. Gallery notes and default captions are in Chinese. Most plot labels are in English.

**3. Ask Codex to choose a plot.** Install the [skill directory](skills/paperfig-skill). Check differences first if an installation already exists.

```powershell
$homeDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME ".codex" }
$skills = Join-Path $homeDir "skills"
New-Item -ItemType Directory -Force -Path $skills | Out-Null
if (Test-Path (Join-Path $skills "paperfig-skill")) { throw "paperfig-skill already exists" }
Copy-Item -Recurse .\skills\paperfig-skill $skills
```

<details>
<summary>macOS / Linux installation</summary>

```bash
skills="${CODEX_HOME:-$HOME/.codex}/skills"
mkdir -p "$skills"
test ! -e "$skills/paperfig-skill" && cp -R skills/paperfig-skill "$skills/"
```

</details>

Start a new Codex session, attach your data and try:

```text
Use $paperfig-skill to identify datasets where the full method lowered G-mean.
Check columns, missing pairs and units first. Recommend a main plot and a companion,
with source papers and figure numbers. Use only my observations. Do not reconstruct
missing folds or add significance marks without the underlying test.
```

<details>
<summary><strong>Search by keyword or paper, or generate the full gallery</strong></summary>

```powershell
python skills/paperfig-skill/scripts/gallery.py --list --query "multi-label"
python skills/paperfig-skill/scripts/gallery.py --list --paper lvis --mode source
python skills/paperfig-skill/scripts/gallery.py --describe subset_mix
python skills/paperfig-skill/scripts/gallery.py --list --paper tsbad
python skills/paperfig-skill/scripts/gallery.py out/graph --domain "图学习" --mode source
python skills/paperfig-skill/scripts/gallery.py out/gallery
```

The last command builds every example and can take several minutes or more. After an interruption, repeat the same command with **`--resume`**. It verifies the manifest and fills only missing files. Use a new directory after changing the code, editing results or switching styles. Single research plots always require a new path.

</details>

## Your data

**What can the data support?** A PR curve needs a label and a continuous score per example. A table of aggregate results might support paired differences or ranks, but cannot recover the curve.

| Available data | Start with | Check first |
|---|---|---|
| Training samples and synthetic coordinates | `chre_samples` | Class, sample origin and shared coordinates. Use training records to identify synthetic points. |
| Held-out scores | `pr`, `paired_roc_pr` | Positive label, sample IDs and identical evaluation sets |
| Full and ablated methods on multiple datasets | `ablation` | Control name, direction of improvement and complete pairs |
| Two hard predictions per test item | `cost_difference` | Two independent confusion matrices cannot recover joint errors. |
| Two score tracks and event labels | `pa_sweep` | Fix each threshold first. Filling events is evaluation only. |
| Image count and mean Dice per patient | `patient_means` | Image and patient averages can differ. Means cannot recover case-level points. |
| Aligned, de-identified slices, reference masks and predictions | `mask_overlay` | Use permitted inputs only. The packed CSV contains pixels. Slice scores are not volume scores. |
| VUS-PR for every method on the same series | `series_ranks` | Mean score and mean rank need paired series, not just overall means. |
| Class counts or training logs | `instance_ranks`, `validation_dice` | Distinguish images, instances, pixels and epochs. |

For `pr`, put one prediction per method and test item in `scores.csv`:

| Column | Meaning |
|---|---|
| `method` | One curve per method |
| `id` | Unique test item ID within each method |
| `truth` | Binary label, with 1 as the event |
| `score` | Ranking score, higher for the positive class |

```powershell
python skills/paperfig-skill/scripts/figures.py pr scores.csv out/my-pr --context "Same held-out set; class 1 is the minority; scores are positive-class probabilities"
```

Fit preprocessing, resampling and model selection inside the training partition or training fold. Keep the test set for evaluation. Input validation cannot rule out upstream leakage. Tables with a `demo` column require `--demo`. Use original observations in a new CSV for your own study.

## Styling

| Paper | Talk | Monochrome |
|---|---|---|
| [![Paper](examples/paper.png)](examples/paper.png) | [![Talk](examples/talk.png)](examples/talk.png) | [![Monochrome](examples/mono.png)](examples/mono.png) |

*Figure 2. Three presentations of the same [synthetic sweep](examples/sensitivity.csv). The upper panel shows means and sample standard deviations across datasets. The lower panel reports percentage-point changes from a target imbalance ratio of 1. Standard deviations are not confidence intervals.*

```powershell
python skills/paperfig-skill/scripts/figures.py sensitivity examples/sensitivity.csv out/colors --reference 1 --context "Synthetic target imbalance ratio sweep" --demo --compare palettes
```

Open `out/colors/index.html` to compare four general palettes. Use `--theme paper`, `compact` or `talk` for layout, and `--palette classic`, `ocean`, `contrast` or `mono` for color. Source-specific plots default to approximate `source` colors. The layouts are not pixel-identical copies.

Share a [project style](skills/paperfig-skill/references/project-style.json) or reuse a previous export with `--style out/colors/ocean/style.json`. Use `series` for named methods, `roles` for sample types, and `plots` for per-figure overrides. The paper theme prefers Times New Roman and records the actual font in the audit. [Style reference](skills/paperfig-skill/references/styling.md)

## Source checks

**Redrawing a figure is not retraining the model.** These tools convert specific published tables, aggregate logs or simulate stated assumptions. Original papers and datasets are not bundled.

| Source | What can be checked | What is unavailable |
|---|---|---|
| [CLIMB](https://proceedings.neurips.cc/paper_files/paper/2025/file/45ee52e746c65e5e60205bedf2d18386-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) | All 360 means agree within 0.1 percentage points using the Table 2 bin edges | Rounding alone does not explain 304 directed comparisons in Figure 5 |
| [RB-CCR](https://arxiv.org/pdf/2105.04009#page=15) | All 378 mean ranks in Table 5 agree across 57 tasks and nine classifiers | Four specificity ranks in Figure 8 differ slightly from the table. No retraining |
| [Simplicial SMOTE](https://arxiv.org/pdf/2503.03418#page=7) | Separate printed ranks from recomputed comparisons on 21 tasks and 14 methods | Rounded scores introduce ties. Published bars do not transfer to new results |
| [SMOTE distances](https://proceedings.mlr.press/v300/sakho26a.html) | Independently run uniform and Phoneme experiments and compare 216 plotted values | No original random state. Distance ratios do not measure classification performance |
| [MC-CCR](https://arxiv.org/pdf/2004.03406#page=14) | Inspect 720 curve markers, including 120 zero-noise values checked against Table 5 | Five runs of two-fold CV are not the paper’s ten runs of ten-fold CV |
| [FairFAL](https://arxiv.org/pdf/2603.10341#page=13) | All 400 client counts match the allocation replay; 453 of 456 Figure 3 values agree with the appendix at printed precision | A mean curve does not reveal paired seeds. Counts do not identify samples. |
| [Fed-GraB](https://proceedings.neurips.cc/paper_files/paper/2023/file/f4b8ddb9b1aa3cb11462d64a70b84db2-Paper-Conference.pdf#page=8) | Checked nine quantitative panels. Figure 4(b) traces end at round 179 or 181. | No extrapolation to 200 rounds or assumption that the plotted distances compare probability vectors |
| [RBU](https://arxiv.org/pdf/1906.00452#page=12) | Prepare Figures 4–6 from 31,200 published records; check the 48 Table 3 coefficients used for Figure 6 | The rest of the table and independent retraining |
| [Nature Methods, Figs. 3 and 6](https://mauricioreyes.me/Publications/ReinkeNatureMethods2024.pdf#page=5) | The higher Dice prediction hits only one of three objects. The four AP values in Fig. 6a can be recalculated | Tie handling and integration differ. No patient records recovered |
| [Region-size biases](https://arxiv.org/pdf/2104.08717) | Check 30 means in Tables 2–5. Fig. 2 follows a class mean more closely than a sum for the absolute penalty | No case distributions, clipped weight points or training logs recovered |
| [Segmentation overfitting](https://arxiv.org/pdf/2102.10365#page=5) | Read 123/132 positions in Fig. 1. Zero crossings in Figs. 3 and 5 support signed test minus training means | Leave nine gaps. Aggregate shifts cannot recover voxel clouds |
| [LVIS v0.5](https://arxiv.org/pdf/1908.03195#page=9) | Of 830 classes in the released validation split, 125 (15.1%) are rare in training | All 977 pre-pruning classes and the original two annotation passes |
| [ACSL](https://arxiv.org/pdf/2104.00885#page=4) | Compare training vocabularies, counting boxes separately from images | Class AP from counts alone |
| [SubpopBench](https://proceedings.mlr.press/v202/yang23s/yang23s.pdf#page=5) | Compute changes relative to ERM from the published means | Paired intervals or per-seed runs from marginal errors |
| [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=26) | 15,340 released scores match all 55 Table 5 means and 52 of 55 correlations in Figures 13–14 at printed precision | Continuous scores, runtimes or the cause of the three discrepancies |
| [KDD event evaluation](https://ahstat.github.io/images/2022-anomaly1-kdd-paper.pdf#page=7) | All 45 point metrics from three series and five predictions agree with Table 5 | Matching point metrics does not validate every event metric |

<details>
<summary><strong>Redraw a figure from the RBU authors’ table</strong></summary>

Obtain the [pinned CSV](https://github.com/michalkoziarski/RBU/blob/a2eb82d2fdb8eb205b829070a0ce3790220ddab6/results/results.csv) and [matching PDF](https://arxiv.org/pdf/1906.00452) as `results.csv` and `rbu.pdf`. PDF extraction needs Poppler’s `pdftotext`. Omit `--pdf rbu.pdf` to prepare only Figures 4 and 5 from the CSV.

```powershell
python skills/paperfig-skill/scripts/prepare_rbu.py results.csv out/rbu-input --pdf rbu.pdf
python skills/paperfig-skill/scripts/figures.py nb_outcomes out/rbu-input/nb_outcomes.csv out/rbu-5 --reference RBU --context "Author-released results on 30 datasets using naive Bayes"
```

</details>

[Federated learning: budgets, priors and gradients](skills/paperfig-skill/references/federated.md) · [Three imaging audits and de-identified slice inputs](skills/paperfig-skill/references/imaging.md) · [Five tabular studies: inputs, commands and discrepancies](skills/paperfig-skill/references/tabular.md) · [LVIS and Open Images inputs](skills/paperfig-skill/references/guide.md#检测与分割) · [Four supported PDFs](skills/paperfig-skill/references/guide.md#没有训练记录时) · [RBU checks](skills/paperfig-skill/references/guide.md#近邻采样与训练预算) · [Event and benchmark data](skills/paperfig-skill/references/guide.md#时序异常检测)

## Outputs

| File | Purpose |
|---|---|
| `ID.pdf`, `ID.svg`, `ID.png` | Publication, vector editing and preview. PNG defaults to 300 dpi. |
| `caption.md` | Standalone caption with conditions, units and conventions |
| `style.json` | Resolved theme and palette |
| `audit.json` | Input digest, statistics, sources, actual font and software versions |
| `index.html`, `manifest.json` | Offline gallery and resume manifest, not single-plot outputs |

## Development

Run from the repository root. Before adding a recipe, [check the paper and caption](skills/paperfig-skill/references/collect.md). Register the [source and fields](skills/paperfig-skill/references/atlas.json), [renderer](skills/paperfig-skill/scripts/paperfig/sources.py), [palette](skills/paperfig-skill/references/source-colors.json), fixture and tests.

```powershell
python -B skills/paperfig-skill/scripts/gallery.py --check
python -B -m unittest discover -s skills/paperfig-skill/scripts
```

With local PDFs, `python skills/paperfig-skill/scripts/verify_sources.py papers --paper lvis` checks caption locations in `papers/lvis.pdf`. A match does not validate the statistical method. To refresh public previews, generate a complete gallery in a new directory, run `python skills/paperfig-skill/scripts/preview_index.py out/gallery out/previews`, then inspect the results before updating `examples/previews`.

## License

The [MIT License](LICENSE) covers this project’s original code, documentation and synthetic examples. External papers, datasets, third-party code and unpublished manuscripts remain subject to their own terms. Cite the original papers when drawing on their figure designs.
