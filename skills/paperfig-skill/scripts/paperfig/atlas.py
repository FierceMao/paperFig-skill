"""Read and verify the evidence index shared by the CLI, gallery and renderer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from .data import require
from .style import SOURCE_COLORS, color, unique_keys

STYLE_FILE = Path(__file__).resolve().parents[2] / "references" / "atlas.json"
MODES = ("source", "manuscript", "adapted")

# Search vocabulary is not a promise to compute each related metric.
RELATED = {
    "grab_trace": "Fed-GraB SGB gradient delta softmax Eqlv2 带符号差",
    "grab_matrix": "Fed-GraB SGB non-IID local client heatmap distribution prior 标签分布",
    "grab_clients": "Fed-GraB SGB gradient dispersion client mean standard deviation 跨设备方差",
    "grab_prior": "Fed-GraB SGB DPA L2 tail recall prior 尾部估计 先验",
    "grab_scope": "Fed-GraB SGB local global SGB 先验范围 test accuracy",
    "grab_class": "Fed-GraB SGB per class recall Softmax FedAvg global model local count",
    "grab_suffix": "Fed-GraB SGB DPA partially mounted mounting strategy 尾部覆盖 区间消融",
    "grab_target": "Fed-GraB SGB control target sensitivity PID FedAvg 目标值",
    "grab_pid": "Fed-GraB SGB PID controller parameters delta gradients 比例 微分 积分",
    "grab_sweep": "Fed-GraB SGB FedAvg FedNova imbalance ratio global long tail 失衡比例",
    "fal_selectors": "FairFAL selector AULC Wilcoxon Hodges Lehmann 全局 本地 主动选择",
    "fal_groups": "FairFAL majority intermediate minority cumulative sampling quota head tail 类别 选样策略",
    "fal_clients": "FairFAL dirichlet clients partition local imbalance bubble 异质 标签分布 长尾",
    "fal_benchmark": "FairFAL active learning selector CIFAR query budget dataset 异质性",
    "fal_optimizer": "FairFAL active learning selector CIFAR query budget optimizer FedProx SCAFFOLD",
    "fal_population": "FairFAL active learning selector CIFAR query budget clients 异质性",
    "voxel_budget": "sample complexity training amount train test sensitivity precision gap 训练量 过拟合",
    "voxel_shift": "binary logit shift overfitting BRATS 前景 背景 真类 边界",
    "organ_shift": "KiTS 3D logit activations class imbalance 三维 器官",
    "lesion_shift": "ATLAS lesion shift limited data 四档 小样本 病灶",
    "voxel_methods": "asymmetric regularization logits 二类 非对称 过拟合 成对对照",
    "organ_methods": "asymmetric regularization logits 三类 非对称 过拟合 成对对照",
    "voxel_delta": "mean activation shift digitized aggregate 有符号差 类均值 读图",
    "voxel_focal": "Focal DSC loss CE attenuation probability 指数 焦点损失 假阴性",
    "voxel_intensity": "voxel intensity conditional histogram marginal overlap CT MRI 灰度 强度 重合",
    "voxel_counts": "class imbalance pixel count broken bar distribution rare class 微小前景 断柱 稀有类",
    "region_radar": "Dice DSC radar per-axis ranges 跨库 雷达 局部坐标",
    "region_penalties": "regularizer DB1 marginal size L1 KL 先验 偏置 前景比例",
    "region_lambda": "lambda hyperparameter RCE DBCE DiceCE 正则权重 λ",
    "dsc_violin": "violin KDE DSC case paired 分布 琴身 跨任务",
    "mask_overlay": "medical segmentation overlay contour panel mask qualitative CT 定性 轮廓 掩膜 切片",
    "region_temperature": "temperature sharpening sigmoid softmax 温度 缩放 概率",
    "mask_hits": "object sensitivity lesion TP component Dice DSC 漏检 小病灶",
    "mask_edges": "shape overlap boundary segmentation DSC 边缘 轮廓",
    "mask_size": "small structure size sensitivity DSC IoU 小结构 小目标",
    "mask_artifact": "Hausdorff HD95 annotation artifact mask distance 标注误差 表面距离",
    "rare_matrix": "rare event prevalence PPV MCC BA sensitivity 极端失衡 误报",
    "ece_size": "expected calibration error finite sample size reliability 置信度 有限样本",
    "patient_means": "hierarchical aggregation nonindependent patient level DSC clustering 患者 层次 伪重复",
    "patient_dots": "patient coded jitter dot box plot clusters subject metric 分层 抖动",
    "empty_cases": "undefined NaN empty positive recall precision F1 zero division 空掩膜 无正例",
    "ap_ties": "AP ties precision recall envelope trapezoid interpolation 同置信度 PR曲线",
    "grade_cost": "ordinal classification expected cost confusion 有序标签 代价矩阵",
    "mc_orbits": "MC-CCR CCR 径向平移 作用球 单中心 cost energy sphere",
    "mc_binary": "CCR translation 清洗前后 半径 合成点 二分类",
    "mc_decomposition": "multiclass decomposition 一对多 OVA 逐类采样",
    "mc_comparison": "多分类误标 mislabeled S-SMOTE ENN disconnected minority noise",
    "mc_clean_counts": "win tie loss 显著性胜平负 combined F-test C5.0 CBA mGM CEN",
    "mc_noisy_counts": "噪声 显著性 胜平负 win tie loss combined cross-validation F-test",
    "mc_noise": "class balance accuracy CBA C5.0 label noise corruption 翻转",
    "mc_affected": "Yeast CEN confusion entropy 混淆熵 AvAcc mGM CBA",
    "simple_shapes": "双月 make_moons swiss roll 高斯 同心圆 rings minority topology",
    "simple_fone": "F1 F-measure 事后比较 平均秩 Conover Friedman Holm rank diagram",
    "simple_mcc": "Matthews correlation MCC 事后检验 平均秩 Conover Friedman Holm",
    "simple_sweep": "团大小 clique simplex 单纯形 k p 敏感性 sweep",
    "diversity": "SMOTE KNN 最近邻 距离比 模拟数据 uniform synthetic diversity",
    "phoneme_diversity": "Phoneme SMOTE 真实少数类 等分 距离比 mean of ratios",
    "absolute_distance": "SMOTE 距离均值 一维 绝对距离 nearest neighbor",
    "climb_inventory": "CLIMB OpenML 数据集画像 IR histogram 失衡率",
    "climb_robust": "CLIMB noise missing imbalance ratio 扰动 缺失值",
    "climb_fone_time": "CLIMB macro F1 training runtime 宏平均",
    "climb_bac_time": "CLIMB balanced accuracy BAC 平衡准确率 runtime",
    "climb_runtime": "CLIMB AP AUPRC training runtime 时间性能",
    "rb_radar": "RB-CCR average rank radar 极坐标 雷达图 5x2 CV",
    "rb_energy": "RB-CCR 采样能量 energy sensitivity classifier metrics",
    "rb_spheres": "RB-CCR 清洗能量 过采样 synthetic radius energy",
    "rb_regions": "RB-CCR 势场 contour LEH L E H candidate sampling",
    "rb_methods": "SMOTE Borderline RBO CCR RB-CCR t-SNE 小析取 生成样本",
    "minority_field": "RB-CCR 径向核 少数类 等势线 potential gamma",
    "range_scores": "range-based precision recall Tatbul fragmentation 区间异常 事件碎片化",
    "pa_trace": "PA point adjustment 阈值 整段命中",
    "pa_sweep": "PA%K PAK point adjustment F1 coverage threshold 覆盖率",
    "pa_correlation": "SWaT WADI F1PA Kendall Pearson KRC PCC",
    "uniform_pa": "F1PA random uniform Point adjustment SWaT simulation 理论曲线",
    "window_fone": "Case 2 window length norm SWaT WADI MSL SMAP SMD",
    "event_timeline": "NYC-Taxi adversary ground truth events zoom local evaluation 局部事件",
    "zone_scores": "affiliation zones single point prediction 局部事件 生存函数",
    "series_examples": "TSB-AD UCR NAB SMD univariate channel point anomalies 原始信号",
    "series_leaders": "TSB-AD boxplot ranking VUS-PR top 12 排序",
    "series_ranks": "TSB-AD VUS-PR boxplot CD Friedman Nemenyi critical difference 平均秩",
    "series_groups": "TSB-AD point sequence single multiple VUS-PR Friedman Nemenyi",
    "anomaly_ratio": "TSB-AD Pearson PCC VUS-PR log10 anomaly ratio prevalence 污染率",
    "vus_pair": "MOMENT zero-shot fine-tuned Wilcoxon VUS-PR signed rank FT ZS 配对",
    "series_runtime": "runtime CPU GPU log seconds mean time TSB-AD",
    "rank_entropy": "Shannon entropy VUS-ROC VUS-PR R-AUC rank consistency 排名一致性",
    "object_centers": "LVIS COCO ADE20K Open Images v4 center bias 位置偏差",
    "image_cardinality": "LVIS COCO label cardinality 标签基数 共现",
    "instance_ranks": "COCO synsets rank frequency vocabulary 长尾分布",
    "mask_scale": "COCO ADE20K relative mask size 小目标检测",
    "mask_agreement": "mask IoU F1 bipartite matching Hungarian 标注者一致性 匈牙利算法",
    "subset_mix": "LVIS rare common frequent 抽样偏差 训练集覆盖率",
    "ap_subset": "Gaussian AP bias prior prevalence precision recall AUPRC",
    "evaluation_caps": "COCO federated evaluation positive negative cap",
    "image_tail": "ACSL LVIS threshold hard grouping 长尾 类别分布",
    "instance_thresholds": "ACSL LVIS Open Images",
    "ap_windows": "ACSL average precision APr APc APf",
    "weight_gradients": "EQL v1 classifier L2 gradient norm",
    "positive_proposals": "EQL v1 confidence RoI score",
    "logit_balance": "Seesaw ratio cumulative gradient LVIS",
    "pixel_tail": "BLV GTA5 Cityscapes pixel mIoU long-tail semantic segmentation",
    "validation_dice": "Boundary loss ISLES WMH lesion GDL focal Dice DSC",
    "dice_schedule": "Boundary loss ISLES alpha GDL Dice DSC scheduling",
    "pr": "PR-AUC AUPRC average precision",
    "paired_roc_pr": "PR-AUC AUPRC ROC-AUC precision recall",
    "pr_gain": "PRG AUPRG",
    "label_error": "DIR LDS imbalanced regression",
    "feature_cosine": "DIR FDS imbalanced regression",
    "ood_adapt": "AdaptOD DODA DNE OOD TTA",
    "ood_errors": "OOD OE Energy PASCL",
    "graph_margin": "Balanced accuracy bAcc",
    "soft_pseudo": "DARP LTSSL",
    "ssl_grid": "Adsh FixMatch CReST LTSSL",
    "ssl_test": "ACR LTSSL",
    "prior_path": "ACR LTSSL",
    "label_sampling": "DB Loss distribution balanced",
    "gradient_ratio": "EQLv2 EQL v2",
    "weight_norm": "logit adjustment",
    "emco_gamma": "EMCO",
    "smote_recall": "minority recall 少数类召回率 TPR",
    "class_confusion": "confusion matrix per-class",
    "rule_coverage": "small disjuncts 小析取项",
    "disjunct_bins": "small disjunct 小析取项 rule coverage C4.5",
    "error_concentration": "small disjunct 小析取项 EC rule coverage C4.5",
    "client_counts": "FedLC non-IID Dirichlet label skew",
    "aggregate_accuracy": "FedLC FedAvg local global per-class accuracy",
    "group_penalty": "Group DRO ERM CelebA spurious correlation",
    "group_adjustment": "Group DRO Waterbirds spurious correlation",
    "pu_f1": "PU ImbalancednnPU CIFAR10 nnPU SMOTE PU-AUC SSImbalance",
    "pu_meta_f1": "PU ImbalancedSelfPU Self-PU CIFAR10",
    "posthoc_pair": "CD diagram Nemenyi Bonferroni Dunn Demsar",
    "pblo_significance": "CD diagram Nemenyi Holm Friedman",
    "online_recall": "prequential concept drift 概念漂移",
    "pu_risk": "PU nnPU uPU positive unlabeled",
    "topology_sweep": "Totoro weighted F1",
    "query_accuracy": "active learning GALAXY balanced accuracy 平衡准确率",
    "query_yield": "active learning GALAXY label budget query minority",
    "query_noise": "active learning DIRECT label noise balanced accuracy",
    "query_tail": "active learning DIRECT ImageNet-LT label budget",
    "hardness_bins": "SPE self-paced ensemble hardness contribution",
    "overlap_auc": "SPE BalanceCascade PR-AUC AUPRC overlap",
    "metric_paths": "AUROC AUPRC prevalence PR-AUC",
    "replay_gradients": "CIL gradient reweighting L2 回放",
    "item_drift": "popularity drift DP JSD Jensen Shannon item shift 物品热度",
    "recommendation_rate": "Top-K popularity bias BPRMF DICE PD RR 曝光 热门偏差",
    "item_overlap": "IOU ItemPop DICE Top-K recommendation Jaccard",
    "decayed_gmean": "prequential G-mean concept drift OOB PAUC-PH ESOS-ELM",
    "label_inventory": "long tail multi-label ICD-9 MIMIC missing zero label frequency",
    "fewshot_recall": "multi-label few-shot text R@k ZAGCNN recall at k 少样本",
    "fid_gain": "CBDM DDPM per class FID moving average diffusion",
    "diffusion_weight": "CBDM regularization FID IS tau",
    "guidance_curve": "CBDM DDPM classifier free guidance CFG FID IS",
    "fid_by_class": "CORAL DDPM CBDM T2H CIFAR10-LT FID",
    "fid_progress": "FID-FS UTLO StyleGAN2-ADA tail classes training",
    "minority_types": "RBU 5NN safe borderline rare outlier 安全 边界 稀少 离群",
    "rbu_sweep": "RBU gamma ratio KDE undersampling 参数敏感性",
    "nb_outcomes": "RBU naive Bayes NB wins ties losses",
    "type_ranks": "RBU 5NN Pearson rank correlation CART KNN NB SVM",
    "budget_prior": "Adult Weiss Provost training set size class distribution sampling bias",
    "roc_envelope": "ROCCH ROC convex hull ROC上凸包 lower envelope error rate",
    "sampling_cost": "Sonar C4.5 deployment prior operating range PCF 采样代价比",
    "cost_interval": "normalized expected cost binomial bootstrap 混淆矩阵 行条件",
    "cost_difference": "multinomial joint paired predictions 配对自助法 代价差异",
    "shift_profile": "SubpopBench NMI normalized entropy support spurious correlation",
    "worst_gain": "SubpopBench ERM WGA GroupDRO JTT DFR accuracy worst group",
    "stage_balance": "SubpopBench resampling reweighting representation classifier",
    "dir_zero_gain": "LDS FDS MAE improvement DIR IMDB-WIKI-DIR 少样本 外推",
    "rank_zero_gain": "RankSim SQINV MAE improvement zero shot interpolation extrapolation",
    "rank_matrices": "AgeDB-DIR Ranking Similarity 近邻名次 标签 特征 余弦",
    "exemplar_sweep": "CIFAR100 EEIL LUCIR PODNet exemplar budget 类增量",
    "lws_weights": "learnable weight scaling LUCIR+ 长尾类增量",
    "task_gradients": "Guo GSA CTCD ER signed gradient imbalance PN ratio",
}


def load_atlas(path: Path = STYLE_FILE) -> dict:
    """Reject duplicate IDs rather than silently keeping the last recipe."""
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def _has_text(record: dict, fields: str) -> bool:
    """Check required prose fields, including whitespace-only placeholders."""
    return all(isinstance(record.get(k), str) and record[k].strip() for k in fields.split())


def figure_pages(style: dict) -> dict[int, int]:
    """Resolve every numbered figure, preserving one-based physical PDF pages."""
    require(style["mode"] != "adapted", "An adaptation need not have a primary figure")
    loc = style["sources"][0][1]
    match = re.fullmatch(
        r"(?:(?:Appendix|Supplement|Extended Data) )?Figs?\. (?:[A-Z]\.)?(\d+)(?:\s*[–-]\s*(\d+))?(?:\([^()]+\)|（[^（）]+）)?",
        loc,
    )
    require(match is not None, f"Unsupported figure locator: {loc}")
    start = int(match[1])
    stop = int(match[2] or start)
    require(0 < start <= stop and stop - start < 100, f"Invalid figure range: {loc}")
    numbers = range(start, stop + 1)
    default = {str(n): style["page"] for n in numbers}
    pages = style.get("figure_pages", default)
    require(
        isinstance(pages, dict)
        and pages.keys() == default.keys()
        and all(type(p) is int and p > 0 for p in pages.values())
        and pages[str(start)] == style["page"],
        f"Incomplete or inconsistent figure pages: {loc}",
    )
    return {n: pages[str(n)] for n in numbers}


def source_locations(style: dict) -> list[tuple[str, str, int | None]]:
    """Split a citation across page links only when its figures span pages."""
    if style["mode"] == "adapted":
        return [(key, loc, None) for key, loc in style["sources"]]
    ((key, loc),) = style["sources"]
    pages = figure_pages(style)
    if len(set(pages.values())) == 1:
        return [(key, loc, style["page"])]
    return [(key, f"Fig. {number}", page) for number, page in pages.items()]


def validate_atlas(
    atlas: dict,
    plots: dict,
    source_plots: dict,
    examples: dict,
    *,
    selected: set[str] | None = None,
) -> None:
    """Check traceability and input columns without downloading documents."""
    papers, styles = atlas["papers"], atlas["styles"]
    expected = set(styles) if selected is None else selected
    require(
        set(styles) == set(plots) and set(examples) == expected and expected <= set(styles),
        "Atlas, examples or renderer drift",
    )
    require(set(source_plots) == set(SOURCE_COLORS), "Missing or orphaned source colors")
    titles, links, direct = set(), set(), set()
    for key, paper in papers.items():
        require(re.fullmatch("[a-z][a-z0-9_]*", key), f"{key}: unsafe paper ID")
        require(_has_text(paper, "title author venue check"), f"{key}: incomplete citation")
        title = re.sub(r"\W", "", paper["title"].casefold())
        require(title not in titles, f"{key}: duplicate title")
        titles.add(title)
        if paper.get("kind") == "manuscript":
            require(
                paper["url"] is None and "alternate" not in paper and "implementation" not in paper,
                f"{key}: private link",
            )
            continue
        require(type(paper["year"]) is int, f"{key}: missing publication year")
        for url in [paper["url"]] + [
            paper[k] for k in ("alternate", "implementation") if k in paper
        ]:
            require(isinstance(url, str), f"{key}: missing paper URL")
            parsed = urlsplit(url)
            require(parsed.scheme == "https" and parsed.hostname, f"{key}: invalid paper URL")
            link = url.partition("#")[0].rstrip("/").casefold()
            require(link not in links, f"{key}: repeated source URL")
            links.add(link)
    for kind, style in styles.items():
        require(re.fullmatch("[a-z][a-z0-9_]*", kind), f"{kind}: unsafe plot ID")
        require(
            _has_text(style, "name group question basis mapping risk fields"),
            f"{kind}: incomplete recipe",
        )
        require(style["mode"] in MODES, f"{kind}: missing evidence type")
        require(
            (kind in source_plots) == (style["mode"] != "adapted"), f"{kind}: inconsistent evidence"
        )
        domains = style["domains"]
        require(
            isinstance(domains, list)
            and domains
            and len(domains) == len(set(domains))
            and all(isinstance(t, str) and t.strip() and "|" not in t for t in domains),
            f"{kind}: invalid domain",
        )
        fields = [name.strip("[]") for name in style["fields"].split()]
        if kind in examples:
            frame, context = examples[kind]
            require(
                set(fields) == set(frame.columns) and len(fields) == len(frame.columns) and context,
                f"{kind}: example fields differ from atlas",
            )
        require(style["sources"], f"{kind}: missing evidence")
        for key, loc in style["sources"]:
            require(
                key in papers and isinstance(loc, str) and loc.strip(),
                f"{kind}: missing source locator",
            )
            private = papers[key].get("kind") == "manuscript"
            require(private == (style["mode"] == "manuscript"), f"{kind}: source type mismatch")
            if style["mode"] != "adapted":
                direct.add(key)
        require(kind in source_plots or "figure_pages" not in style, f"{kind}: adapted page map")
        if kind in source_plots:
            require(
                len(style["sources"]) == 1
                and _has_text(style, "section visual convention")
                and type(style.get("page")) is int
                and style["page"] > 0,
                f"{kind}: need one primary figure, PDF page, section, layout and assumptions",
            )
            figure_pages(style)
            require(2 <= len(SOURCE_COLORS[kind]) <= 24, f"{kind}: invalid color count")
            for value in SOURCE_COLORS[kind]:
                color(value)
    require(direct == set(papers), f"No primary figure: {sorted(set(papers) - direct)}")


def evidence(style: dict, papers: dict) -> str:
    """Keep supplementary workshops distinct from regular publications."""
    if any(papers[key].get("kind") == "workshop" for key, _ in style["sources"]):
        return "workshop"
    return style["mode"]


def search_terms(kind: str, style: dict, papers: dict) -> str:
    """Index method IDs and typical keywords, including those absent from titles."""
    words = [kind, *style["domains"], RELATED.get(kind, "")]
    words.extend(v for k, v in style.items() if isinstance(v, str) and k != "mode")
    for key, loc in style["sources"]:
        paper = papers[key]
        words.extend([key, loc, paper["author"], paper["venue"], paper["title"]])
        if paper["year"]:
            words.append(str(paper["year"]))
        words.append(paper.get("version", ""))
    return " ".join(words).casefold()


def select(
    atlas: dict,
    only: list[str] | None = None,
    domain: str = "",
    query: str = "",
    mode: str = "",
    paper: str = "",
) -> dict:
    """Intersect filters, then retain the reading order of the source atlas."""
    papers, styles = atlas["papers"], atlas["styles"]
    paper = paper.strip().casefold()
    require(not paper or paper in papers, f"Unknown paper ID: {paper}. Use --list to see IDs.")
    unknown = set(only or []) - set(styles)
    require(not unknown, f"Unknown plot IDs: {sorted(unknown)}")
    matches = {}
    for kind, style in styles.items():
        if only and kind not in only:
            continue
        if domain and domain not in style["domains"]:
            continue
        if mode and mode != evidence(style, papers):
            continue
        if paper and not any(key == paper for key, _ in style["sources"]):
            continue
        text = search_terms(kind, style, papers)
        if all(token in text for token in query.casefold().split()):
            matches[kind] = style
    require(matches, "No matching figure. Use --list to inspect available templates.")
    return matches


def paper_url(paper: dict, page: int | None = None) -> str:
    """Link to the checked PDF version; a DOI landing page is not a PDF."""
    url = paper["url"] or ""
    if url and page and "doi.org/" not in url:
        return url.partition("#")[0] + f"#page={page}"
    return url.partition("#")[0]
