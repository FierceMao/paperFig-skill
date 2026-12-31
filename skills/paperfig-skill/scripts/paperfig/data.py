"""Data invariants shared across figure families."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def require(condition: bool, message: str) -> None:
    """Reject inputs that would hide missing observations or change the estimand."""
    if not condition:
        raise ValueError(message)


def validate(frame: pd.DataFrame, fields: str, keys: str = "") -> pd.DataFrame:
    """Check required text and numeric fields, preserving identifier strings."""
    data = frame.copy()
    require(len(data) > 0, "Empty input")
    for spec in fields.split():
        col = spec.rstrip("#")
        require(col in data, f"Missing column {col}")
        require(data[col].notna().all(), f"Missing value in {col}")
        if spec.endswith("#"):
            data[col] = pd.to_numeric(data[col], errors="raise")
            require(np.isfinite(data[col]).all(), f"Non-finite values in {col}")
        else:
            data[col] = data[col].astype(str).str.strip()
            require(data[col].ne("").all(), f"Blank label in {col}")
    if keys:
        require(not data.duplicated(keys.split()).any(), f"Duplicate key ({keys})")
    return data


def unit(values: pd.Series) -> None:
    """Require proportions rather than unannounced percentages."""
    require(values.between(0, 1).all(), f"{values.name} must be in [0, 1]")


def grid(values: pd.DataFrame, rows: str, cols: str, value: str) -> pd.DataFrame:
    """Pivot without silently dropping, imputing or averaging observations."""
    table = values.pivot(index=rows, columns=cols, values=value)
    table = table.reindex(index=values[rows].unique(), columns=values[cols].unique())
    require(not table.isna().any().any(), f"Incomplete {rows} by {cols} matrix")
    return table


def paired_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept one higher-is-better aggregate per dataset and method."""
    d = validate(frame, "dataset method value#", "dataset method")
    unit(d.value)
    t = grid(d, "dataset", "method", "value")
    require(len(t) >= 2 and t.shape[1] >= 2, "Need >=2 datasets and >=2 methods")
    return t


# Only explicitly modeled design axes may cross the input isolation boundary.
CROSSED = {
    "dataset": {
        "grab_matrix",
        "fal_benchmark",
        "voxel_delta",
        "voxel_budget",
        "voxel_intensity",
        "region_radar",
        "region_lambda",
        "dsc_violin",
        "range_scores",
        "pa_correlation",
        "window_fone",
        "series_examples",
        "series_leaders",
        "series_ranks",
        "series_runtime",
        "rank_entropy",
        "image_cardinality",
        "mask_scale",
        "object_centers",
        "instance_thresholds",
        "validation_dice",
        "overlap",
        "ablation",
        "cd",
        "rankmap",
        "holm",
        "pblo_significance",
        "pblo_sensitivity",
        "chre_box",
        "noise_auc",
        "noise_kde",
        "pairwise",
        "cost_tradeoff",
        "win_matrix",
        "climb_runtime",
        "climb_fone_time",
        "climb_bac_time",
        "climb_inventory",
        "simple_sweep",
        "mc_noise",
        "simple_fone",
        "simple_mcc",
        "climb_robust",
        "rb_radar",
        "rb_energy",
        "effective_n",
        "weight_norm",
        "node_counts",
        "cost_curve",
        "label_sampling",
        "text_cooccurrence",
        "class_accuracy",
        "anomaly_labels",
        "federated_mix",
        "worst_group",
        "win_stack",
        "kappa_plane",
        "mesa_budget",
        "am_risk",
        "posthoc_pair",
        "topology_sweep",
        "graph_margin",
        "popularity",
        "item_drift",
        "recommendation_rate",
        "decayed_gmean",
        "minority_types",
        "type_ranks",
        "nb_outcomes",
        "rbu_sweep",
        "shift_profile",
        "worst_gain",
        "stage_balance",
        "task_gradients",
    },
    "fold": {
        "rb_radar",
        "rb_energy",
        "smote_tree",
        "smote_recall",
        "disjunct_bins",
        "error_concentration",
        "type_ranks",
        "nb_outcomes",
        "rbu_sweep",
    },
    "metric": {
        "grab_prior",
        "mc_affected",
        "mc_clean_counts",
        "mc_noisy_counts",
        "rb_radar",
        "rb_energy",
        "rank_entropy",
        "ablation",
        "pblo_sensitivity",
        "chre_box",
        "label_shift",
        "type_ranks",
        "nb_outcomes",
        "rbu_sweep",
    },
    "classifier": {
        "mc_clean_counts",
        "mc_noisy_counts",
        "rb_radar",
        "rb_energy",
        "chre_box",
        "win_stack",
        "type_ranks",
        "rbu_sweep",
    },
    "seed": {"fal_groups", "fal_selectors", "fal_benchmark", "fal_optimizer", "fal_population"},
    "run": {"weight_norm", "query_accuracy", "query_yield", "query_noise", "rank_entropy"},
    "repeat": {
        "diversity",
        "phoneme_diversity",
        "absolute_distance",
        "scale_auc",
        "emco_gamma",
        "majority_error",
        "online_recall",
        "decayed_gmean",
        "anomaly_labels",
        "rule_coverage",
        "mesa_budget",
        "prior_path",
        "graph_margin",
    },
}


def load_csv(source: Path, kind: str, demo: bool) -> pd.DataFrame:
    """Keep unrelated runs and demonstrations out of the same experiment."""
    data = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for col in ("dataset", "split", "fold", "seed", "classifier", "run", "metric", "repeat"):
        if kind in CROSSED.get(col, set()):
            continue
        if col in data:
            require(data[col].nunique() <= 1, f"Split input by {col} before plotting")
    if (
        kind
        in (
            "minority_field",
            "simple_shapes",
            "mc_orbits",
            "mc_binary",
            "mc_decomposition",
            "mc_comparison",
            "rb_spheres",
            "rb_regions",
            "rb_methods",
            "feature_cosine",
            "client_counts",
            "fal_clients",
            "grab_matrix",
            "grab_prior",
            "grab_trace",
            "grab_clients",
            "grab_pid",
            "hardness_bins",
            "replay_gradients",
            "sampler_panels",
            "label_sampling",
            "rbu_field",
            "difficulty",
            "minority_types",
            "chre_samples",
            "pblo_density",
            "pblo_marginal",
            "noise_kde",
            "subset_mix",
            "image_tail",
            "instance_thresholds",
            "weight_gradients",
            "logit_balance",
        )
        and "split" in data
    ):
        require(
            data.split.str.lower().eq("train").all(),
            "Use original training coordinates or contribution logs only",
        )
    if "demo" in data:
        require(demo, "Demonstration CSV requires --demo")
    return data
