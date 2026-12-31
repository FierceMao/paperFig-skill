"""Dispatch table for paper-specific visual and statistical recipes."""

from .pblo_density import plot_density
from .fal_panels import plot_fal_clients, plot_fal_factors
from .fal_compare import plot_fal_comparison
from .grab_dynamics import plot_grab_gradients, plot_grab_prior, plot_grab_matrix
from .grab_comparison import (
    plot_grab_class, plot_grab_scope, plot_grab_suffix, plot_grab_sweep, plot_grab_target,
)
from .mask_checks import plot_overlap, plot_surface
from .region_terms import plot_penalties, plot_sharpening
from .region_compare import plot_radar as plot_region_radar, plot_lambda, plot_dsc_violin
from .region_overlay import plot_overlays
from .voxel_metrics import plot_voxel_budget, plot_voxel_counts, plot_voxel_focal, plot_intensity
from .voxel_logits import plot_voxel_logits, plot_read_shift
from .patient_checks import plot_rare, plot_ece, plot_patients, plot_patient_dots
from .metric_conventions import plot_empty, plot_ties, plot_ordinal
from .cost_envelopes import plot_roc_envelope, plot_sampling_cost
from .cost_intervals import plot_cost_difference, plot_cost_interval
from .continual import plot_exemplar_sweep, plot_lws_weights, plot_task_gradients
from .rank_matrices import plot_rank_matrices
from .subpopulation import plot_shift_profile, plot_stage_balance, plot_worst_gain
from .zero_targets import plot_target_gains
from .pblo_stats import plot_significance, plot_sensitivity
from .resampling import plot_rbu, plot_difficulty, plot_chre_samples
from .robustness import plot_box, plot_noise_auc, plot_noise_kde
from .benchmark import plot_pairwise, plot_cost, plot_win_matrix, plot_runtime
from .diagnostics import plot_diversity, plot_loss, plot_reliability, plot_paired_curves
from .recognition import plot_effective, plot_norm, plot_class_confusion, plot_phase, plot_experts
from .factorial import plot_long_tail, plot_node_counts, plot_scale, plot_emco
from .climb import plot_inventory as plot_climb_inventory, plot_robustness
from .simplicial import plot_conover, plot_shapes, plot_sweep
from .mc_geometry import (
    plot_orbits,
    plot_binary as plot_mc_binary,
    plot_decomposition,
    plot_comparison as plot_mc_comparison,
)
from .mc_noise import plot_noise as plot_mc_noise, plot_affected, plot_counts as plot_mc_counts
from .rb_scores import plot_energy, plot_radar
from .rb_space import plot_potential, plot_spaces
from .evaluation import plot_skew, plot_cost_curves, plot_pr_gain
from .multilabel import plot_cooccurrence, plot_pseudo, plot_confidence, plot_marginal
from .vision import plot_gradients, plot_segmentation, plot_class_accuracy, plot_open_gain
from .shift import plot_anomaly, plot_federated, plot_subgroups, plot_shift
from .regression import plot_label_error, plot_target_surface
from .streams import plot_decayed, plot_prequential, plot_stream
from .recommendation import plot_item_drift, plot_item_overlap, plot_recommendation_rate
from .rare_labels import plot_inventory, plot_fewshot
from .generation import plot_generated, plot_score_field
from .generation_quality import (
    plot_diffusion_sweep,
    plot_fid_by_class,
    plot_fid_gain,
    plot_fid_progress,
)
from .incremental import plot_incremental, plot_pu
from .locality import plot_coverage, plot_diversity_plane, plot_outcomes
from .classic_sampling import plot_smote, plot_adg, plot_mesa, plot_am_risk
from .posthoc import plot_posthoc
from .semi_tail import plot_heads, plot_ssl_grid, plot_prior_path, plot_test_confusion
from .graph_experiments import plot_topology, plot_margin
from .open_world import plot_ood_errors, plot_adapt
from .frequency_profiles import plot_popularity, plot_feature_age
from .disjuncts import plot_rule_bins, plot_ec
from .federated import plot_client_counts, plot_aggregation
from .group_trajectories import plot_group_paths
from .pu_trials import plot_pu_trials
from .active_queries import plot_pool_accuracy, plot_yield, plot_acquisition_bins
from .self_paced import plot_hardness, plot_overlap_auc
from .optimization import plot_metric_paths, plot_replay_gradients
from .neighborhood import plot_association, plot_nb_outcomes, plot_neighborhoods
from .sampling_budget import plot_budget_prior, plot_rbu_sweep
from .object_centers import plot_centers
from .lvis_inventory import plot_inventory as plot_lvis_inventory
from .lvis_inventory import plot_instance_ranks, plot_agreement
from .lvis_growth import plot_frequency_growth
from .lvis_eval import plot_evaluation_caps, plot_mask_budget
from .lvis_simulation import plot_subset_ap
from .acsl import plot_image_tail, plot_instance_thresholds, plot_ap_windows
from .detector_profiles import plot_detector_profile
from .segmentation_profiles import plot_dice, plot_pixel_tail
from .event_ranges import plot_range_scores
from .point_adjustment import (
    plot_pa_trace,
    plot_pa_sweep,
    plot_pa_correlation,
    plot_uniform_pa,
    plot_window_fone,
)
from .event_affiliation import plot_event_timeline, plot_zone_scores
from .series_benchmark import (
    plot_series_examples,
    plot_ratio_scores,
    plot_vus_pair,
    plot_series_runtime,
)
from .series_ranks import plot_series_leaders, plot_series_ranking
from .rank_entropy import plot_rank_entropy

SOURCE_PLOTS = {
    "grab_trace": plot_grab_gradients,
    "grab_matrix": plot_grab_matrix,
    "grab_clients": plot_grab_gradients,
    "grab_prior": plot_grab_prior,
    "grab_scope": plot_grab_scope,
    "grab_class": plot_grab_class,
    "grab_suffix": plot_grab_suffix,
    "grab_target": plot_grab_target,
    "grab_pid": plot_grab_gradients,
    "grab_sweep": plot_grab_sweep,
    "fal_selectors": plot_fal_factors,
    "fal_groups": plot_fal_factors,
    "fal_clients": plot_fal_clients,
    "fal_benchmark": plot_fal_comparison,
    "fal_optimizer": plot_fal_comparison,
    "fal_population": plot_fal_comparison,
    "voxel_budget": plot_voxel_budget,
    "voxel_shift": plot_voxel_logits,
    "organ_shift": plot_voxel_logits,
    "lesion_shift": plot_voxel_logits,
    "voxel_methods": plot_voxel_logits,
    "organ_methods": plot_voxel_logits,
    "voxel_delta": plot_read_shift,
    "voxel_focal": plot_voxel_focal,
    "voxel_intensity": plot_intensity,
    "voxel_counts": plot_voxel_counts,
    "region_radar": plot_region_radar,
    "region_penalties": plot_penalties,
    "region_lambda": plot_lambda,
    "dsc_violin": plot_dsc_violin,
    "mask_overlay": plot_overlays,
    "region_temperature": plot_sharpening,
    "mask_hits": plot_overlap,
    "mask_edges": plot_overlap,
    "mask_size": plot_overlap,
    "mask_artifact": plot_surface,
    "rare_matrix": plot_rare,
    "ece_size": plot_ece,
    "patient_means": plot_patients,
    "patient_dots": plot_patient_dots,
    "empty_cases": plot_empty,
    "ap_ties": plot_ties,
    "grade_cost": plot_ordinal,
    "range_scores": plot_range_scores,
    "pa_trace": plot_pa_trace,
    "pa_sweep": plot_pa_sweep,
    "pa_correlation": plot_pa_correlation,
    "uniform_pa": plot_uniform_pa,
    "window_fone": plot_window_fone,
    "event_timeline": plot_event_timeline,
    "zone_scores": plot_zone_scores,
    "series_examples": plot_series_examples,
    "anomaly_ratio": plot_ratio_scores,
    "vus_pair": plot_vus_pair,
    "series_runtime": plot_series_runtime,
    "series_leaders": plot_series_leaders,
    "series_ranks": plot_series_ranking,
    "series_groups": plot_series_ranking,
    "rank_entropy": plot_rank_entropy,
    "object_centers": plot_centers,
    "image_cardinality": plot_lvis_inventory,
    "instance_ranks": plot_instance_ranks,
    "mask_scale": plot_lvis_inventory,
    "mask_agreement": plot_agreement,
    "category_growth": plot_frequency_growth,
    "subset_mix": plot_frequency_growth,
    "evaluation_caps": plot_evaluation_caps,
    "mask_budget": plot_mask_budget,
    "ap_subset": plot_subset_ap,
    "image_tail": plot_image_tail,
    "instance_thresholds": plot_instance_thresholds,
    "ap_windows": plot_ap_windows,
    "weight_gradients": plot_detector_profile,
    "positive_proposals": plot_detector_profile,
    "logit_balance": plot_detector_profile,
    "pixel_tail": plot_pixel_tail,
    "validation_dice": plot_dice,
    "dice_schedule": plot_dice,
    "pblo_density": plot_density,
    "pblo_marginal": plot_density,
    "pblo_significance": plot_significance,
    "pblo_sensitivity": plot_sensitivity,
    "rbu_field": plot_rbu,
    "difficulty": plot_difficulty,
    "chre_samples": plot_chre_samples,
    "chre_box": plot_box,
    "noise_auc": plot_noise_auc,
    "noise_kde": plot_noise_kde,
    "pairwise": plot_pairwise,
    "cost_tradeoff": plot_cost,
    "win_matrix": plot_win_matrix,
    "climb_inventory": plot_climb_inventory,
    "simple_shapes": plot_shapes,
    "mc_orbits": plot_orbits,
    "mc_binary": plot_mc_binary,
    "mc_decomposition": plot_decomposition,
    "mc_comparison": plot_mc_comparison,
    "mc_clean_counts": plot_mc_counts,
    "mc_noisy_counts": plot_mc_counts,
    "mc_noise": plot_mc_noise,
    "mc_affected": plot_affected,
    "simple_fone": plot_conover,
    "simple_mcc": plot_conover,
    "simple_sweep": plot_sweep,
    "climb_robust": plot_robustness,
    "climb_runtime": plot_runtime,
    "climb_fone_time": plot_runtime,
    "climb_bac_time": plot_runtime,
    "rb_radar": plot_radar,
    "rb_energy": plot_energy,
    "rb_spheres": plot_spaces,
    "rb_regions": plot_spaces,
    "rb_methods": plot_spaces,
    "diversity": plot_diversity,
    "phoneme_diversity": plot_diversity,
    "absolute_distance": plot_diversity,
    "loss_cdf": plot_loss,
    "reliability": plot_reliability,
    "paired_roc_pr": plot_paired_curves,
    "effective_n": plot_effective,
    "weight_norm": plot_norm,
    "class_confusion": plot_class_confusion,
    "phase_error": plot_phase,
    "expert_usage": plot_experts,
    "lt_grid": plot_long_tail,
    "lt_average": plot_long_tail,
    "node_counts": plot_node_counts,
    "scale_auc": plot_scale,
    "emco_gamma": plot_emco,
    "minority_field": plot_potential,
    "majority_error": plot_skew,
    "cost_curve": plot_cost_curves,
    "pr_gain": plot_pr_gain,
    "label_sampling": plot_cooccurrence,
    "text_cooccurrence": plot_cooccurrence,
    "soft_pseudo": plot_pseudo,
    "label_confidence": plot_confidence,
    "class_mass": plot_marginal,
    "gradient_ratio": plot_gradients,
    "segmentation": plot_segmentation,
    "class_accuracy": plot_class_accuracy,
    "open_gain": plot_open_gain,
    "anomaly_labels": plot_anomaly,
    "federated_mix": plot_federated,
    "worst_group": plot_subgroups,
    "label_shift": plot_shift,
    "label_error": plot_label_error,
    "target_surface": plot_target_surface,
    "online_recall": plot_prequential,
    "stream_gmean": plot_stream,
    "rule_coverage": plot_coverage,
    "win_stack": plot_outcomes,
    "kappa_plane": plot_diversity_plane,
    "pu_risk": plot_pu,
    "incremental": plot_incremental,
    "generated_mix": plot_generated,
    "diffusion_field": plot_score_field,
    "smote_tree": plot_smote,
    "smote_recall": plot_smote,
    "sampler_panels": plot_adg,
    "mesa_budget": plot_mesa,
    "am_risk": plot_am_risk,
    "posthoc_pair": plot_posthoc,
    "head_sampler": plot_heads,
    "ssl_grid": plot_ssl_grid,
    "prior_path": plot_prior_path,
    "ssl_test": plot_test_confusion,
    "topology_sweep": plot_topology,
    "graph_margin": plot_margin,
    "ood_errors": plot_ood_errors,
    "ood_adapt": plot_adapt,
    "popularity": plot_popularity,
    "feature_cosine": plot_feature_age,
    "client_counts": plot_client_counts,
    "aggregate_accuracy": plot_aggregation,
    "group_penalty": plot_group_paths,
    "group_adjustment": plot_group_paths,
    "pu_f1": plot_pu_trials,
    "pu_meta_f1": plot_pu_trials,
    "disjunct_bins": plot_rule_bins,
    "error_concentration": plot_ec,
    "query_accuracy": plot_pool_accuracy,
    "query_yield": plot_yield,
    "query_noise": plot_pool_accuracy,
    "query_tail": plot_acquisition_bins,
    "hardness_bins": plot_hardness,
    "overlap_auc": plot_overlap_auc,
    "metric_paths": plot_metric_paths,
    "replay_gradients": plot_replay_gradients,
    "item_drift": plot_item_drift,
    "recommendation_rate": plot_recommendation_rate,
    "item_overlap": plot_item_overlap,
    "decayed_gmean": plot_decayed,
    "label_inventory": plot_inventory,
    "fewshot_recall": plot_fewshot,
    "fid_gain": plot_fid_gain,
    "diffusion_weight": plot_diffusion_sweep,
    "guidance_curve": plot_diffusion_sweep,
    "fid_by_class": plot_fid_by_class,
    "fid_progress": plot_fid_progress,
    "minority_types": plot_neighborhoods,
    "rbu_sweep": plot_rbu_sweep,
    "nb_outcomes": plot_nb_outcomes,
    "type_ranks": plot_association,
    "budget_prior": plot_budget_prior,
    "roc_envelope": plot_roc_envelope,
    "sampling_cost": plot_sampling_cost,
    "cost_interval": plot_cost_interval,
    "cost_difference": plot_cost_difference,
    "shift_profile": plot_shift_profile,
    "worst_gain": plot_worst_gain,
    "stage_balance": plot_stage_balance,
    "dir_zero_gain": plot_target_gains,
    "rank_zero_gain": plot_target_gains,
    "rank_matrices": plot_rank_matrices,
    "exemplar_sweep": plot_exemplar_sweep,
    "lws_weights": plot_lws_weights,
    "task_gradients": plot_task_gradients,
}
