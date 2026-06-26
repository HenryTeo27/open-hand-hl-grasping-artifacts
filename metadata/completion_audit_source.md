# Evidence Completion Audit

This audit is generated from `roadmap_coverage_audit.csv`. It records what is complete and where the evidence lives.

| Roadmap item | Status | Primary artifact |
|---|---|---|
| V4.0 historical held-out 120 autopsy table | complete | `tables/v4_0_root_cause_case_stage_autopsy.csv` |
| seen vs novel split | complete | `tables/seen_vs_novel_split.csv` |
| candidate oracle coverage | complete | `tables/v4_1_old120_selector_oracle_gap.csv; tables/v4_0_root_cause_case_stage_autopsy.csv` |
| gate decomposition table | complete_proxy | `tables/gate_funnel_proxy.csv; tables/evaluator_sensitivity_summary.csv` |
| single-family upper-bound result | complete | `tables/single_family_upperbound_summary.csv` |
| V4.1 old-dev result | complete | `tables/v4_1_olddev_vs_fresh_gap.csv` |
| V4.1 historical fresh held-out result or negative result | complete | `tables/family_success_comparison.csv` |
| V3 matched shared-suite V4.0/V4.1 equal-K comparison | complete | `results/open_hand_hl/paper_v3/paired/matched_v4_0_vs_v4_1_k6_120/paired_summary.json` |
| V3 V4.1 same-suite no-extra-anchor ablation | complete | `results/open_hand_hl/paper_v3/paired/matched_v4_1_no_extra_vs_full_k6_120/paired_summary.json` |
| V3 K-sensitivity / best-of-K analysis | complete | `results/open_hand_hl/paper_v3/analysis/budget_sensitivity_k1_k3_k6/budget_sensitivity.csv` |
| V4.1 ablation table | complete_diagnostic | `tables/v4_0_v4_1_baseline_ablation_summary.csv` |
| baseline comparison table | complete | `tables/v4_0_v4_1_baseline_ablation_summary.csv` |
| operating-envelope / difficulty ladder figure | complete_descriptive | `tables/operating_envelope_bins.csv; figures/v4_1_size_operating_envelope.svg` |
| token/compute efficiency table | complete_with_boundary | `tables/evaluation_cost_summary.csv` |
| replay gallery | complete | `replay_gallery_manifest.csv; media/render_manifest.json` |
| contact graph | complete | `tables/fresh_blind_full_replay_contact_graph_edges.csv; tables/fresh_blind_full_replay_contact_graph_summary.csv` |
| claim-boundary document | complete | `claim_boundary.md` |
| artifact manifest / seed list / policy hash / evaluator hash | complete_manifest_boundary | `manifests/source_artifact_manifest.csv` |
| affordance confusion audit | complete | `tables/v4_1_affordance_summary.csv; tables/v4_1_affordance_cases.csv` |
| topology repair causal chain | complete | `tables/topology_repair_causal_chain.csv` |
| policy representation complexity analysis | complete | `tables/policy_representation_complexity.csv` |
| negative result preservation | complete | `tables/case_taxonomy_dataset.csv; tables/failure_stage_and_reason_summary.csv` |

## Boundary Notes

- Rows marked `complete_proxy`, `complete_descriptive`, `complete_diagnostic`, or `complete_with_boundary` are usable paper evidence only with that boundary stated.
- Exact V4/V4.1 token costs are not available in local machine logs. The package includes candidate-evaluation counts for V4/V4.1 and historical in-house token/cost rows from `hl-grasping-paper/paper/tables/result_numbers.json`.
- Full contact graph rows cover the selected historical V4.0/V4.1 held-out trajectories, not every candidate/oracle trajectory.
- No training or policy tuning is performed by the package generator.
