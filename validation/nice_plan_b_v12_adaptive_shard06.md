# B1.2 Adaptive shard06 continuation

Identical validated shard05 scheduler, except PREVIOUS_SHARD now references shard05. No changes to high-et-first-defer-detection-v2 priority policy, base and extension levels, extension eligibility, trial counts, perturbation engine, registry, seeds, masks, metrics, persistent store, or telemetry. Startup re-audits inherited records and runs the original assertions. See nice_plan_b_v12_adaptive_shard04.md for policy details.
