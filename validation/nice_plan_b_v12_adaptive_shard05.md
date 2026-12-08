# B1.2 Adaptive shard05 continuation

Uses the identical validated shard04 high-et-first-defer-detection-v2 scheduler, with only PREVIOUS_SHARD updated to shard04. No changes to priority thresholds, deferred detection families, base/extension ordering, 1000 trials per level, immutable perturbation engine, registry, seeds, masks, metrics, persistent store or GPU telemetry. Startup re-audits existing records, reads the preceding shard's local scheduler snapshot, compiles the Python files and runs the same priority assertions. See nice_plan_b_v12_adaptive_shard04.md for policy details.
