# B1.2 Adaptive shard07 continuation

Scheduler copied from shard06 with only PREVIOUS_SHARD changed to shard06. Preserve high-et-first-defer-detection-v2, all base and extension levels, eligibility, trial counts, perturbation engine, registry, seeds, masks, metrics, shared store and telemetry. Runtime re-audits existing rows and resumes from the local store. Previous shard finalized with exit code 0; its last scheduler snapshot is not the definitive local row count.
