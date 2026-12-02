# NICE Error Tolerance — frozen export (2026-12-02)

Source repository: wangteng1111/cots-LAMCTS
Source results snapshot: f830e51df49f7a9b548b2033df1949abcb0315d0

## Contents
- remote/artifacts: byte-preserved JSONL, baseline JSON, parameter name/shape lists, manifests, plan JSON, summaries, pilots, error files, logs for all three runs.
- remote/results and remote/finals: original run metadata, including code commits and exit status.
- validation: three exact executed scripts, copied by original Git blob SHA.
- selection.json: authoritative inclusion/exclusion and cohorts.
- source_index.json: original source blob IDs.
- audit.py: standard-library-only independent recomputation; run `python3 audit.py` from the archive root. Creates derived/ with trial CSV, baseline CSV, parameter masks CSV, per-level statistics CSV, 10/20/30 cohort results, and integrity JSON. Originals are not overwritten.

## Evidence status
Raw rows contain model, sigma_pct, trial (0..99), seed, score, seconds, manifest_sha256. No standalone per-trial correct/total, loss or PPL fields were recorded. For classification correct is derived from score * subset_size with integer consistency checks. For inverse PPL, PPL=1/score and mean token NLL=-ln(score) are derived, not independently recorded; 8192 tokens in disjoint 512-token windows => 8176 scored transitions. Seeds are integers; read CSV seed as text or int64, not Excel floating-point. Retention is score / clean subset score (not full baseline). Detection score is COCOeval stats[0], with an empty-prediction zero and max(0,score) clipping; per-image predictions were not stored.

A2 uses 100 COCO images, old A+ YOLOv8 uses 1000. A2 YOLOv8 is selected. A+ old raw has 259 rows; GPT-2 A2 has 1000 rows but only lm_head.weight was perturbed. 28 selected models x 1000 = 28000; all raw records in this frozen snapshot = 29259, not 29256. No remaining models have been rerun.

## Perturbation coverage
Eligible nn.Linear, nn.Conv1d/2d/3d weight and nn.MultiheadAttention.in_proj_weight; shared Python Parameter object IDs deduplicated (not guaranteed storage-alias dedup); original FP32 copies, FP32 relative Gaussian samples, copied into FP16 model. No bias or norm affine perturbation by this rule. No retraining or calibration. Does not cover arbitrary custom projection classes, positional/embedding weights or other parameters unless aliased with eligible weight (e.g. tied lm_head). GPT-2 HF Conv1D omitted. Parameter names/shapes are in baseline JSON. Exact runtime checkpoint revision hashes, full dependency freeze, physical device calibration, and proof of full effective-weight coverage were not recorded. Qwen lm_head may share embeddings; aliasing is not reconstructible from baseline JSON alone.

CLIP mask: text_model 37748736; vision_model 87293952; visual_projection 393216; text_projection 262144. Both text and image features recalculated each realization, tokenized prompts and subset images cached, not text features. Prompt template: a photo of a {}. See A2 script lines 302-341.
Qwen: lines 342-367, score=exp(-mean NLL)=1/PPL. Retention=PPL_clean/PPL_noisy. No cross-task causal comparisons.
COCO: lines 234-301 and 369-410, 100 images with all 80 categories, same IDs for final four detectors. YOLO letterbox 640, conf=.001, NMS IoU=.7 max_det=300 where applicable; v10 end-to-end branch; DETR threshold=.001. ImageNet five images per class, 5000 stratified images, same manifest but model-specific transforms. SST-2 validation 872.
CLIP 20% retention=35.80536912751678%; round once to 35.81%. YOLO11n 20%,30% raw minimum is exactly zero under evaluator's zero/clamp convention.

## Independent KANalogue work
Public code at https://github.com/tangjr23/KANalogue/tree/f8d54dc35add823c131ff6695d00e653d2cf86fa ; noise/plot code kanalogue/cli/noise.py. Six original MLP CSV files and historical run configurations were not located in the accessible repository/Library. Do not infer size-specific endpoints from figure pixels or substitute the main KANalogue coefficient experiment. Keep independent.
