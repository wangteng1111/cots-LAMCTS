"""Plan B V1.1 candidate registry. No unverified model is counted as completed."""
import nice_weight_variation_plan_a2_v10 as a2
import nice_weight_variation_plan_a31_v10 as a31
REG={}
def add(n,adapter,checkpoint,cohort,origin,**kw):
    if n in REG:raise ValueError(n)
    REG[n]=dict(adapter=adapter,checkpoint=checkpoint,cohort=cohort,origin=origin,**kw)
for n,(ck,ds,metric) in a2.PLAN.items():
    adapter=("legacy_yolo" if n.startswith("yolo") else "legacy_detr" if n=="detr" else "legacy_seg" if n=="deeplab" else "legacy_bert" if n in ("roberta","albert","electra","deberta") else "legacy_clip" if n=="clip" else "llm" if n in ("qwen","gpt2") else "legacy_vision")
    cohort="wikitext" if adapter=="llm" else ds
    add(n,adapter,ck,cohort,"A2",metric=metric)
for n,(ck,adapter) in {
"resnet":("resnet50.a1_in1k","legacy_vision"),"convnext":("convnext_tiny.fb_in1k","legacy_vision"),"efficientnet":("efficientnet_b0.ra_in1k","legacy_vision"),"mobilenet":("mobilenetv3_large_100.ra_in1k","legacy_vision"),"swin":("swin_tiny_patch4_window7_224.ms_in1k","legacy_vision"),"dino":("facebookresearch/dinov2:main/dinov2_vits14_lc","legacy_vision"),"distilbert":("distilbert/distilbert-base-uncased-finetuned-sst-2-english","legacy_bert"),"vit":("vit_base_patch16_224.augreg_in21k_ft_in1k","legacy_vision"),"mixer":("mixer_b16_224.goog_in21k_ft_in1k","legacy_vision"),"bert":("textattack/bert-base-uncased-SST-2","legacy_bert")}.items():
    add(n,adapter,ck,"GLUE SST-2 validation" if adapter=="legacy_bert" else "ImageNet-1K val","A/A+")
for n,(kind,ck,size) in a31.CANDIDATES.items():
    add(n,kind,ck,"wikitext" if kind=="llm" else "ImageNet-1K val","A3",nominal_billion=size)
assert len(REG)==57,len(REG)
for n,ck in {
"convnextv2tiny":"convnextv2_tiny.fcmae_ft_in1k","convnextv2base":"convnextv2_base.fcmae_ft_in1k","convnextv2huge":"convnextv2_huge.fcmae_ft_in22k_in1k","deit3small":"deit3_small_patch16_224.fb_in1k","deit3base":"deit3_base_patch16_224.fb_in1k","swinv2base":"swinv2_base_window12_192.ms_in22k","beitv2base":"beitv2_base_patch16_224.in1k_ft_in22k_in1k","efficientnetv2s":"tf_efficientnetv2_s.in21k_ft_in1k","fastvit":"fastvit_sa24.apple_in1k","mobilevitv2":"mobilevitv2_100.cvnets_in1k","efficientformerv2":"efficientformerv2_s2.snap_dist_in1k","repvit":"repvit_m1_5.dist_in1k","hiera":"hiera_base_224.mae_in1k_ft_in1k","dinov3":"DINOv3 ViT-B/16 (classification head TBD)"}.items():
    add(n,"legacy_vision" if n!="dinov3" else "pending",ck,"ImageNet-1K val","new",needs="verify exact supervised checkpoint and class ordering")
for n,ck in {
"llama32_1b":"meta-llama/Llama-3.2-1B","llama32_3b":"meta-llama/Llama-3.2-3B","llama31_8b":"meta-llama/Llama-3.1-8B","gemma2_2b":"google/gemma-2-2b","gemma2_9b":"google/gemma-2-9b","gemma3_1b":"google/gemma-3-1b-pt","gemma3_4b":"google/gemma-3-4b-pt","gemma3_12b":"google/gemma-3-12b-pt","gemma4_12b":"Gemma 4 12B (exact base checkpoint TBD)","qwen35_4b":"Qwen3.5-4B-Base (exact checkpoint TBD)","qwen35_9b":"Qwen3.5-9B-Base (exact checkpoint TBD)","olmo3_7b":"allenai/Olmo-3-7B-Base","phi2":"microsoft/phi-2","phi4":"microsoft/phi-4","mamba2":"state-spaces/mamba2-2.7b","deepseekmoe":"deepseek-ai/deepseek-moe-16b-base"}.items():
    pending=n in ("gemma3_4b","gemma3_12b","gemma4_12b","qwen35_4b","qwen35_9b","mamba2","deepseekmoe")
    add(n,"pending" if pending else "llm",ck,"wikitext","new",needs="verify access, architecture, task semantics and complete parameter coverage")
for n,ck in {"yolov5s":"YOLOv5s","yolov7":"YOLOv7","yolov9c":"YOLOv9c","yolo11x":"yolo11x.pt","yolo26s":"YOLO26s","rtdetr":"RT-DETR R50","rtdetrv2":"RT-DETRv2-S","dfine":"D-FINE-L"}.items():
    add(n,"legacy_yolo" if n=="yolo11x" else "pending",ck,"COCO val2017","new",needs="verify output decoding and class mapping")
for cohort,items in [
("segmentation_depth",{"segformerb0":"SegFormer-B0","segformerb5":"SegFormer-B5","mask2former":"Mask2Former Swin-B","upernet":"UPerNet Swin-B","sam":"SAM ViT-B","sam2":"SAM 2.1 Hiera-Small","yolo11seg":"YOLO11s-seg","depthanything":"Depth Anything V2-S"}),
("audio",{"whispertiny":"Whisper-Tiny","whispermedium":"Whisper-Medium","whisperlarge":"Whisper-Large-v3-Turbo","wav2vec2":"wav2vec2 Base","wavlm":"WavLM Base+","ast":"AST"}),
("multimodal",{"clipl":"CLIP ViT-L/14","siglip2":"SigLIP 2 Base","blip2":"BLIP-2 OPT-2.7B","qwen25vl":"Qwen2.5-VL-3B","llava":"LLaVA-1.5-7B","paligemma2":"PaliGemma 2-3B"}),
("nlp",{"modernbert":"ModernBERT-Base","debertal":"DeBERTa-v3-Large","t5":"T5-Base","bart":"BART-Large-MNLI"}),
("diffusion",{"sdxl":"Stable Diffusion XL","sd35":"Stable Diffusion 3.5 Medium"})]:
    for n,ck in items.items():add(n,"pending",ck,cohort,"new",needs="task-specific frozen data, checkpoint and metric adapter not yet validated")
assert len(REG)==121,len(REG)
# Previous failures deliberately retained. No random classification head or unsupported SSM silently accepted.
for n in ("vmamba","electra","deberta"):
    REG[n]["adapter"]="pending";REG[n]["needs"]="historical failure: architecture or verified SST-2 head required"
REG["mistral7b"]["needs"]="protobuf/tokenizer dependencies; preflight required"
REG["swinlarge"]["needs"]="strict checkpoint compatibility; derived attention buffers only may be dropped"
