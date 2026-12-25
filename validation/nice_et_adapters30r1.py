"""Process-local Shard 30R1 fixes for the pinned SigLIP2 and CTC candidates."""
import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace


def _ctc_conv(model, b):
    """Expose the effective kernel to B1.2, without perturbing norm factors."""
    import torch
    from torch.nn.utils import parametrize, remove_weight_norm

    key = "wav2vec2.encoder.pos_conv_embed.conv"
    conv = model.get_submodule(key)
    if model.config.model_type != "wav2vec2" or not isinstance(conv, torch.nn.Conv1d):
        raise RuntimeError("unexpected Wav2Vec2 positional layer")
    if parametrize.is_parametrized(conv, "weight"):
        transforms = conv.parametrizations.weight
        if len(transforms) != 1 or type(transforms[0]).__name__ != "_WeightNorm":
            raise RuntimeError("unexpected positional kernel parametrization")
        kind = "weight_norm"
    elif hasattr(conv, "weight_g") and hasattr(conv, "weight_v"):
        kind = "legacy_weight_norm"
    elif isinstance(conv.weight, torch.nn.Parameter):
        return
    else:
        raise RuntimeError("unsupported positional kernel")
    with torch.no_grad():
        # Also refreshes the legacy forward hook before recording the kernel.
        source = next(conv.parameters())
        x = torch.linspace(-1, 1, steps=conv.in_channels * 16,
                           device=source.device, dtype=source.dtype).reshape(1, conv.in_channels, 16)
        ref = conv(x)
        weight = conv.weight.detach().clone()
        if kind == "weight_norm":
            parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
        else:
            remove_weight_norm(conv)
        if (not isinstance(conv.weight, torch.nn.Parameter) or
                not torch.equal(weight, conv.weight) or not torch.equal(ref, conv(x))):
            raise RuntimeError("positional kernel materialization changed clean values")
    b.emit("wav2vec2", "positional_conv", dict(layer=key, source=kind,
           exact_effective_weight=True, exact_test_output=True, shape=list(weight.shape)))


def _siglip_masks(original, b, model):
    entries, aliases, excluded, unknown = original(model)
    key = "vision_model.head.probe"
    if key in unknown:
        head = model.get_submodule("vision_model.head")
        if (type(head).__name__ not in ("SiglipMultiheadAttentionPoolingHead",
                                       "Siglip2MultiheadAttentionPoolingHead") or
                tuple(head.probe.shape) != (1, 1, 768) or
                model.config.vision_config.hidden_size != 768):
            raise RuntimeError("unexpected SigLIP pooling query")
        for item in excluded:
            if item["name"] == key:
                item["reason"] = "fixed_auxiliary_pooling_query"
        unknown = [k for k in unknown if k != key]
        b.emit("siglip2", "mask_inventory", dict(fixed={key: list(head.probe.shape)},
               unmapped=unknown, eligible=len(entries)))
    return entries, aliases, excluded, unknown


def install(n, worker):
    """Install once before execute() in the isolated CPU or GPU worker."""
    if n == "wav2vec2":
        audit = worker.audit_load

        def load(name, cls, meta):
            if name != n or meta["repo"] != "facebook/wav2vec2-base-960h":
                raise RuntimeError("unexpected CTC candidate")
            # Use identical CPU reduction settings for the norm in both stages.
            import torch
            previous = torch.get_num_threads()
            try:
                torch.set_num_threads(2)
                model = audit(name, cls, meta)
                _ctc_conv(model, worker.b)
                return model
            finally:
                torch.set_num_threads(previous)

        worker.audit_load = load
        worker.old.POLICIES[n] += ", perturb effective positional convolution weight after exact materialization"
    elif n == "siglip2":
        worker.b.masks = partial(_siglip_masks, worker.b.masks, worker.b)
        worker.extra.siglip_model = partial(_siglip_model, worker)
        worker.old.POLICIES[n] += ", local config selects architecture, fixed pooling query"


def _siglip_model(worker, n, dev, meta, probe=False):
    # Preserve the original campaign's prompts, manifest, processor and scoring.
    import torch
    import transformers as tr
    from torchvision.models import ResNet50_Weights
    if n != "siglip2" or meta["repo"] != "google/siglip2-base-patch16-224":
        raise RuntimeError("unexpected SigLIP candidate")
    b = worker.b
    cfg = tr.AutoConfig.from_pretrained(meta["path"], local_files_only=True, trust_remote_code=False)
    if cfg.model_type not in ("siglip", "siglip2"):
        raise RuntimeError("unexpected SigLIP family")
    cls = tr.SiglipModel if cfg.model_type == "siglip" else tr.Siglip2Model
    model = worker.extra.checked_model(cls, meta)
    if type(model) is not cls or model.config.model_type != cfg.model_type:
        raise RuntimeError("wrong SigLIP architecture")
    b.emit(n, "architecture", dict(revision=meta["revision"], model_type=cfg.model_type,
                                   architecture=cls.__name__))
    proc = tr.AutoProcessor.from_pretrained(meta["path"], local_files_only=True, trust_remote_code=False)
    pt=b.Probe(model) if probe else b.Noise(model,dev)
    ds=b.old.find_imagenet(lambda x:x)
    groups=[[] for _ in range(1000)]
    for i,y in enumerate(ds.targets):groups[y].append(i)
    if len(ds)!=50000 or any(len(g)!=50 for g in groups):raise RuntimeError("ImageNet layout differs")
    rng=random.Random(20261201);idx=sorted(i for g in groups for i in rng.sample(g,5))
    paths=[str(Path(ds.samples[i][0]).relative_to(ds.root)) for i in idx];mh=b.old.digest(paths)
    if mh!=b.read(b.JOB.parent/"nice-et-b-v12-store/models/clip/baseline.json")["manifest_sha256"]:raise RuntimeError("ImageNet manifest differs from CLIP")
    prompts=["a photo of a "+x+"." for x in ResNet50_Weights.IMAGENET1K_V1.meta["categories"]]
    b.emit(n,"manifest",{"samples":paths,"sha256":mh,"class_to_idx":ds.class_to_idx,"prompts":prompts})
    tok=proc.tokenizer(prompts,padding="max_length",max_length=64,truncation=True,return_tensors="pt")
    m=SimpleNamespace(model=model,pert=pt,manifest=mh,batch=32,cache=None)
    def evaluate(full=False):
        # Use model's own processor, shared ImageNet class/sample order.
        indices=range(len(ds)) if full else idx
        text={k:v.to(dev) for k,v in tok.items()}
        c=total=0;new=[]
        with torch.inference_mode():
            for j in range(0,len(indices),m.batch):
                b.old.check()
                if not full and m.cache is not None:
                    batch,y=m.cache[j//m.batch]
                else:
                    images=[];ys=[]
                    for i in indices[j:j+m.batch]:
                        x,y=ds[i];images.append(x);ys.append(y)
                    batch=dict(proc.image_processor(images=images,return_tensors="pt"));y=torch.tensor(ys)
                    if not full:new.append((batch,y))
                inp={k:v.to(device=dev,dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in batch.items()}
                z=model(**text,**inp).logits_per_image
                if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite SigLIP logits")
                if z.shape!=(len(y),1000):raise RuntimeError("SigLIP logits/class mapping mismatch")
                c+=int((z.argmax(-1)==y.to(dev)).sum());total+=len(y)
        if not full and m.cache is None:m.cache=new
        if total!=len(indices):raise RuntimeError("SigLIP evaluation count mismatch")
        return c/total
    m.eval=evaluate
    return m
