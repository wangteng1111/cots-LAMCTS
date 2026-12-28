"""One isolated preparation, replay or scoring process. Never publish directly."""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import re
import shutil
import sys
import time
import traceback

import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex
import nice_plan_b_shard20_retry_worker_v01 as old
import nice_plan_b_repair_shard24_worker_v01 as cache
import nice_et_campaign_extra_v01 as extra
from nice_plan_b_v12_shards36_40 import (ALL, ART, JOB, LEVELS, REPLAY, ROOT, directory,
                                        jid, require, read_optional, validate, protocol, artifact_tag, ISOLATED)

VISION={"vmamba":"vmamba_tiny","dinov3":"vit_base_patch16_dinov3"}
REPOS=dict(old.CHECKPOINTS, wavlm="patrickvonplaten/wavlm-libri-clean-100h-base-plus",
           sam2="facebook/sam2.1-hiera-small")
SPECIAL=ISOLATED
LM=set(ALL)-set(VISION)-{"sam2","wavlm"}


def local_snapshot(n,repo,pin):
    base=cache.repo_cache(repo)
    for root in dict.fromkeys([base.parent,b.HF_OLD/"hub",b.HF_BIG/"hub",ex.ORIGINAL/"hf/hub"]):
        folder=root/base.name
        ref=folder/"refs/main"
        rev=pin or (ref.read_text().strip() if ref.is_file() else None)
        if rev:
            try:
                meta=cache.check_snapshot(folder,rev,repo,n=="wavlm")
            except FileNotFoundError:
                continue
            if n in LM and not any(x in meta["files"] for x in ("tokenizer.json","tokenizer.model")):
                continue
            if n in ("wavlm","sam2") and "preprocessor_config.json" not in meta["files"]:
                continue
            return meta


def prepare(n,i):
    from huggingface_hub import HfApi,hf_hub_download
    cache.ACTIVE=n
    b.STORE=directory(n).parent.parent
    p=b.md(n)
    tag=None
    if n in VISION:
        import timm
        tags=sorted(tag for tag in timm.list_models(VISION[n]+"*",pretrained=True,include_tags=True)
                    if tag.split(".")[0]==VISION[n])
        for option in tags:
            cfg=timm.get_pretrained_cfg(option)
            if cfg and cfg.num_classes==1000 and cfg.hf_hub_id and cfg.hf_hub_id.startswith("timm/"):
                repo,tag=cfg.hf_hub_id,option
                break
        b.emit(n,"vision_inventory",dict(tags=tags,selected=tag,version=timm.__version__))
        require(tag,"no verified trained ImageNet head in timm")
    else:
        repo=REPOS.get(n,b.REG[n]["checkpoint"])
    prior=read_optional(ROOT/jid(36)/"artifacts"/(n+"_access.json"))
    pin=old.PINS.get(n) or prior.get("revision")
    if prior:
        require(prior["repo"]==repo and prior["revision"]==pin,"pin conflict")
    meta=local_snapshot(n,repo,pin)
    if meta:
        pin=meta["revision"]
    elif i>36 and read_optional(ROOT/jid(36)/"artifacts"/(n+"_prepare_result.json")).get("state")=="access_denied":
        return dict(state="access_denied",reason="no newly verified local snapshot")
    elif i==36:
        info=HfApi().model_info(repo,revision=pin,timeout=30,files_metadata=True)
        require((not pin or pin==info.sha) and re.fullmatch("[0-9a-f]{40}",info.sha),"revision")
        pin=info.sha
        expected=sum((f.size or 0) for f in info.siblings if cache.wanted(f.rfilename,n=="wavlm"))
        config=hf_hub_download(repo,"config.json",revision=pin)
        b.emit(n,"access",dict(repo=repo,revision=pin,bytes=expected,config_sha256=b.sha(config),
                               local=False,model_type=b.read(config).get("model_type")))
        return dict(state="metadata_only",revision=pin,bytes=expected)
    else:
        free=shutil.disk_usage(JOB).free
        require(free>prior.get("bytes",0)+8*1024**3,"insufficient disk reserve")
        meta=cache.snapshot(repo,pin,bin_ok=n=="wavlm")
    if prior.get("local"):
        require(prior["hash"]==b.digest(meta["files"]),"cache changed")
    b.emit(n,"access",dict(repo=repo,revision=meta["revision"],local=True,hash=b.digest(meta["files"])))
    if tag:
        b.atom(p/"selection.json",dict(tag=tag,repo=repo))
        b.atom(p/"extra_checkpoint.json",meta)
    b.atom(p/"snapshot.json",meta)
    return dict(state="prepared",revision=meta["revision"])


def strict_load(cls,meta,expected):
    import torch
    from packaging.version import Version
    safe="model.safetensors" in meta["files"] or "model.safetensors.index.json" in meta["files"]
    require(safe or (expected=="wavlm" and Version(torch.__version__.split("+")[0])>=Version("2.6")),
            "weights-only runtime required")
    model,info=cls.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False,
            weights_only=True,use_safetensors=safe,output_loading_info=True)
    require(model.config.model_type==expected and not any(info.get(k) for k in
            ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),"inexact task head")
    return model.eval()


def audio(meta,dev):
    import torch
    from transformers import AutoProcessor,WavLMForCTC
    data,xs=extra.audio_manifest(False)
    proc=AutoProcessor.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    net=strict_load(WavLMForCTC,meta,"wavlm")
    require(net.config.hidden_size==768 and net.config.num_hidden_layers==12 and
            net.lm_head.out_features==len(proc.tokenizer),"WavLM CTC head")
    batches=[proc(xs[i:i+8],sampling_rate=16000,return_tensors="pt",padding="longest",
                  return_attention_mask=True) for i in range(0,100,8)]
    @torch.inference_mode()
    def score(full=False):
        errs=total=seen=0
        for batch in batches:
            b.old.check()
            x={k:v.to(dev,torch.float16 if v.is_floating_point() else v.dtype) for k,v in batch.items()}
            out=net(**x).logits
            lengths=net._get_feat_extract_output_lengths(x["attention_mask"].sum(-1))
            ids=[z[:int(size)].tolist() for z,size in zip(out.argmax(-1),lengths)]
            for hyp in proc.batch_decode(ids,skip_special_tokens=True):
                ref=extra.words(data["rows"][seen]["text"])
                errs+=extra.edit_distance(ref,extra.words(hyp))
                total+=len(ref)
                seen+=1
        require(seen==100 and total>0,"ASR denominator")
        wer=errs/total
        require(not full or wer<=.4,"WER above admission floor")
        return dict(score=max(0.,1-wer),wer=wer,word_errors=errs,reference_words=total)
    return SimpleNamespace(model=net,pert=b.Noise(net,dev),eval=score,manifest=b.digest(data))


def segment(meta,dev):
    import torch
    import numpy as np
    from PIL import Image
    from transformers import Sam2Model,Sam2Processor
    net=strict_load(Sam2Model,meta,"sam2")
    proc=Sam2Processor.from_pretrained(meta["path"],local_files_only=True)
    data=b.read(ROOT/jid(34)/"candidate-store/models/sam/cohort.json")
    require(len(data["rows"])==100 and data==ex.make_cohort("sam",None,None),"SAM cohort drift")
    items=[]
    for row in data["rows"]:
        im=Image.open(row["image"]).convert("RGB")
        inp=proc(images=im,input_boxes=[[row["box"]]],return_tensors="pt")
        target=torch.from_numpy(np.array(Image.open(row["target"]))==row["label"])
        require(tuple(target.shape)==(im.height,im.width) and target.any(),"SAM target")
        items.append((inp,target))
    @torch.inference_mode()
    def score(full=False):
        results=[]
        for inp,y in items:
            b.old.check()
            x={k:v.to(dev,torch.float16 if v.is_floating_point() else v.dtype)
               for k,v in inp.items() if k in ("pixel_values","input_boxes","input_points","input_labels")}
            require("input_boxes" in x or "input_points" in x,"box prompt missing")
            z=net(**x,multimask_output=False).pred_masks.float().cpu()
            if not torch.isfinite(z).all():
                raise b.NumericFailure("nonfinite predicted mask")
            mask=proc.image_processor.post_process_masks(z,inp["original_sizes"])[0].squeeze().bool()
            require(mask.shape==y.shape,"mask size")
            results.append(int((mask&y).sum())/int((mask|y).sum()))
        val=sum(results)/len(results)
        require(not full or val>=.5,"SAM2 below baseline floor")
        return dict(score=val,images=len(results))
    return SimpleNamespace(model=net,pert=b.Noise(net,dev),eval=score,manifest=b.digest(data))


def language(n,meta,dev):
    import torch
    import transformers as tr
    cls=tr.AutoModelForCausalLM
    original=cls.from_pretrained
    def load(*args,**kwargs):
        net,info=original(*args,**kwargs)
        unexpected=info.get("unexpected_keys",[])
        allowed=("vision_tower.","multi_modal_projector.","model.vision_tower.","model.multi_modal_projector.")
        require(not info.get("error_msgs") and all(n.startswith("gemma3_") and x.startswith(allowed)
                for x in unexpected),"unaccounted model keys")
        require(not any("vision_tower" in key or "multi_modal_projector" in key
                        for key,_ in net.named_parameters()),"need isolated text path")
        special={k:list(t.shape) for k,t in net.named_parameters()
                 if k.split(".")[-1] not in ("weight","bias")}
        b.emit(n,"layout",dict(architecture=type(net).__name__,special=special,excluded=unexpected))
        if n=="mamba2":
            require(special=={f"backbone.layers.{k}.mixer.{leaf}":[80] for k in range(64)
                              for leaf in ("dt_bias","D","A_log")},"Mamba layout")
        elif n.startswith("qwen35"):
            cfg=getattr(net.config,"text_config",net.config)
            layers=[i for i,t in enumerate(getattr(cfg,"layer_types",[])) if t=="linear_attention"]
            require(layers and len(special)==2*len(layers) and all(
                sum(f"layers.{i}." in key and key.endswith("."+leaf) for key in special)==1
                for i in layers for leaf in ("dt_bias","A_log")),"unknown linear attention layout")
        else:
            require(not special,"unknown text parameters")
        return net,info
    cls.from_pretrained=staticmethod(load)
    if n in SPECIAL:
        original_mask=b.masks
        def isolated_mask(net):
            entries,aliases,excluded,unknown=original_mask(net)
            kept=[]
            for key in unknown:
                if key.rsplit(".",1)[-1] not in ("dt_bias","D","A_log"):
                    kept.append(key)
            for e in excluded:
                if e["name"].rsplit(".",1)[-1] in ("dt_bias","D","A_log"):
                    e["reason"]="fixed_recurrence_separate_diagnostic"
            return entries,aliases,excluded,kept
        b.masks=isolated_mask
    try:
        m=b.LLM(n,dev,Path(meta["path"]),meta["revision"])
    finally:
        cls.from_pretrained=original
        if n in SPECIAL:
            b.masks=original_mask
    if dev.type=="cuda" and (n in SPECIAL or n=="gemma3_1b"):
        tests=[]
        with torch.inference_mode():
            for length in (16,64,128,512):
                x=m.sub[:length].to(dev).unsqueeze(0)
                z=m.model(input_ids=x,use_cache=False).logits
                test=dict(length=length,finite=bool(torch.isfinite(z).all()))
                if n=="mamba2" and test["finite"]:
                    module=sys.modules[type(m.model).__module__]
                    flag="is_fast_path_available"
                    if getattr(module,flag,False):
                        old_flag=getattr(module,flag)
                        try:
                            setattr(module,flag,False)
                            ref=m.model(input_ids=x,use_cache=False).logits
                        finally:
                            setattr(module,flag,old_flag)
                        test["max_delta"]=float((ref-z).abs().max()) if torch.isfinite(ref).all() else None
                        test["reference_check"]=bool(torch.allclose(z,ref,rtol=.02,atol=.02))
                    else:
                        test["path"]="native_only"
                tests.append(test)
                b.emit(n,"length_scan",tests)
                require(test.get("reference_check",True),"native/accelerated mismatch")
                if not tests[-1]["finite"]:
                    break
    return m


def trial(m,n,a,k):
    sw,sb=b.seed(n,a,k,"w"),b.seed(n,a,k,"b")
    m.pert.apply(a/100,sw,sb)
    try:
        return dict(status="ok",reason=None,**b.evaluate(m))
    except (b.NumericFailure,b.large.NumericalFailure) as e:
        return dict(score=0.,status="numeric_failure",reason=str(e))


def score(n,gpu):
    import torch
    ex.identity()
    dev=b.old.init_torch(gpu)
    b.smoke(dev)
    b.offline()
    p=directory(n)
    b.STORE=p.parent.parent
    meta=b.read(p/"snapshot.json")
    require(all(b.sha(Path(meta["path"])/f)==h for f,h in meta["files"].items()),"weight drift")
    if n in LM:
        m=language(n,meta,dev)
    elif n=="sam2":
        m=segment(meta,dev)
    elif n=="wavlm":
        m=audio(meta,dev)
    else:
        tag=b.read(p/"selection.json")["tag"]
        b.REG[n]=dict(checkpoint=tag,adapter="legacy_vision",cohort="ImageNet-1K val")
        m=ex.vision(n,p,dev,False)
    pt=m.pert
    pt.restore()
    m.model.register_forward_hook(b.finite_hook)
    try:
        clean=b.evaluate(m)["score"]
    except (b.NumericFailure,b.large.NumericalFailure):
        if n=="gemma3_1b":
            from nice_plan_b_v12_precision_shard35 import layers
            class Text(torch.nn.Module):
                def __init__(self,net):
                    super().__init__()
                    self.net=net
                def forward(self,x):
                    return self.net(input_ids=x,use_cache=False).logits
            with torch.inference_mode():
                for offset in range(0,len(m.sub),512):
                    x=m.sub[offset:offset+512].to(dev).unsqueeze(0)
                    if x.shape[1]>1 and not torch.isfinite(Text(m.model)(x)).all():
                        b.emit(n,"fp16_trace",dict(offset=offset,trace=layers(Text(m.model),x)))
                        break
            compare={}
            for label,dtype in (("bf16",torch.bfloat16),("fp32",torch.float32)):
                other=language(n,meta,torch.device("cpu"))
                other.model.to(dev,dtype)
                other.dev=dev
                try:
                    compare[label]=b.evaluate(other)
                except (b.NumericFailure,b.large.NumericalFailure):
                    compare[label]=dict(status="numeric_failure")
                b.emit(n,"baseline_precision",compare)
                del other
        raise
    require(clean>0 and clean==b.evaluate(m)["score"],"clean baseline drift")
    full=b.evaluate(m,True)
    require(full["score"]>0 and (n not in VISION or full["score"]>=.45),"full baseline")
    identity=dict(model=n,protocol=protocol(n),checkpoint=meta["repo"],revision=meta["revision"],files=meta["files"],
                  model_state_sha256=pt.model_hash,manifest_sha256=m.manifest,mask_sha256=pt.mask_hash,
                  subset=clean,full=full["score"],spec_hash=b.digest(b.SPEC),precision=b.SPEC["precision"],
                  mask=pt.mask,excluded=pt.excluded,torch=str(torch.__version__),cuda=torch.version.cuda)
    controls=[]
    for k in range(3):
        pt.apply(0,b.seed(n,"floor",k,"w"),b.seed(n,"floor",k,"b"))
        controls.append(b.evaluate(m))
    for a in (10,50):
        first=trial(m,n,a,0)
        pt.restore()
        require(first==trial(m,n,a,0),"seed replay")
        controls.append(first)
    pt.restore()
    require(b.evaluate(m)["score"]==clean,"restoration drift")
    b.emit(n,"controls",controls)
    b.emit(n,"admission",dict(subset=clean,full=full,peak_bytes=torch.cuda.max_memory_allocated(dev),
           mask=pt.mask_hash,model=pt.model_hash,manifest=m.manifest))
    if n in SPECIAL:
        b.emit(n,"isolated_protocol",dict(identity=identity,controls=controls,formal_rows_added=0,
               reason="recurrent parameters require independent scope review"))

    bf=p/"baseline.json"
    if bf.exists():
        require(b.read(bf)==identity,"resume mismatch")
    else:
        b.atom(p/"floor_only.json",controls)
        b.atom(bf,identity)
    b.emit(n,artifact_tag(n)+"_baseline",identity)
    validate(n,p)
    known={a:{r["trial_id"] for r in b.all_rows(n,a)} for a in LEVELS}
    count=sum(map(len,known.values()))
    for block in range(10):
        for a in LEVELS:
            f=p/f"s{a:03}_b{block:02}.jsonl"
            for k in range(block*100,(block+1)*100):
                if k in known[a]:
                    continue
                b.old.check()
                start=time.monotonic()
                v=trial(m,n,a,k)
                row=dict(experiment=protocol(n),model=n,sigma_pct=a,sigma_weight=a/100,sigma_bias=a/100,
                         floor_pct_lsb=10,floor_distribution="uniform",reference_bits=10,
                         checkpoint_revision=meta["revision"],trial_id=k,seed_weight=b.seed(n,a,k,"w"),
                         seed_bias=b.seed(n,a,k,"b"),retention=v["score"]/clean,baseline_score=clean,
                         mask_sha256=pt.mask_hash,manifest_sha256=m.manifest,model_state_sha256=pt.model_hash,
                         seconds=time.monotonic()-start,gpu=gpu,job_id=JOB.name,**v)
                with f.open("a") as h:
                    h.write(json.dumps(row,allow_nan=False)+"\n")
                    h.flush()
                    os.fsync(h.fileno())
                count+=1
                if count%10==0 or k%100==99:
                    b.emit(n,"progress",dict(timestamp=time.time(),rows=count,sigma=a))
                if count%25==0 or k%100==99:
                    b.syncfile(f,ART/(n+"_"+artifact_tag(n)+"_"+f.name))
            b.summarize(n,a,clean)
    pt.restore()
    require(b.evaluate(m)["score"]==clean and validate(n,p)["rows"]==5000,"final audit")
    return dict(state="complete",rows=5000)


def run(stage,n,gpu,i):
    require(JOB.name==jid(i) and ART.resolve()==(JOB/"artifacts").resolve(),"job identity")
    if stage=="diagnose":
        require(i==36 and n in REPLAY and gpu in (0,1),"diagnostic scope")
        from nice_et36_diagnostics import diagnose
        return diagnose(n,gpu)
    require(n in ALL,"unknown target")
    if stage=="compute":
        require(i>36 and gpu in (0,1),"compute scope")
        return score(n,gpu)
    require(stage=="prepare" and gpu==-1,"prepare scope")
    for attempt in range(3):
        try:
            return prepare(n,i)
        except Exception as e:
            status=getattr(getattr(e,"response",None),"status_code",None)
            if status in (401,403) or type(e).__name__=="GatedRepoError":
                return dict(state="access_denied",http=status)
            retry=status in (408,429,500,502,503,504) or re.search(
                "Timeout|Connection|Network|LocalEntryNotFound|OfflineMode",type(e).__name__)
            if not retry:
                raise
            if attempt==2:
                return dict(state="network_pending",error=type(e).__name__,http=status)
            time.sleep(5*2**attempt)


if __name__=="__main__":
    stage,n,gpu,i=sys.argv[1:]
    try:
        result=run(stage,n,int(gpu),int(i))
    except Exception as err:
        frames=[(Path(x.filename).name,x.name,x.lineno) for x in traceback.extract_tb(err.__traceback__)[-10:]]
        result=dict(state="interrupted" if isinstance(err,TimeoutError) else "blocked",
                    error=type(err).__name__,frames=frames)
        if isinstance(err,ValueError) and frames[-1][1]=="require":
            result["reason"]=str(err)[:160]
    b.emit(n,stage+"_result",result)
    raise SystemExit(0 if result["state"] in ("diagnosed","prepared","complete","metadata_only") else 1)

