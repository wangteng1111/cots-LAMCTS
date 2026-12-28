"""Read-only replay of ET35 and 11 historically failed FP16 trials."""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import time

import nice_plan_b_v12 as b
import nice_plan_b_v12_precision_shard35 as orig
import nice_plan_b_expansion_worker_v01 as ex
from nice_plan_b_v12_shards36_40 import ART, ROOT, jid, require

FAILED = {"modernbert":{30:[163,787],40:[196,727,869,872],60:[941],70:[430]},
          "coat":{90:[894],100:[909,941]}}
PINS = {"coat":["192e9f18c63cb74e3ca379a0e121a6f2810aa205bbd9caa8f2533913c6abc6c2","b1fbf984002ae0c689773e596b0fb7d744b61f30d569e7f6b4c1b6cf007f649f","5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898"],"modernbert":["b7172894cee26ff86b3315b2d72335fefb5b9ad52a68c917715ef489e4e89f76","c2e167e03ea847fb12fc0c6d0d6a7f9292dff4e2940d7cc8158c52367e26a2b5","c2abee098a80e12bd2d49eb38ba8a1d4944be2991c09b6d18863219ccfaa9818"]}


def audit35(n):
    p,base,rows,digest=orig.source(n)
    orig.ART=ROOT/jid(35)/"artifacts"
    orig.DATA=ROOT/jid(35)/"precision-pairs"
    try:
        pairs=orig.read_pairs(n,rows,digest)
        clean=b.read(orig.ART/(n+"_precision_baseline.json"))
        require(clean["source_digest"]==digest and clean["source_job"]==jid(33),"pair source")
        summary=b.read(orig.ART/"shard_completion.json")
    finally:
        orig.ART=ART
    counts={}
    selected={}
    controls={}
    review=[]
    for key,r in sorted(pairs.items()):
        a,k=key
        require(r["job_id"]==jid(35) and r["experiment"]=="ET35" and
                all(v==rows[key][t] for t,v in r["fp16"].items()) and
                orig.outcome(r)==r["classification"],"precision pairing")
        for mode in ("fp32","bf16"):
            val=r[mode]
            if val["status"]=="ok":
                require(math.isfinite(val["score"]) and
                        val["retention"]==val["score"]/clean["clean"][mode],"precision denominator")
        category=r["classification"]
        counts.setdefault(str(a),Counter())[r["fp16"]["status"]+"/"+category]+=1
        if r.get("matches_fp16") is False:
            review.append(key)
        if "nonfinite" in category and "trace" not in r:
            group=selected.setdefault((a,category),[])
            if len(group)<3:
                group.append(key)
        elif "nonfinite" not in category:
            controls.setdefault(a,key)
    todo=set()
    for (a,cat),keys in selected.items():
        todo.update(keys)
        if a in controls:
            todo.add(controls[a])
    missing=sorted(set(rows)-set(pairs))
    b.emit(n,"precision_audit",dict(counts=counts,missing=missing,review=review,source=jid(35),
           repeated_keys=sorted(todo),clean=clean,rows=len(pairs),prior_review=summary["review"]))
    return p,base,rows,sorted(todo),not missing and not review and n not in summary["review"]


def historical(n):
    p=ROOT/jid(34)/"candidate-store/models"/n
    base=b.read(p/"baseline.json")
    require([base[x] for x in ("model_state_sha256","mask_sha256","manifest_sha256")]==PINS[n]
            and base["spec_hash"]==b.digest(b.SPEC),"replay baseline")
    rows={}
    for a,ks in FAILED[n].items():
        for k in ks:
            block=(p/f"s{a:03}_b{k//100:02}.jsonl").read_text().splitlines()
            for idx in (k-1,k):
                candidates=[r for r in map(json.loads,block) if r["trial_id"]==idx]
                require(len(candidates)==1,"source ID")
                r=candidates[0]
                require(r["model"]==n and r["experiment"]=="B1.2" and r["sigma_pct"]==a
                        and r["seed_weight"]==b.seed(n,a,idx,"w") and r["seed_bias"]==b.seed(n,a,idx,"b")
                        and r["status"]==("numeric_failure" if k==idx else "ok")
                        and all(r[x]==base[x] for x in orig.KEYS),"source row mismatch")
                rows[a,idx]=r
    return p,base,rows,sorted(rows),True


def modern(p,dev):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, PreTrainedTokenizerFast
    from datasets import load_dataset
    from tokenizers import Tokenizer
    meta=b.read(p/"sst_checkpoint.json")
    path=Path(meta["path"])
    require(all(b.sha(path/f)==h for f,h in meta["hashes"].items()),"ModernBERT checkpoint")
    try:
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    except ValueError:
        raw=Tokenizer.from_file(str(path/"tokenizer.json"))
        opts={k:v for k,v in b.read(path/"tokenizer_config.json").items()
              if k.endswith("_token") and isinstance(v,str)}
        cfg=b.read(path/"config.json")
        for key in ("pad","bos","eos","cls","sep","unk","mask"):
            idx=cfg.get(key+"_token_id")
            if isinstance(idx,int) and raw.id_to_token(idx):
                opts.setdefault(key+"_token",raw.id_to_token(idx))
        tok=PreTrainedTokenizerFast(tokenizer_file=str(path/"tokenizer.json"),**opts)
    model,info=AutoModelForSequenceClassification.from_pretrained(str(path),local_files_only=True,
        trust_remote_code=False,use_safetensors=meta["safetensors"],weights_only=True,output_loading_info=True)
    require(not any(info.get(k) for k in ("missing_keys","mismatched_keys","unexpected_keys","error_msgs")),
            "strict ModernBERT state")
    ds=load_dataset("nyu-mll/glue","sst2",split="validation")
    texts=list(ds["sentence"])
    require(len(ds)==872 and b.read(p/"token_audit.json")["digest"]==
            b.digest(tok(texts,truncation=True,max_length=128)["input_ids"]),"token drift")
    manifest=b.old.digest([dict(idx=int(i),label=int(y),sentence=t)
                           for i,y,t in zip(ds["idx"],ds["label"],texts)])
    batches=[]
    for i in range(0,len(ds),64):
        x=tok(texts[i:i+64],padding=True,truncation=True,max_length=128,return_tensors="pt")
        batches.append(({k:v.to(dev) for k,v in x.items()},torch.tensor(ds[i:i+64]["label"],device=dev)))
    return model.eval().to(dev),manifest,batches


def sst_eval(net,batches,clean):
    import torch
    correct=0
    for i,(x,y) in enumerate(batches):
        b.old.check()
        z=net(**x).logits
        if not torch.isfinite(z).all():
            return dict(status="numeric_failure",batch=i,score=None,retention=None)
        correct+=int((z.argmax(1)==y).sum())
    score=correct/872
    return dict(status="ok",score=score,retention=score/clean if clean else None)


def new_models(n,p,base,gpu):
    import torch
    dev=b.old.init_torch(gpu)
    b.offline()
    if n=="coat":
        b.REG[n]=dict(adapter="legacy_vision",checkpoint=base["checkpoint"],cohort="ImageNet-1K val")
        meta=b.read(p/"extra_checkpoint.json")
        require(meta["revision"]=="7889262346082ca23747a1a9ff768e45d22bcb4f" and
                meta["files"]["pytorch_model.bin"]=="b480616d2911f292e14fd04d3806a9c0ab9079767f1d6f706abe111f1dd76c35",
                "CoaT pin")
        class Capture(b.Probe):
            def __init__(self,model):
                super().__init__(model)
                self.native=copy.deepcopy(model)
        b.Probe=Capture
        m=coat_vision(n,p,dev,True)
        native,manifest,batches=m.pert.native,m.manifest,list(orig.cohort(n,m,base))
    else:
        native,manifest,batches=modern(p,dev)
    require(all(t.dtype==torch.float32 for t in native.parameters()),"native precision changed")
    pt=b.Noise(native,dev)
    require([pt.model_hash,pt.mask_hash,manifest]==PINS[n],"replay identity")
    return pt,dict(fp32=native,fp16=copy.deepcopy(native).half(),bf16=copy.deepcopy(native).bfloat16()),batches


def diagnose(n,gpu):
    import torch
    p,base,rows,keys,valid=historical(n) if n in FAILED else audit35(n)
    if keys:
        if n in FAILED:
            pt,nets,batches=new_models(n,p,base,gpu)
        else:
            m,pt,nets=orig.load_model(n,gpu,p,base)
            batches=list(orig.cohort(n,m,base))
        dest={mode:dict(net.named_parameters()) for mode,net in nets.items()}
        def evaluate(net,clean=None):
            if n=="modernbert":
                return sst_eval(net,batches,clean)
            return orig.evaluate(net,batches,n=="deeplab",clean)
        with torch.inference_mode():
            scores={mode:evaluate(net)["score"] for mode,net in nets.items()}
            require(all(v and v>0 for v in scores.values()) and
                    abs(scores["fp16"]/base["subset"]-1)<=.005,"diagnostic baseline")
            results=[]
            for a,k in keys:
                r=rows[a,k]
                orig.perturb(pt,dest,r,True)
                values={mode:evaluate(net,scores[mode]) for mode,net in nets.items()}
                replay=values["fp16"]
                same=replay["status"]==r["status"] and (replay["score"] is None or
                     abs(replay["score"]-r["score"])<1e-6)
                valid=valid and same
                traces=[]
                for idx in sorted({v["batch"] for v in values.values() if "batch" in v}):
                    if n!="modernbert":
                        traces.append(orig.trace(n,nets,batches,idx,f"s{a}_k{k}"))
                    else:
                        class Wrapper(torch.nn.Module):
                            def __init__(self,net):
                                super().__init__()
                                self.net=net
                            def forward(self,ids):
                                return self.net(**dict(batches[idx][0],input_ids=ids.long())).logits
                        traces.append({mode:orig.layers(Wrapper(net),batches[idx][0]["input_ids"])
                                       for mode,net in nets.items()})
                results.append(dict(sigma=a,trial_id=k,original=r["status"],matches=same,
                                    scores=values,traces=traces))
                b.emit(n,"replay",dict(clean=scores,results=results))
                b.emit(n,"progress",dict(timestamp=time.time(),rows=len(results),sigma=a))
            pt.restore()
            require(b.model_digest(nets["fp32"])==pt.model_hash,"restore mismatch")
    return dict(state="diagnosed" if valid else "review",samples=len(keys),formal_rows_added=0)


# Kept isolated from the original job-specific Shard 29 entry guard.
def coat_vision(n,p,dev,probe):
    import torch,timm
    from safetensors.torch import load_file
    sel=b.read(p/"selection.json");meta=b.read(p/"extra_checkpoint.json")
    if meta["repo"]!=sel["repo"]:raise RuntimeError("CoaT repository mismatch")
    cfg=timm.get_pretrained_cfg(sel["tag"])
    if cfg.num_classes!=1000 or cfg.hf_hub_id!=sel["repo"]:raise RuntimeError("CoaT class layout mismatch")
    path=Path(meta["path"]);safe="model.safetensors" in meta["files"];name="model.safetensors" if safe else "pytorch_model.bin"
    f=path/name
    if not f.is_file() or b.sha(f)!=meta["files"].get(name):raise RuntimeError("CoaT checkpoint hash mismatch")
    fn=timm.create_model
    def local(arch,*args,**kw):
        if arch!=sel["tag"]:raise RuntimeError("unexpected CoaT model")
        kw["pretrained"]=False;m=fn(arch,*args,**kw)
        if safe:sd=load_file(str(f))
        else:
            from packaging.version import Version
            if Version(torch.__version__.split("+")[0])<Version("2.6.0"):raise RuntimeError("weights-only runtime too old")
            sd=torch.load(f,map_location="cpu",weights_only=True)
        if isinstance(sd,dict) and isinstance(sd.get("state_dict"),dict):sd=sd["state_dict"]
        if not isinstance(sd,dict) or any(not isinstance(k,str) or not isinstance(v,torch.Tensor) for k,v in sd.items()):raise RuntimeError("not an exact tensor state dict")
        m.load_state_dict(sd,strict=True);return m
    timm.create_model=local
    try:m=b.setup_legacy(n,dev,probe)
    finally:timm.create_model=fn
    if m.manifest!=b.read(ex.ORIGINAL/"models/resnet/baseline.json")["manifest_sha256"]:raise RuntimeError("ImageNet manifest drift")
    return m

