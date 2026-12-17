#!/usr/bin/env python3
"""Shard19: first-attempt candidates only. No dependency installation or repair."""
import os,sys,time,traceback,hashlib,random,shutil
from pathlib import Path
from types import SimpleNamespace
import nice_plan_b_v12 as b
import nice_et_campaign_extra_v01 as extra

JOB=b.JOB; ART=b.ART; ORIGINAL=b.STORE
SHARD=19
PREV=JOB.parent/"nice-error-tolerance-plan-b-20261216-v12-adaptive-shard18"
REPAIR=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
CANDIDATE=JOB/"candidate-store"
OLD=("repvit","convnextv2huge","swinv2base","nfnet","efficientformerv2","deeplab","albert","mistral7b","olmo3_7b","llama32_1b","llama32_3b","llama31_8b","gemma2_2b","gemma2_9b","gemma3_1b","electra","deberta","mamba2","vmamba","clipl","modernbert","debertal","qwen35_4b","qwen35_9b","gemma3_4b","gemma3_12b","deepseekmoe","dinov3","siglip2","whispertiny","whispermedium","whisperlarge","wav2vec2")
NEW=("bart","t5","segformerb0","segformerb5","upernet")
NAMES=OLD+NEW
SST=("bart","t5"); NEW_LLM=(); SCREEN_ONLY=(); PINS={}
CHECKPOINTS={"bart":"facebook/bart-large-mnli","t5":"tanganke/flan-t5-base_glue-sst2",
"segformerb0":"nvidia/segformer-b0-finetuned-ade-512-512","segformerb5":"nvidia/segformer-b5-finetuned-ade-640-640","upernet":"openmmlab/upernet-swin-base"}
FIXED={"bart":"d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"}
POLICY={"bart":"SST2 zero-shot entailment, fixed hypotheses; candidate",
"t5":"FLAN-T5-base SST2 fine-tuned candidate; fixed prompt and teacher-forced label likelihood",
"segformerb0":"ADE20K validation 100-image candidate, 150-class mIoU",
"segformerb5":"ADE20K validation 100-image candidate, 150-class mIoU",
"upernet":"ADE20K validation 100-image candidate, 150-class mIoU"}
def identity():
    x=b.read(ORIGINAL/"identity.json")
    expected={"spec_hash":b.digest(b.SPEC),"registry_hash":b.digest(b.REG),
        "engine_sha256":b.sha(Path(b.__file__)),"registry_source_sha256":b.sha(Path(b.__file__).with_name("nice_plan_b_v11_registry.py"))}
    if x!=expected:raise RuntimeError("formal identity mismatch")
    return x
def configure(n):
    if n not in NEW:raise RuntimeError("only first-attempt allowlist may compute")
    orig=identity()
    if any((ORIGINAL/"models"/n).glob("s*_b*.jsonl")):raise RuntimeError("existing formal raw rows")
    b.REG[n]=dict(b.REG[n],checkpoint=CHECKPOINTS[n],adapter="candidate_sst" if n in SST else "candidate_ade",
        cohort="GLUE SST-2 validation" if n in SST else "ADE20K validation",metric="accuracy" if n in SST else "mIoU")
    b.STORE=CANDIDATE
    return b.md(n),orig
def snapshot(n):
    from huggingface_hub import HfApi,snapshot_download
    repo=CHECKPOINTS[n]
    info=HfApi().model_info(repo,revision=FIXED.get(n),files_metadata=True,timeout=60)
    if not info.sha or (n in FIXED and info.sha!=FIXED[n]):raise RuntimeError("revision mismatch")
    files=[f for f in info.siblings if "/" not in f.rfilename and f.rfilename.endswith(".safetensors") and (f.rfilename=="model.safetensors" or f.rfilename.startswith("model-"))]
    if not files or any(f.size is None for f in files):raise RuntimeError("no supported safetensors checkpoint")
    cache=Path(os.environ["HF_HOME"]);cache.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(cache).free<sum(f.size for f in files)+10*1024**3:raise RuntimeError("disk reserve")
    path=Path(snapshot_download(repo,revision=info.sha,allow_patterns=[f.rfilename for f in files]+["*.json","*.txt","*.model"],max_workers=1))
    for f in files:
        if not (path/f.rfilename).is_file() or (path/f.rfilename).stat().st_size!=f.size:raise RuntimeError("snapshot incomplete")
    return {"repo":repo,"revision":info.sha,"path":str(path),"files":{f.name:b.sha(f) for f in sorted(path.iterdir()) if f.is_file()}}
def ade_manifest():
    roots=[Path("/mnt/data/share/datasets")/x for x in ("ADEChallengeData2016","ADE20K/ADEChallengeData2016","ADE20K","ade20k/ADEChallengeData2016","ade20k")]
    from PIL import Image
    import numpy as np
    for root in roots:
        ims=root/"images/validation";anns=root/"annotations/validation"
        paths=sorted(ims.glob("*.jpg"))
        if len(paths)!=2000:continue
        if any(not (anns/(p.stem+".png")).is_file() for p in paths):continue
        idx=sorted(random.Random(20261201).sample(range(2000),100))
        rows=[]
        for i in idx:
            p=paths[i];q=anns/(p.stem+".png")
            with Image.open(p) as im,Image.open(q) as mask:
                y=np.asarray(mask)
                if im.size!=mask.size or y.ndim!=2 or y.min()<0 or y.max()>150:raise RuntimeError("invalid ADE annotation")
            rows.append({"image":p.name,"mask":q.name,"image_sha256":b.sha(p),"mask_sha256":b.sha(q)})
        return root,{"population":2000,"subset":100,"seed":20261201,"rows":rows,"classes":150,"ignore_raw_label":0,"label_offset":-1}
    raise RuntimeError("ADE20K local validation unavailable; no dataset download or repair in this shard")
def load(n,dev,p,probe=False):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,AutoModelForSeq2SeqLM,AutoImageProcessor,AutoModelForSemanticSegmentation
    meta=b.read(p/"readyfirst_checkpoint.json")
    cls=AutoModelForSequenceClassification if n=="bart" else AutoModelForSeq2SeqLM if n=="t5" else AutoModelForSemanticSegmentation
    model=extra.checked_model(cls,meta)
    expected="bart" if n=="bart" else "t5" if n=="t5" else "upernet" if n=="upernet" else "segformer"
    if model.config.model_type!=expected:raise RuntimeError("model architecture mismatch")
    pt=b.Probe(model) if probe else b.Noise(model,dev)
    if n in SST:
        from datasets import load_dataset
        ds=load_dataset("nyu-mll/glue","sst2",split="validation")
        manifest=[{"idx":int(i),"label":int(y),"sentence":s} for i,y,s in zip(ds["idx"],ds["label"],ds["sentence"])]
        mh=b.old.digest(manifest)
        if len(ds)!=872 or mh!=b.read(ORIGINAL/"models/bert/baseline.json")["manifest_sha256"]:raise RuntimeError("SST-2 manifest mismatch")
        tok=AutoTokenizer.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
        batches=[]
        if n=="bart":
            labels={str(v).lower():int(k) for k,v in model.config.id2label.items()}
            if set(labels)!={"contradiction","neutral","entailment"}:raise RuntimeError("MNLI label mapping invalid")
            for i in range(0,len(ds),32):
                d=ds[i:i+32];sent=[s for s in d["sentence"] for _ in range(2)]
                hyp=["This text is negative.","This text is positive."]*len(d["sentence"])
                x=tok(sent,hyp,padding=True,truncation="only_first",max_length=160,return_tensors="pt")
                batches.append(({k:v.to(dev) for k,v in x.items()},torch.tensor(d["label"],device=dev)))
            def predict(x):
                z=model(**x).logits
                if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite BART logits")
                return z[:,labels["entailment"]].reshape(-1,2).argmax(-1)
        else:
            # Fixed, predeclared prompt and label scoring. No prompt search or label reversal.
            targets=tok(["negative","positive"],padding=True,return_tensors="pt")["input_ids"]
            if tok.pad_token_id is None:raise RuntimeError("T5 pad token absent")
            targets[targets==tok.pad_token_id]=-100
            for i in range(0,len(ds),32):
                d=ds[i:i+32];sent=["sst2 sentence: "+s for s in d["sentence"] for _ in range(2)]
                x=tok(sent,padding=True,truncation=True,max_length=160,return_tensors="pt")
                batches.append(({**{k:v.to(dev) for k,v in x.items()},"labels":targets.repeat(len(d["sentence"]),1).to(dev)},torch.tensor(d["label"],device=dev)))
            def predict(x):
                y=x["labels"];z=model(**x,use_cache=False).logits.float()
                if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite T5 logits")
                score=z.log_softmax(-1).gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                score=score.masked_fill(y==-100,0).sum(-1)
                return score.reshape(-1,2).argmax(-1)
        def evaluate(full=False):
            c=total=0
            with torch.inference_mode():
                for x,y in batches:
                    b.old.check();c+=int((predict(x)==y).sum());total+=y.numel()
            score=c/total
            if full and score<.8:raise RuntimeError("clean SST2 baseline below fixed 80% floor")
            return score
        b.emit(n,"manifest",{"sha256":mh,"samples":manifest,"protocol":POLICY[n]})
        return SimpleNamespace(model=model,pert=pt,manifest=mh,eval=evaluate)
    from PIL import Image
    import numpy as np
    import torch.nn.functional as F
    root,data=ade_manifest()
    if model.config.num_labels!=150 or set(map(int,model.config.id2label))!=set(range(150)):raise RuntimeError("ADE 150-class mapping mismatch")
    proc=AutoImageProcessor.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    mh=b.digest(data);b.emit(n,"manifest",{"sha256":mh,**data})
    m=SimpleNamespace(model=model,pert=pt,manifest=mh,batch=1,cache=None)
    def evaluate(full=False):
        # Full here means the complete fixed 100-image candidate cohort, not all 2000.
        hist=torch.zeros(22500,device=dev,dtype=torch.int64);new=[]
        with torch.inference_mode():
            for i,row in enumerate(data["rows"]):
                b.old.check()
                if m.cache is not None:x,y=m.cache[i]
                else:
                    with Image.open(root/"images/validation"/row["image"]) as im:
                        x=dict(proc(images=im.convert("RGB"),return_tensors="pt"))
                    with Image.open(root/"annotations/validation"/row["mask"]) as mask:
                        y=torch.tensor(np.asarray(mask).copy(),dtype=torch.long)
                    new.append((x,y))
                inp={k:v.to(dev,dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in x.items()}
                z=model(**inp).logits
                if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite ADE logits")
                y=y.to(dev);pred=F.interpolate(z.float(),size=y.shape,mode="bilinear",align_corners=False).argmax(1)[0]
                valid=(y>0)&(y<=150)
                hist+=torch.bincount((150*(y[valid]-1)+pred[valid]),minlength=22500)
        if m.cache is None:m.cache=new
        h=hist.reshape(150,150).float();u=h.sum(0)+h.sum(1)-h.diag()
        if not (u>0).any():raise RuntimeError("empty ADE metric")
        score=float((h.diag()[u>0]/u[u>0]).mean())
        if full and score<.15:raise RuntimeError("clean ADE mIoU below 15% admission floor")
        return {"score":score,"miou":score,"images":100,"full_cohort":False}
    m.eval=evaluate;return m
def record(n,p,orig):
    ready=b.read(p/"ready.json")
    x={"model":n,"candidate_checkpoint":CHECKPOINTS[n],"original_identity":orig,"spec":b.SPEC,"candidate_registry_hash":b.digest(b.REG),
        "source_ready_sha256":b.sha(p/"ready.json"),"parameter_policy":POLICY[n],"worker_sha256":b.sha(Path(__file__)),"promotion":"none"}
    f=p/"candidate_identity.json"
    if f.exists():
        if b.digest(b.read(f))!=b.digest(x):raise RuntimeError("candidate identity mismatch")
    else:b.atom(f,x)
    return ready
def prepare(n):
    import torch
    if torch.cuda.is_available():raise RuntimeError("CPU preparation only")
    torch.set_num_threads(2)
    p,orig=configure(n)
    if n not in SST:ade_manifest()
    meta=snapshot(n);b.atom(p/"readyfirst_checkpoint.json",meta)
    m=load(n,torch.device("cpu"),p,True)
    b.atom(p/"ready.json",{"checkpoint":CHECKPOINTS[n],"revision":meta["revision"],"checkpoint_hash":b.digest(meta),"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest})
    record(n,p,orig)
    b.emit(n,"prepare_final",{"state":"ready","revision":meta["revision"],"protocol":POLICY[n]})
def compute(n,gpu,a):
    p,orig=configure(n);ready=record(n,p,orig)
    def build(name,dev):
        if name!=n or b.digest(b.read(p/"readyfirst_checkpoint.json"))!=ready["checkpoint_hash"]:raise RuntimeError("checkpoint identity changed")
        m=load(n,dev,p)
        if m.pert.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:raise RuntimeError("CPU/GPU identity mismatch")
        pt=m.pert;pt.restore();clean=b.model_digest(m.model)
        sw,sb=b.seed(n,a,0,"w"),b.seed(n,a,0,"b")
        pt.apply(a/100,sw,sb);first=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,1,"w"),b.seed(n,a,1,"b"));second=b.model_digest(m.model)
        pt.apply(a/100,sw,sb);replay=b.model_digest(m.model);pt.restore()
        if first==clean or first==second or first!=replay or b.model_digest(m.model)!=clean:raise RuntimeError("seed replay/restore gate failed")
        return m,ready
    b.build=build;b.run(n,gpu,a)
    if len(b.all_rows(n,a))!=b.TRIALS:raise RuntimeError("incomplete group")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        assert set(NEW).isdisjoint(OLD) and all(n in b.REG and b.REG[n]["adapter"]=="pending" for n in NEW)
        assert b.digest({"x":(1,2)})==b.digest({"x":[1,2]})
        print("READYFIRST_SELF_TEST_PASS",flush=True);raise SystemExit(0)
    mode,n=sys.argv[1:3]
    try:
        if mode=="prepare":prepare(n)
        elif mode=="compute":compute(n,int(sys.argv[3]),int(sys.argv[4]))
        else:raise RuntimeError("unknown mode")
    except Exception as e:
        b.emit(n,mode+"_error",{"model":n,"error_type":type(e).__name__,"missing_module":getattr(e,"name",None) if isinstance(e,ModuleNotFoundError) else None,
            "traceback_locations":[{"file":Path(f.filename).name,"line":f.lineno,"function":f.name} for f in traceback.extract_tb(e.__traceback__)],"timestamp":time.time()})
        raise SystemExit(1)
