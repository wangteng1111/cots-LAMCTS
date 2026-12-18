#!/usr/bin/env python3
"""Isolated expansion workers: only preflighted checkpoints; immutable formal engine."""
import os,sys,time,json,hashlib,traceback,io,random
from pathlib import Path
from types import SimpleNamespace
import nice_plan_b_v12 as b
import nice_et_campaign_extra_v01 as extra
import nice_plan_b_shard20_retry_worker_v01 as electra
ORIGINAL=b.STORE
CANDIDATE=b.JOB/"candidate-store"
EXTSTORE=b.JOB/"formal-extension-store"
VISION={"regnetx032":"regnetx_032","regnety032":"regnety_032","resnext50":"resnext50_32x4d","wideresnet50":"wide_resnet50_2","ghostnet":"ghostnet_100","mobileone":"mobileone_s1","hrnet":"hrnet_w32","levit":"levit_128","coat":"coat_tiny","davit":"davit_tiny","pit":"pit_s_224","twins":"twins_svt_small"}
TASKS={"ast":"MIT/ast-finetuned-speech-commands-v2","sam":"facebook/sam-vit-base","mask2former":"facebook/mask2former-swin-base-ade-semantic","depthanything":"depth-anything/Depth-Anything-V2-Small-hf"}
FORMAL=("distilbert","bert","roberta")
BASE=(10,20,30,40,50)
HIGH=(60,70,80,90,100)
def identity():
    return electra.identity()
def root(n):
    return EXTSTORE if n in FORMAL else CANDIDATE
def configure(n,prep=False):
    orig=identity()
    b.STORE=root(n)
    p=b.md(n)
    if n in VISION:
        import timm
        if n in b.REG:raise RuntimeError("new name collides with formal registry")
        if prep:
            base=VISION[n]
            opts=[x for x in timm.list_models(base+"*",pretrained=True,include_tags=True) if x.split(".")[0]==base]
            valid=[]
            for tag in sorted(opts):
                cfg=timm.get_pretrained_cfg(tag)
                if cfg and cfg.num_classes==1000 and cfg.hf_hub_id and cfg.hf_hub_id.startswith("timm/"):valid.append((tag,cfg.hf_hub_id))
            if not valid:raise RuntimeError("no verified tagged ImageNet checkpoint")
            tag,repo=valid[0]
            b.atom(p/"selection.json",{"tag":tag,"repo":repo,"timm":timm.__version__,"alternatives":valid})
        sel=b.read(p/"selection.json")
        if sel["timm"]!=timm.__version__:raise RuntimeError("timm version changed")
        b.REG[n]={"adapter":"legacy_vision","checkpoint":sel["tag"],"cohort":"ImageNet-1K val","metric":"top1","origin":"shard22_expansion"}
    elif n in TASKS:
        b.REG[n]=dict(b.REG[n],adapter="candidate_task",checkpoint=TASKS[n],cohort="separate frozen task cohort",metric={"ast":"accuracy","sam":"mean prompted object IoU","mask2former":"ADE20K mIoU","depthanything":"ordinal inverse depth accuracy"}[n])
    elif n not in FORMAL:raise RuntimeError("unexpected worker name")
    return p,orig
def vision(n,p,dev,probe):
    import timm
    from safetensors.torch import load_file
    sel=b.read(p/"selection.json");meta=b.read(p/"extra_checkpoint.json")
    path=Path(meta["path"]);weight=path/"model.safetensors"
    if meta["repo"]!=sel["repo"] or not weight.is_file() or b.sha(weight)!=meta["files"]["model.safetensors"]:raise RuntimeError("vision weight identity mismatch")
    cfg=timm.get_pretrained_cfg(sel["tag"])
    if cfg.num_classes!=1000 or cfg.hf_hub_id!=sel["repo"]:raise RuntimeError("pretrained config changed")
    create=timm.create_model
    def local(name,*a,**kw):
        if name!=sel["tag"]:raise RuntimeError("unexpected timm name")
        kw["pretrained"]=False
        m=create(name,*a,**kw)
        m.load_state_dict(load_file(str(weight)),strict=True)
        return m
    timm.create_model=local
    try:m=b.setup_legacy(n,dev,probe)
    finally:timm.create_model=create
    if m.manifest!=b.read(ORIGINAL/"models/resnet/baseline.json")["manifest_sha256"]:raise RuntimeError("ImageNet frozen manifest changed")
    return m
def ordered(seq,tag):
    return sorted(seq,key=lambda x:hashlib.sha256((tag+str(x)).encode()).hexdigest())
def make_cohort(n,p,model):
    import numpy as np
    from PIL import Image
    if n=="ast":
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        import soundfile as sf
        # Public immutable v0.02 test parquet; parse class names from Arrow schema, not label index assumptions.
        rev="a751309c0fd613e8a5d30d77900f30e8b42bc2da"
        path=hf_hub_download("google/speech_commands","v0.02/test-00000-of-00001.parquet",repo_type="dataset",revision=rev)
        pf=pq.ParquetFile(path)
        features=json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]
        names=features["label"]["names"]
        def norm(x):return str(x).lower().strip("_ ").replace(" ","_")
        idmap={norm(v):int(k) for k,v in model.config.id2label.items()}
        if len(idmap)!=model.config.num_labels:raise RuntimeError("AST label mapping ambiguous")
        labels=pf.read(columns=["label"])["label"].to_pylist()
        groups={x:[] for x in idmap}
        for i,k in enumerate(labels):
            if k is not None and norm(names[int(k)]) in groups:groups[norm(names[int(k)])].append(i)
        if any(len(v)<3 for v in groups.values()):raise RuntimeError("speech command test classes incomplete")
        selected={i:idmap[k] for k,v in sorted(groups.items()) for i in ordered(v,"ET-AST-20261218:")[:3]}
        rows=[];offset=0
        for batch in pf.iter_batches(batch_size=64,columns=["audio"]):
            for j,rec in enumerate(batch.to_pylist()):
                i=offset+j
                if i not in selected:continue
                raw=rec["audio"]["bytes"];x,sr=sf.read(io.BytesIO(raw),dtype="float32")
                if sr!=16000 or x.ndim!=1 or not np.isfinite(x).all() or len(x)==0:raise RuntimeError("invalid speech audio")
                f=p/("audio-%05d.npy"%i);np.save(f,x,allow_pickle=False)
                rows.append({"id":i,"file":f.name,"sha256":b.sha(f),"label":selected[i]})
            offset+=batch.num_rows
        if len(rows)!=len(selected):raise RuntimeError("speech sample count mismatch")
        return {"dataset":"google/speech_commands/v0.02/test","revision":rev,"parquet_sha256":b.sha(path),"selection":"3 per exact mapped label, deterministic hash","labels":idmap,"rows":rows}
    if n=="sam":
        root=Path(os.environ.get("VOC_ROOT","/mnt/data/share/datasets/et-repair-voc2012"))
        for q in (root/"VOCdevkit/VOC2012",root/"VOC2012",root):
            if (q/"ImageSets/Segmentation/val.txt").is_file():root=q;break
        ids=(root/"ImageSets/Segmentation/val.txt").read_text().split()
        if len(set(ids))!=1449:raise RuntimeError("VOC2012 val identity mismatch")
        rows=[]
        for i in ordered(ids,"ET-SAM-20261218:"):
            img=root/"JPEGImages"/(i+".jpg");gt=root/"SegmentationObject"/(i+".png")
            if not img.is_file() or not gt.is_file():raise RuntimeError("VOC object data absent")
            mask=np.array(Image.open(gt))
            vals,counts=np.unique(mask,return_counts=True)
            eligible=[(int(c),int(v)) for v,c in zip(vals,counts) if 0<int(v)<255 and c>=100]
            if not eligible:continue
            _,label=max(eligible);ys,xs=np.where(mask==label)
            rows.append({"id":i,"image":str(img),"target":str(gt),"image_sha256":b.sha(img),"target_sha256":b.sha(gt),"label":label,"box":[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]})
            if len(rows)==100:break
        if len(rows)!=100:raise RuntimeError("VOC cohort incomplete")
        return {"dataset":"VOC2012 val instance masks","selection":"100 deterministic image IDs; largest eligible object; GT-derived box; single predicted mask","rows":rows}
    if n=="mask2former":
        roots=[os.environ.get("ADE_ROOT"),"/mnt/data/share/datasets/ADEChallengeData2016","/mnt/data/share/datasets/ADE20K/ADEChallengeData2016","/mnt/data/share/datasets/ade20k/ADEChallengeData2016"]
        root=next((Path(x) for x in roots if x and (Path(x)/"images/validation").is_dir()),None)
        if root is None:raise FileNotFoundError("local ADE20K validation absent; no substitute")
        imgs=sorted((root/"images/validation").glob("*.jpg"))
        if len(imgs)!=2000:raise RuntimeError("ADE20K validation count mismatch")
        rows=[]
        for img in ordered(imgs,"ET-ADE-20261218:")[:100]:
            gt=root/"annotations/validation"/(img.stem+".png")
            mask=np.array(Image.open(gt))
            if mask.ndim!=2 or mask.max()>150:raise RuntimeError("ADE20K label encoding invalid")
            rows.append({"id":img.stem,"image":str(img),"target":str(gt),"image_sha256":b.sha(img),"target_sha256":b.sha(gt)})
        if model.config.num_labels!=150:raise RuntimeError("ADE classifier mismatch")
        return {"dataset":"ADE20K validation","selection":"100 deterministic images; 0 ignore; labels 1..150 mapped to 0..149","rows":rows}
    if n=="depthanything":
        # Require a named local NYU Depth V2 official test split exported to paired RGB and depth PNGs.
        # Do not substitute pseudo-depth or infer split from arbitrary directories.
        roots=[os.environ.get("NYU_DEPTH_ROOT"),"/mnt/data/share/datasets/nyu_depth_v2/test","/mnt/data/share/datasets/NYU_Depth_V2/test"]
        root=next((Path(x) for x in roots if x and (Path(x)/"rgb").is_dir() and (Path(x)/"depth").is_dir()),None)
        if root is None:raise FileNotFoundError("NYU Depth V2 local test rgb/depth directories absent")
        imgs=sorted(list((root/"rgb").glob("*.png"))+list((root/"rgb").glob("*.jpg")))
        if len(imgs)!=654 or len({x.stem for x in imgs})!=654:raise RuntimeError("NYU official test count mismatch")
        rows=[]
        for img in ordered(imgs,"ET-NYU-20261218:")[:100]:
            gt=root/"depth"/(img.stem+".png")
            d=np.array(Image.open(gt))
            if d.ndim!=2 or np.count_nonzero(d>0)<5000 or d.max()<=255:raise RuntimeError("invalid NYU depth annotation")
            rows.append({"id":img.stem,"image":str(img),"target":str(gt),"image_sha256":b.sha(img),"target_sha256":b.sha(gt)})
        return {"dataset":"NYU Depth V2 local official test export","selection":"100 deterministic images; fixed GT depth order pairs; scale invariant metric","rows":rows}
    raise RuntimeError("unsupported cohort")
def taskmodel(n,p,dev,probe):
    import torch,numpy as np
    from PIL import Image
    import transformers as tr
    meta=b.read(p/"extra_checkpoint.json")
    cls=getattr(tr,{"ast":"ASTForAudioClassification","sam":"SamModel","mask2former":"Mask2FormerForUniversalSegmentation","depthanything":"AutoModelForDepthEstimation"}[n])
    model=extra.checked_model(cls,meta)
    expected={"ast":"audio-spectrogram-transformer","sam":"sam","mask2former":"mask2former","depthanything":"depth_anything"}[n]
    if model.config.model_type!=expected:raise RuntimeError("checkpoint architecture mismatch")
    proc_cls=getattr(tr,{"ast":"AutoFeatureExtractor","sam":"SamProcessor","mask2former":"AutoImageProcessor","depthanything":"AutoImageProcessor"}[n])
    proc=proc_cls.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    if probe:
        data=make_cohort(n,p,model);b.atom(p/"cohort.json",data)
    else:data=b.read(p/"cohort.json")
    mh=b.digest(data);b.emit(n,"manifest",{"sha256":mh,**data})
    pt=b.Probe(model) if probe else b.Noise(model,dev)
    cache=[]
    for row in data["rows"]:
        if n=="ast":
            f=p/row["file"]
            if b.sha(f)!=row["sha256"]:raise RuntimeError("audio changed")
            inp=proc(np.load(f,allow_pickle=False),sampling_rate=16000,return_tensors="pt")
            y=row["label"]
        else:
            for k in ("image","target"):
                if b.sha(row[k])!=row[k+"_sha256"]:raise RuntimeError("frozen image/target changed")
            im=Image.open(row["image"]).convert("RGB");target=np.array(Image.open(row["target"]))
            if target.shape!=(im.height,im.width):raise RuntimeError("image-target shape differs")
            if n=="sam":
                inp=proc(images=im,input_boxes=[[row["box"]]],return_tensors="pt");y=torch.from_numpy(target==row["label"])
            else:
                inp=proc(images=im,return_tensors="pt")
                y=torch.from_numpy(target.astype("int64"))
            if n=="depthanything":
                flat=target.reshape(-1);valid=np.flatnonzero(flat>0)
                rng=np.random.default_rng(int(hashlib.sha256(row["id"].encode()).hexdigest()[:8],16))
                pairs=rng.choice(valid,size=(4096,2),replace=True)
                a,c=pairs.T;sel=flat[a]!=flat[c];a=a[sel];c=c[sel]
                if len(a)<1000:raise RuntimeError("insufficient ordinal depth pairs")
                y=(a,c,flat[a]<flat[c],target.shape)
        cache.append((dict(inp),y))
    def evaluate(full=False):
        sums=[];hist=torch.zeros((150,150),dtype=torch.int64)
        with torch.inference_mode():
            for inp,y in cache:
                b.old.check()
                dt=torch.float32 if probe else torch.float16
                x={k:v.to(dev,dtype=dt if v.is_floating_point() else v.dtype) for k,v in inp.items() if k not in ("original_sizes","reshaped_input_sizes")}
                if n=="ast":
                    z=model(**x).logits
                    if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite AST logits")
                    sums.append(float(z.argmax(-1).item()==y))
                elif n=="sam":
                    z=model(**x,multimask_output=False).pred_masks
                    if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite SAM masks")
                    mask=proc.image_processor.post_process_masks(z.detach().float().cpu(),inp["original_sizes"],inp["reshaped_input_sizes"])[0].squeeze().bool()
                    if mask.shape!=y.shape:raise RuntimeError("SAM mask shape mismatch")
                    union=(mask|y).sum().item()
                    sums.append((mask&y).sum().item()/union if union else 0.)
                elif n=="mask2former":
                    out=model(**x)
                    if not torch.isfinite(out.class_queries_logits).all() or not torch.isfinite(out.masks_queries_logits).all():raise b.NumericFailure("nonfinite segmentation logits")
                    pred=proc.post_process_semantic_segmentation(out,target_sizes=[tuple(y.shape)])[0].cpu().long()
                    valid=(y>0)&(y<=150)
                    if torch.any((pred<0)|(pred>=150)):raise RuntimeError("invalid semantic labels")
                    hist+=torch.bincount((y[valid]-1)*150+pred[valid],minlength=22500).reshape(150,150)
                else:
                    z=model(**x).predicted_depth
                    if not torch.isfinite(z).all():raise b.NumericFailure("nonfinite inverse depth")
                    a,c,near,shape=y
                    v=torch.nn.functional.interpolate(z.float().unsqueeze(1),size=shape,mode="bilinear",align_corners=False).cpu().numpy().reshape(-1)
                    sums.append(float(np.mean(np.where(v[a]==v[c],.5,(v[a]>v[c])==near))))
        if n=="mask2former":
            union=hist.sum(0)+hist.sum(1)-hist.diag()
            score=float((hist.diag()[union>0]/union[union>0]).mean())
        else:score=sum(sums)/len(sums)
        if full and score<{"ast":.65,"sam":.5,"mask2former":.15,"depthanything":.65}[n]:raise RuntimeError("clean task baseline below predeclared floor")
        return {"score":score,"frozen_cohort_n":len(cache),"full_population":False}
    return SimpleNamespace(model=model,pert=pt,manifest=mh,eval=evaluate)
def prepare(n):
    import torch
    if torch.cuda.is_available():raise RuntimeError("CPU prep must not see GPU")
    torch.set_num_threads(2)
    p,orig=configure(n,True)
    repo=b.read(p/"selection.json")["repo"] if n in VISION else TASKS[n]
    meta=extra.safe_snapshot(repo);b.atom(p/"extra_checkpoint.json",meta)
    m=vision(n,p,torch.device("cpu"),True) if n in VISION else taskmodel(n,p,torch.device("cpu"),True)
    ready={"checkpoint":b.REG[n]["checkpoint"],"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest,"revision":meta["revision"],"checkpoint_hash":b.digest(meta)}
    b.atom(p/"ready.json",ready)
    b.atom(p/"candidate_identity.json",{"model":n,"original_identity":orig,"candidate_checkpoint":ready["checkpoint"],"source_ready_sha256":b.sha(p/"ready.json"),"worker_sha256":b.sha(__file__),"spec":b.SPEC,"promotion":"none","parameter_policy":"unchanged B1.2; unknown tensors block","scope":"ImageNet shared manifest" if n in VISION else "separate task cohort"})
def compute(n,gpu,a):
    if n=="electra":
        if a not in HIGH:raise RuntimeError("electra extension levels only")
        return electra.compute(n,gpu,a)
    p,orig=configure(n)
    if n in FORMAL:
        if a not in HIGH:raise RuntimeError("formal extension levels only")
        return b.run(n,gpu,a)
    rec=b.read(p/"candidate_identity.json");ready=b.read(p/"ready.json")
    if rec["original_identity"]!=orig or rec["worker_sha256"]!=b.sha(__file__) or rec["source_ready_sha256"]!=b.sha(p/"ready.json") or ready["checkpoint_hash"]!=b.digest(b.read(p/"extra_checkpoint.json")):raise RuntimeError("new candidate identity differs")
    def build(name,dev):
        m=vision(n,p,dev,False) if n in VISION else taskmodel(n,p,dev,False)
        if m.pert.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:raise RuntimeError("CPU/GPU model/manifest mismatch")
        pt=m.pert;pt.restore();clean=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,0,"w"),b.seed(n,a,0,"b"));first=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,1,"w"),b.seed(n,a,1,"b"));second=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,0,"w"),b.seed(n,a,0,"b"));replay=b.model_digest(m.model)
        pt.restore()
        if clean!=b.model_digest(m.model) or first!=replay or first in (clean,second):raise RuntimeError("restore/replay failed")
        return m,ready
    b.build=build;b.run(n,gpu,a)
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        assert len(VISION)==12 and len(TASKS)==4 and not set(VISION)&set(b.REG)
        assert ordered([1,2,3],"x")==ordered([3,1,2],"x")
        print("EXPANSION_SELF_TEST_PASS",flush=True);raise SystemExit(0)
    mode,n=sys.argv[1:3]
    try:
        if mode=="prepare":prepare(n)
        elif mode=="compute":compute(n,int(sys.argv[3]),int(sys.argv[4]))
        else:raise RuntimeError("unknown mode")
    except Exception as e:
        b.emit(n,mode+"_error",{"model":n,"error_type":type(e).__name__,"traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)],"timestamp":time.time()})
        raise SystemExit(1)
