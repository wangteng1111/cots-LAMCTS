"""New isolated candidate adapters for ET campaign. No changes to formal engine."""
import io, os, re, hashlib, random, math
from pathlib import Path
from types import SimpleNamespace
import nice_plan_b_v12 as b

AUDIO=("whispertiny","whispermedium","whisperlarge","wav2vec2")
EXTRA=("siglip2",)+AUDIO
DATA_REV="fed4943ea9bdc207dc01b65e0928dd100e18a2a1"
DATA_REPO="openslr/librispeech_asr"
DATA_ROOT=b.JOB.parent.parent/"state/et-campaign-v01/librispeech-clean-100"
def safe_snapshot(repo):
    import shutil
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi().model_info(repo,files_metadata=True,timeout=60)
    if not info.sha:raise RuntimeError("no immutable revision")
    files=[f for f in info.siblings if "/" not in f.rfilename and f.rfilename.endswith(".safetensors") and (f.rfilename=="model.safetensors" or f.rfilename.startswith("model-"))]
    if not files or any(f.size is None for f in files):raise RuntimeError("no verified safetensors files")
    cache=Path(os.environ["HF_HOME"]);cache.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(cache).free<sum(f.size for f in files)+10*1024**3:raise RuntimeError("insufficient disk reserve")
    path=Path(snapshot_download(repo,revision=info.sha,allow_patterns=[f.rfilename for f in files]+["*.json","*.txt","*.model","*.tiktoken"],max_workers=1))
    for f in files:
        if not (path/f.rfilename).is_file() or (path/f.rfilename).stat().st_size!=f.size:raise RuntimeError("snapshot incomplete")
    return {"repo":repo,"revision":info.sha,"path":str(path),"files":{f.name:b.sha(f) for f in sorted(path.iterdir()) if f.is_file()}}
def checked_model(cls,meta):
    path=Path(meta["path"])
    for name,h in meta["files"].items():
        if not (path/name).is_file() or b.sha(path/name)!=h:raise RuntimeError("checkpoint bytes changed")
    model,info=cls.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,use_safetensors=True,output_loading_info=True)
    if info.get("missing_keys") or info.get("unexpected_keys") or info.get("mismatched_keys"):raise RuntimeError("non-exact checkpoint")
    return model.eval()
def audio_manifest(prepare=False):
    import soundfile as sf
    import numpy as np
    path=DATA_ROOT/"manifest.json"
    if not path.exists():
        if not prepare:raise RuntimeError("audio cohort not frozen")
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download
        root=Path(snapshot_download(DATA_REPO,repo_type="dataset",revision=DATA_REV,allow_patterns=["clean/test/*.parquet"],max_workers=1))
        files=sorted((root/"clean/test").glob("*.parquet"))
        if not files:raise RuntimeError("LibriSpeech clean test parquet unavailable")
        ids=[]
        for f in files:
            ids.extend(str(x) for x in pq.read_table(f,columns=["id"])["id"].to_pylist())
        if len(ids)!=2620 or len(set(ids))!=2620:raise RuntimeError("LibriSpeech clean test identity mismatch")
        order=sorted(ids,key=lambda x:hashlib.sha256(("ET-audio-20261216:"+x).encode()).digest())
        wanted=set(order[:200]);rank={v:i for i,v in enumerate(order)}
        DATA_ROOT.mkdir(parents=True,exist_ok=True)
        rows=[]
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=16,columns=["id","text","audio"]):
                for row in batch.to_pylist():
                    ident=str(row["id"])
                    if ident not in wanted:continue
                    raw=row["audio"]["bytes"]
                    if not raw:raise RuntimeError("missing audio bytes")
                    x,sr=sf.read(io.BytesIO(raw),dtype="float32")
                    if sr!=16000 or x.ndim!=1 or not np.isfinite(x).all() or not len(x):raise RuntimeError("invalid audio example")
                    if len(x)>480000:continue # fixed Whisper 30-second input eligibility
                    h=hashlib.sha256(raw).hexdigest();name=h+".flac";(DATA_ROOT/name).write_bytes(raw)
                    rows.append({"id":ident,"text":str(row["text"]),"audio":name,"sha256":h,"samples":len(x)})
        if len(rows)<100 or len({x["id"] for x in rows})!=len(rows):raise RuntimeError("audio cohort incomplete")
        rows=sorted(rows,key=lambda x:rank[x["id"]])[:100]
        rows.sort(key=lambda x:x["id"])
        b.atom(path,{"repo":DATA_REPO,"revision":DATA_REV,"split":"clean/test","population":2620,"n":100,"selection":"100 smallest SHA256(ET-audio-20261216:+id) among clips <=30 seconds; first 200 ranks screened","rows":rows})
    data=b.read(path)
    if data["revision"]!=DATA_REV or len(data["rows"])!=100 or len({r["id"] for r in data["rows"]})!=100:raise RuntimeError("audio cohort differs")
    arrays=[]
    for row in data["rows"]:
        f=DATA_ROOT/row["audio"]
        if b.sha(f)!=row["sha256"]:raise RuntimeError("frozen audio bytes changed")
        x,sr=sf.read(f,dtype="float32")
        if sr!=16000 or x.ndim!=1 or len(x)!=row["samples"] or not np.isfinite(x).all():raise RuntimeError("audio decode differs")
        arrays.append(x)
    return data,arrays
def edit_distance(a,c):
    prev=list(range(len(c)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(c,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]
def words(x):return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",x.lower())
def audio_model(n,dev,meta,probe=False):
    import torch
    from transformers import AutoProcessor,WhisperForConditionalGeneration,AutoModelForCTC
    data,arrays=audio_manifest(prepare=probe)
    proc=AutoProcessor.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    whisper=n.startswith("whisper")
    model=checked_model(WhisperForConditionalGeneration if whisper else AutoModelForCTC,meta)
    if model.config.model_type!=("whisper" if whisper else "wav2vec2"):raise RuntimeError("wrong audio architecture")
    pt=b.Probe(model) if probe else b.Noise(model,dev)
    mh=b.digest(data);b.emit(n,"manifest",{"sha256":mh,**data})
    m=SimpleNamespace(model=model,pert=pt,manifest=mh,batch=4 if whisper else 8,cache=None)
    def inputs(xs):
        return proc(xs,sampling_rate=16000,return_tensors="pt",padding="max_length" if whisper else "longest",return_attention_mask=True)
    inputs(arrays[:1])
    def evaluate(full=False):
        # Explicit 100-utterance candidate cohort; no claim of full 2620-sample baseline.
        errs=total=0
        if m.cache is None:
            m.cache=[inputs(arrays[i:i+m.batch]) for i in range(0,len(arrays),m.batch)]
        with torch.inference_mode():
            for j,inp in enumerate(m.cache):
                b.old.check()
                x={k:v.to(device=dev,dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in inp.items()}
                if whisper:
                    out=model.generate(**x,language="en",task="transcribe",do_sample=False,num_beams=1,
                        max_new_tokens=192,return_dict_in_generate=True,output_scores=True)
                    for z in out.scores:
                        if torch.isnan(z).any() or torch.isposinf(z).any() or not torch.isfinite(z).any(dim=-1).all():raise b.NumericFailure("nonfinite ASR generation scores")
                    ids=out.sequences
                else:
                    logits=model(**x).logits
                    if not torch.isfinite(logits).all():raise b.NumericFailure("nonfinite CTC logits")
                    ids=logits.argmax(-1)
                    # For padded variable-length clips remove padded output frames.
                    lens=model._get_feat_extract_output_lengths(x["attention_mask"].sum(-1))
                    ids=[seq[:int(k)].tolist() for seq,k in zip(ids,lens)]
                hyps=proc.batch_decode(ids,skip_special_tokens=True)
                for r,h in zip(data["rows"][j*m.batch:j*m.batch+len(hyps)],hyps):
                    ref=words(r["text"]);errs+=edit_distance(ref,words(h));total+=len(ref)
        if total!=sum(len(words(r["text"])) for r in data["rows"]) or not total:raise RuntimeError("audio evaluation count mismatch")
        wer=errs/total
        if full and wer>.4:raise RuntimeError("clean ASR WER exceeds 40% admission floor")
        return {"score":max(0.,1.-wer),"wer":wer,"word_errors":errs,"reference_words":total,"utterances":100,"full_cohort":False}
    m.eval=evaluate
    return m
def siglip_model(n,dev,meta,probe=False):
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Siglip2Model
    from torchvision.models import ResNet50_Weights
    proc=AutoProcessor.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    model=checked_model(Siglip2Model,meta)
    if model.config.model_type!="siglip2":raise RuntimeError("wrong SigLIP architecture")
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
def prepare(n,p,repo):
    import torch
    meta=safe_snapshot(repo)
    b.atom(p/"extra_checkpoint.json",meta)
    m=(audio_model if n in AUDIO else siglip_model)(n,torch.device("cpu"),meta,True)
    ready={"checkpoint":repo,"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest,
        "revision":meta["revision"],"checkpoint_hash":b.digest(meta)}
    b.atom(p/"ready.json",ready)
    b.emit(n,"extra_checkpoint",meta)
    b.emit(n,"extra_preflight",{"model":n,"revision":meta["revision"],"manifest_sha256":m.manifest,
        "scope":"100 utterances; score=max(0,1-WER); separate candidate" if n in AUDIO else "same ImageNet sample and prompts as CLIP; model-specific processor"})
def build(n,dev,p):
    meta=b.read(p/"extra_checkpoint.json");ready=b.read(p/"ready.json")
    if b.digest(meta)!=ready["checkpoint_hash"]:raise RuntimeError("extra checkpoint metadata mismatch")
    m=(audio_model if n in AUDIO else siglip_model)(n,dev,meta)
    if m.pert.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:raise RuntimeError("extra CPU/GPU identity mismatch")
    return m,ready
