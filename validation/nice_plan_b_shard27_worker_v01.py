#!/usr/bin/env python3
"""Shard 27. Offline continuation with audited ASR cardinality recovery."""
import os,sys,time,json,traceback,importlib.metadata as md
from pathlib import Path
from types import SimpleNamespace
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex
import nice_et_campaign_extra_v01 as extra
import nice_plan_b_readyfirst_shard19_worker_v01 as rw
import nice_et_shard25_datasets_v01 as data
if b.JOB.name!="nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27":raise RuntimeError("Shard27 identity mismatch")
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard26"
SOURCE=b.JOB.parent/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard25"
AUDIO=("whispertiny","whispermedium","whisperlarge")
EXTEND=("depthanything","segformerb0","segformerb5","upernet")
CHECKPOINTS=dict(zip(AUDIO,("openai/whisper-tiny","openai/whisper-medium","openai/whisper-large-v3-turbo")))
def dep_path(group):
    return SOURCE/"isolated-repair-deps"/group
def runtime():
    packages=("torch","timm","transformers","tokenizers","huggingface_hub","soundfile","h5py","numpy","pyarrow")
    out={}
    for n in packages:
        try:out[n]=md.version(n)
        except md.PackageNotFoundError:out[n]=None
    return out

def strict_checkpoint(n,allow_bin=False):
    # No relaxed load or random heads. Record loading-key diagnostics and only
    # allow the exact tensor-only .bin layout on a supported torch runtime.
    def load(cls,meta):
        import torch
        from packaging.version import Version
        path=Path(meta["path"])
        for name,h in meta["files"].items():
            if not (path/name).is_file() or b.sha(path/name)!=h:raise RuntimeError("checkpoint bytes changed")
        safe=any(k.endswith(".safetensors") for k in meta["files"])
        if not safe and (not allow_bin or "pytorch_model.bin" not in meta["files"] or Version(torch.__version__.split("+")[0])<Version("2.6.0")):
            raise RuntimeError("unsupported tensor-only checkpoint")
        kwargs={"local_files_only":True,"trust_remote_code":False,"use_safetensors":safe,"output_loading_info":True}
        if not safe:kwargs["weights_only"]=True
        model,info=cls.from_pretrained(str(path),**kwargs)
        keys={k:[str(x)[:300] for x in info.get(k,[])][:200] for k in ("missing_keys","unexpected_keys","mismatched_keys")}
        b.emit(n,"checkpoint_key_audit",{"revision":meta["revision"],**keys,"safetensors":safe,"strict":True})
        if any(info.get(k) for k in keys):raise RuntimeError("non-exact checkpoint")
        return model.eval()
    extra.checked_model=load

def align_decode(generate,x,size):
    # Never guess which row was dropped. Discard a malformed batch and
    # regenerate every member on its original padded features in manifest order.
    if size<1 or not x or any(len(v)!=size for v in x.values()):
        raise RuntimeError("invalid audio feature cardinality")
    out=generate(x)
    if len(out)==size and all(isinstance(t,str) for t in out):return out,False
    retry=[]
    for i in range(size):
        item=generate({k:v[i:i+1] for k,v in x.items()})
        if len(item)!=1 or not isinstance(item[0],str):
            raise RuntimeError("single utterance cardinality mismatch")
        retry.append(item[0])
    return retry,True

def audio_model(n,dev,meta,probe=False):
    import torch
    from transformers import AutoProcessor,WhisperForConditionalGeneration
    if probe or n not in AUDIO:raise RuntimeError("only prepared Whisper candidates allowed")
    cohort,arrays=extra.audio_manifest(prepare=False)
    rows=cohort["rows"]
    if len(rows)!=100 or len(arrays)!=100:raise RuntimeError("frozen ASR cohort changed")
    proc=AutoProcessor.from_pretrained(meta["path"],local_files_only=True,trust_remote_code=False)
    model=extra.checked_model(WhisperForConditionalGeneration,meta)
    if model.config.model_type!="whisper":raise RuntimeError("wrong audio architecture")
    pt=b.Noise(model,dev)
    mh=b.digest(cohort);b.emit(n,"manifest",{"sha256":mh,**cohort})
    m=SimpleNamespace(model=model,pert=pt,manifest=mh,batch=4,cache=None)
    refs=[extra.words(r["text"]) for r in rows]
    expected=sum(map(len,refs))
    def generate(x):
        b.old.check()
        out=model.generate(**x,language="en",task="transcribe",do_sample=False,num_beams=1,
            max_new_tokens=192,return_dict_in_generate=True,output_scores=True)
        for z in out.scores:
            if torch.isnan(z).any() or torch.isposinf(z).any() or not torch.isfinite(z).any(dim=-1).all():
                raise b.NumericFailure("nonfinite ASR generation scores")
        ids=out.sequences
        if len(ids)!=len(next(iter(x.values()))):return []
        return proc.batch_decode(ids,skip_special_tokens=True)
    def evaluate(full=False):
        if m.cache is None:
            m.cache=[proc(arrays[i:i+m.batch],sampling_rate=16000,return_tensors="pt",
                          padding="max_length",return_attention_mask=True) for i in range(0,len(arrays),m.batch)]
        errs=total=seen=0;retries=[]
        with torch.inference_mode():
            for inp in m.cache:
                x={k:v.to(device=dev,dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in inp.items()}
                size=min(m.batch,len(rows)-seen)
                hyps,retried=align_decode(generate,x,size)
                if retried:retries.append(seen)
                for hyp in hyps:
                    ref=refs[seen];seen+=1
                    errs+=extra.edit_distance(ref,extra.words(hyp));total+=len(ref)
        if seen!=100 or total!=expected or not total:raise RuntimeError("audio evaluation count mismatch")
        wer=errs/total
        if full and wer>.4:raise RuntimeError("clean ASR WER exceeds 40% admission floor")
        metrics={"score":max(0.,1.-wer),"wer":wer,"word_errors":errs,"reference_words":total,"utterances":100,"full_cohort":False}
        if retries:metrics["redecoded_batch_offsets"]=retries
        return metrics
    m.eval=evaluate
    return m

def check_audio(n,p):
    original=ex.identity()
    if any((ex.ORIGINAL/"models"/n).glob("s*_b*.jsonl")):raise RuntimeError("formal model collision")
    orig_ck=b.REG[n]["checkpoint"]
    b.REG[n]=dict(b.REG[n],checkpoint=CHECKPOINTS[n],adapter="candidate_audio",cohort="LibriSpeech clean test frozen 100",metric="max(0,1-WER)")
    b.STORE=ex.CANDIDATE
    prior=b.read(p/"candidate_identity.json")
    expected={"model":n,"original_checkpoint":orig_ck,"candidate_checkpoint":CHECKPOINTS[n],
        "original_identity":original,"candidate_registry_hash":b.digest(b.REG),"spec":b.SPEC,
        "source_ready_sha256":b.sha(p/"ready.json"),"parameter_policy":"fixed LibriSpeech clean test 100-utterance candidate; score=max(0,1-WER); raw WER retained; no formal promotion",
        "protocol":"B1.2 noise; candidate checkpoint/adapter; manual review required",
        "worker_sha256":b.sha(Path(__file__).with_name("nice_plan_b_campaign_shard25r1_worker_v01.py")),
        "adapter_sha256":b.sha(extra.__file__),"promotion":"none"}
    if b.digest(prior)!=b.digest(expected):raise RuntimeError("Whisper predecessor identity mismatch")
    b.emit(n,"asr_continuation",{"source_identity":b.digest(prior),"worker_sha256":b.sha(__file__),
        "policy":"regenerate each item only on cardinality mismatch; validate 100 utterances and reference word count; mark retried batches in new rows",
        "previous_job":PREV.name,"formal_promotion":"none"})

def whisper(n,gpu,a,p):
    check_audio(n,p)
    extra.audio_model=audio_model
    def build(name,dev):
        if n!=name:raise RuntimeError("wrong ASR candidate")
        m,d=extra.build(n,dev,p)
        pt=m.pert;pt.restore();clean=b.model_digest(m.model)
        sw=b.seed(n,a,0,"w");sb=b.seed(n,a,0,"b")
        pt.apply(a/100,sw,sb);first=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,1,"w"),b.seed(n,a,1,"b"));second=b.model_digest(m.model)
        pt.apply(a/100,sw,sb);replay=b.model_digest(m.model);pt.restore()
        if clean!=b.model_digest(m.model) or first!=replay or first in (clean,second):raise RuntimeError("restore/replay failed")
        return m,d
    b.build=build;b.run(n,gpu,a)

def main():
    if sys.argv[1:]==["--self-test"]:
        assert len(set(AUDIO+EXTEND))==7
        x={"x":[0,1,2,3]}
        assert align_decode(lambda y:[str(i) for i in y["x"]],x,4)==(["0","1","2","3"],False)
        assert align_decode(lambda y:[str(y["x"][0])],x,4)==(["0","1","2","3"],True)
        try:align_decode(lambda y:[],x,4)
        except RuntimeError:pass
        else:raise RuntimeError("missing ASR output admitted")
        print("SHARD27_ASR_SELF_TEST_PASS",flush=True);return
    mode,n,gpu,a=sys.argv[1:];gpu=int(gpu);a=int(a)
    if mode!="compute" or gpu not in (0,1) or not ((n in AUDIO and a in ex.BASE) or (n in EXTEND and a in ex.HIGH)):
        raise RuntimeError("outside Shard27 plan")
    p=ex.CANDIDATE/"models"/n
    prior=b.read(p/"repair_runtime.json")
    if prior["versions"]!=runtime():raise RuntimeError("predecessor runtime mismatch")
    if not (p/"baseline.json").is_file():raise RuntimeError("missing clean baseline")
    if n in AUDIO:whisper(n,gpu,a,p)
    else:
        for level in ex.BASE:
            ids=[json.loads(l)["trial_id"] for f in p.glob("s%03d_b*.jsonl"%level) for l in f.read_text().splitlines() if l.strip()]
            if sorted(ids)!=list(range(b.TRIALS)):raise RuntimeError("incomplete base groups")
        if n=="depthanything":ex.compute(n,gpu,a)
        else:
            rw.ade_manifest=data.ade_manifest
            if n=="segformerb5":strict_checkpoint(n,allow_bin=True)
            rw.compute(n,gpu,a)
    if len(b.all_rows(n,a))!=b.TRIALS:raise RuntimeError("incomplete group")
if __name__=="__main__":
    try:main()
    except Exception as e:
        n=sys.argv[2] if len(sys.argv)>2 and sys.argv[2] in AUDIO+EXTEND else "shard27"
        b.emit(n,"compute_error",{"model":n,"error_type":type(e).__name__,"timestamp":time.time(),
            "traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)]})
        raise SystemExit(1)
