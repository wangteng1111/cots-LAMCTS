#!/usr/bin/env python3
"""Isolated regression for two blocked Whisper trials. Never append experiment scores."""
import os,sys,json,time,traceback,tempfile,subprocess,resource,importlib.metadata as md
from types import SimpleNamespace
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex
import nice_et_campaign_extra_v01 as extra
if b.JOB.name!="nice-error-tolerance-plan-b-20261224-v12-adaptive-shard29":raise RuntimeError("diagnostic identity mismatch")
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27"
TARGETS={"whispermedium":(30,478,0),"whisperlarge":(40,145,1)}
AUDIO=("whispertiny","whispermedium","whisperlarge")
from nice_et_whisper_safe_decode_v01 import decode_window

CHECKPOINTS=dict(zip(AUDIO,("openai/whisper-tiny","openai/whisper-medium","openai/whisper-large-v3-turbo")))
def runtime():
    packages=("torch","timm","transformers","tokenizers","huggingface_hub","soundfile","h5py","numpy","pyarrow")
    out={}
    for n in packages:
        try:out[n]=md.version(n)
        except md.PackageNotFoundError:out[n]=None
    return out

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
        TRACE.update(generations=TRACE["generations"]+1,batch_size=len(next(iter(x.values()))))
        save(n,"decoding")
        b.old.check()
        opts=dict(language="en",task="transcribe",do_sample=False,num_beams=1,
                  max_new_tokens=192,return_dict_in_generate=True,output_scores=True)
        out=decode_window(model,x,opts,TRACE["recoveries"],
                          {"call":TRACE["generations"],"batch_start":TRACE["batch_start"]})
        for z in out.scores:
            if torch.isnan(z).any() or torch.isposinf(z).any() or not torch.isfinite(z).any(dim=-1).all():
                raise b.NumericFailure("nonfinite ASR generation scores")
        ids=out.sequences
        if len(ids)!=len(next(iter(x.values()))):return []
        decoded=proc.batch_decode(ids,skip_special_tokens=True)
        TRACE["decoded_hashes"].append(b.digest(decoded))
        return decoded
    def evaluate(full=False):
        if m.cache is None:
            m.cache=[proc(arrays[i:i+m.batch],sampling_rate=16000,return_tensors="pt",
                          padding="max_length",return_attention_mask=True) for i in range(0,len(arrays),m.batch)]
        errs=total=seen=0;retries=[]
        with torch.inference_mode():
            for inp in m.cache:
                x={k:v.to(device=dev,dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in inp.items()}
                size=min(m.batch,len(rows)-seen)
                TRACE["batch_start"]=seen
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
        "policy":"retry only unproductive short-window calls using a single full-window generation, split only for cardinality mismatch; compare all 100 utterances across two replays; no ledger writes",
        "guard_sha256":b.sha(Path(__file__).with_name("nice_et_whisper_safe_decode_v01.py")),
        "previous_job":PREV.name,"formal_promotion":"none"})


TRACE={"recoveries":[],"decoded_hashes":[],"generations":0,"diagnostic_only":True,"ledger_rows_written":0}
def save(n,state):
    TRACE.update(state=state,timestamp=time.time(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    b.emit(n,"diagnostic",TRACE)

def probe(n):
    import torch
    a,k,gpu=TARGETS[n]
    p=PREV/"candidate-store/models"/n
    TRACE.update(model=n,sigma=a,trial_id=k,phase="identity",gpu=gpu)
    save(n,"started")
    rows=[json.loads(line) for f in p.glob("s%03d_b*.jsonl"%a) for line in f.read_text().splitlines() if line.strip()]
    if sorted(x["trial_id"] for x in rows)!=list(range(k)):raise RuntimeError("source IDs mismatch")
    if b.read(p/"repair_runtime.json")["versions"]!=runtime():raise RuntimeError("package versions changed")
    check_audio(n,p)
    meta=b.read(p/"baseline.json")
    dev=b.old.init_torch(gpu)
    torch.cuda.set_per_process_memory_fraction(0.40,gpu)
    b.smoke(dev);b.offline()
    extra.audio_model=audio_model
    m,d=extra.build(n,dev,p)
    pt=m.pert
    if (pt.mask_hash,pt.model_hash,m.manifest,m.batch)!=(meta["mask_sha256"],meta["model_state_sha256"],meta["manifest_sha256"],meta["batch"]):
        raise RuntimeError("model or cohort identity mismatch")
    pt.restore()
    m.model.register_forward_hook(b.finite_hook)
    TRACE["phase"]="baseline"
    if b.evaluate(m)!=meta["subset_metrics"]:raise RuntimeError("baseline changed")
    if TRACE["recoveries"]:raise RuntimeError("clean baseline required recovery")
    TRACE["baseline_verified"]=True
    def evaluate_trial(i,phase):
        TRACE.update(phase=phase,generations=0,recoveries=[],decoded_hashes=[],active_trial=i)
        save(n,"applying_noise")
        pt.apply(a/100,b.seed(n,a,i,"w"),b.seed(n,a,i,"b"))
        metrics=b.evaluate(m)
        if metrics["utterances"]!=100 or metrics["reference_words"]!=meta["subset_metrics"]["reference_words"]:
            raise RuntimeError("trial coverage changed")
        return metrics,b.digest(TRACE["decoded_hashes"]),list(TRACE["recoveries"])
    prior=next(row for row in rows if row["trial_id"]==k-1)
    metrics,_,events=evaluate_trial(k-1,"last_good_control")
    if events or any(prior.get(key)!=val for key,val in metrics.items()):
        raise RuntimeError("earlier trial failed exact control")
    TRACE["control_verified"]=True
    first=evaluate_trial(k,"repair")
    if not any(ev["reason"]=="zero_or_negative_seek" for ev in first[2]):raise RuntimeError("target did not reproduce zero seek")
    pt.restore()
    second=evaluate_trial(k,"independent_replay")
    if second!=first:raise RuntimeError("repaired transcription not reproducible")
    TRACE.update(decoded_digest=second[1],verified_utterances=second[0]["utterances"],
                 reference_words=second[0]["reference_words"],replay_verified=True)
    save(n,"repair_verified")

def verify_trace(n,t):
    a,k,gpu=TARGETS[n]
    if (t.get("model")!=n or t.get("state")!="repair_verified"
        or (t["sigma"],t["trial_id"],t["gpu"])!=(a,k,gpu)
        or t.get("active_trial")!=k or t.get("phase")!="independent_replay"
        or not all(t.get(f) is True for f in ("baseline_verified","control_verified","replay_verified","diagnostic_only"))
        or t["ledger_rows_written"]!=0 or t["verified_utterances"]!=100 or t["reference_words"]!=1694
        or not any(e["reason"]=="zero_or_negative_seek" for e in t["recoveries"])
        or not t["decoded_hashes"] or b.digest(t["decoded_hashes"])!=t["decoded_digest"]):
        raise RuntimeError("incomplete regression evidence: "+n)
    return t["decoded_digest"]

def main():
    if len(sys.argv)>1:
        n=sys.argv[1]
        if n not in TARGETS:raise ValueError("outside diagnostic scope")
        try:probe(n)
        except Exception as e:
            TRACE.update(error_type=type(e).__name__,frames=[(Path(t.filename).name,t.lineno,t.name) for t in traceback.extract_tb(e.__traceback__)[-6:]])
            save(n,"error");raise
        return
    from concurrent.futures import ThreadPoolExecutor,as_completed
    py=b.A1/"nice-venv/bin/python"
    dep=b.JOB.parent/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard25/isolated-repair-deps/audio"
    results={}
    def diagnose(n):
        with tempfile.TemporaryDirectory(prefix="asr29-",dir="/tmp") as tmp:
            env=dict(os.environ,TMPDIR=tmp,TEMP=tmp,TMP=tmp,HF_HOME=str(b.HF_OLD),HF_HUB_CACHE=str(b.HF_OLD/"hub"),
                HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                NICE_DEADLINE=str(time.time()+870),PYTHONDONTWRITEBYTECODE="1",TORCH_HOME=str(b.STORE/"torch"),
                PYTHONPATH=os.pathsep.join([str(dep),str(b.STORE/"python-deps"),os.environ.get("PYTHONPATH","")]))
            try:rc=subprocess.run([str(py),"-u",str(Path(__file__).resolve()),n],env=env,timeout=900).returncode
            except subprocess.TimeoutExpired:rc="timeout"
            f=b.ART/(n+"_diagnostic.json")
            return {"outcome":rc,"trace":b.read(f) if f.exists() else {}}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(diagnose,n):n for n in TARGETS}
        for fut in as_completed(pending):
            n=pending[fut]
            try:results[n]=fut.result()
            except Exception as err:results[n]={"outcome":type(err).__name__,"trace":{}}
            b.atom(b.ART/"isolated_diagnostics.json",results)
            print(n,results[n]["outcome"],results[n]["trace"].get("state"),flush=True)
    if any(v["outcome"]!=0 or v["trace"].get("state")!="repair_verified" for v in results.values()):
        raise RuntimeError("see isolated diagnostics")
    for n in TARGETS:verify_trace(n,results[n]["trace"])
    b.atom(b.ART/"verified_repair.json",results)
if __name__=="__main__":main()
