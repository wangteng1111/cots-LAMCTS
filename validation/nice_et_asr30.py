#!/usr/bin/env python3
"""Shard 30 ASR: use verified Shard 29 short-window decoder for continuation."""
import importlib.metadata as md
from types import SimpleNamespace
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex
import nice_et_campaign_extra_v01 as extra
from nice_et_followup import index
RESUME=index(b.JOB.name)==32
if not RESUME and b.JOB.name!="nice-error-tolerance-plan-b-20261225-v12-adaptive-shard30":raise RuntimeError("diagnostic identity mismatch")
PREV=b.JOB.parent/"nice-error-tolerance-plan-b-20261224-v12-adaptive-shard29"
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
        "policy":"retry only unproductive short-window calls using a single full-window generation, split only for cardinality mismatch; compare all 100 utterances across two replays; resume with recovery metadata",
        "guard_sha256":b.sha(Path(__file__).with_name("nice_et_whisper_safe_decode_v01.py")),
        "previous_job":PREV.name,"formal_promotion":"none"})


TRACE={"recoveries":[],"decoded_hashes":[],"generations":0,"diagnostic_only":True,"ledger_rows_written":0}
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


def compute(n,gpu,a):
    if n not in TARGETS or a not in ex.BASE:raise ValueError(n)
    p=ex.CANDIDATE/"models"/n
    review=b.read(Path(__file__).parent/"reports/shard29_whisper_replay_review.json")
    t=b.read(PREV/"artifacts"/(n+"_diagnostic.json"))
    digest=verify_trace(n,t)
    if review["job_id"]!=PREV.name or digest!=review["models"][n]["decoded_digest"]:
        raise RuntimeError("trace disagrees with pinned independent review")
    if runtime()!=b.read(p/"repair_runtime.json")["versions"]:raise RuntimeError("ASR environment drift")
    check_audio(n,p)
    meta=b.read(p/"baseline.json")
    start,k,_=TARGETS[n]
    ids=sorted(x["trial_id"] for x in b.all_rows(n,a))
    if RESUME:
        if (n,a,gpu)!=("whispermedium",50,0) or len(ids)>=b.TRIALS or ids!=list(range(len(ids))):
            raise RuntimeError("unexpected 32 prefix or GPU")
    elif a<start or ids!=list(range(k if a==start else 0)):raise RuntimeError("unexpected ASR prefix")
    extra.audio_model=audio_model
    def build(name,dev):
        m,ready=extra.build(name,dev,p)
        if (m.manifest,m.pert.mask_hash,m.pert.model_hash,m.batch)!=(meta["manifest_sha256"],meta["mask_sha256"],meta["model_state_sha256"],meta["batch"]):
            raise RuntimeError("ASR identity mismatch")
        evaluate=m.eval
        phase={"id":None}
        apply=m.pert.apply
        seed_ids={b.seed(n,a,i,"w"):i for i in range(b.TRIALS)}
        def track(alpha,sw,sb,*args,**kw):
            phase["id"]=seed_ids.get(sw) if alpha else None
            return apply(alpha,sw,sb,*args,**kw)
        m.pert.apply=track
        def guarded(full=False):
            TRACE.update(generations=0,decoded_hashes=[],recoveries=[])
            i=phase["id"]
            try:v=evaluate(full)
            except (b.NumericFailure,b.large.NumericalFailure) as e:
                if i is None or (a==start and i==k):raise RuntimeError("ASR replay not finite") from e
                raise
            if i is None:
                if TRACE["recoveries"] or v!=meta["subset_metrics"]:raise RuntimeError("clean ASR changed")
            else:
                h=b.digest(TRACE["decoded_hashes"])
                if a==start and i==k and (h!=digest or not any(e["reason"]=="zero_or_negative_seek" for e in TRACE["recoveries"])):raise RuntimeError("repaired trial transcript mismatch")
                v.update(decode_revision="short-window-v1",decoded_digest=h,seek_recoveries=list(TRACE["recoveries"]))
            return v
        m.eval=guarded
        return m,ready
    b.build=build
    b.run(n,gpu,a)
