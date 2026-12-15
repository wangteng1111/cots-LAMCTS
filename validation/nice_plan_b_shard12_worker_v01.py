#!/usr/bin/env python3
"""Non-detection candidate preparation and B1.2 computation. Never mutate formal store."""
import os,sys,time,json,traceback,shutil
from pathlib import Path
import nice_plan_b_v12 as b
JOB=b.JOB; ART=b.ART; ORIGINAL=b.STORE
PREV=JOB.parent/"nice-error-tolerance-plan-b-20261214-v12-adaptive-shard11"
REPAIR=JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
CANDIDATE=JOB/"candidate-store"
CHECKPOINTS={"repvit":"repvit_m1_5.dist_450e_in1k",
    "convnextv2huge":"convnextv2_huge.fcmae_ft_in22k_in1k_384",
    "swinv2base":"swinv2_base_window12to16_192to256.ms_in22k_ft_in1k",
    "olmo3_7b":"allenai/Olmo-3-1025-7B",
    "electra":"Hazqeel/electra-small-finetuned-sst2",
    "deberta":"vroomhf/deberta-v3-base-finetuned-sst2",
    "mamba2":"AntonV/mamba2-2.7b-hf"}
NAMES=("repvit","convnextv2huge","swinv2base","nfnet","efficientformerv2","deeplab","albert","mistral7b","olmo3_7b","llama32_1b","llama32_3b","llama31_8b","gemma2_2b","gemma2_9b","gemma3_1b","electra","deberta","mamba2","vmamba")
PINS={"llama32_1b":"4e20de362430cd3b72f300e6b0f18e50e7166e08",
    "llama32_3b":"13afe5124825b4f3751f836b40dafda64c1ed062",
    "llama31_8b":"d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    "gemma2_2b":"c5ebcd40d208330abc697524c919956e692655cf",
    "gemma2_9b":"33c193028431c2fde6c6e51f29e6f17b60cbfac6",
    "gemma3_1b":"fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"}
SST=("electra","deberta")
SSM=("mamba2","vmamba")
REUSED=("swinv2base","nfnet","efficientformerv2","albert","mistral7b")
POLICIES={"electra":"pinned SST-2 classifier; strict head and frozen labels; candidate only","deberta":"pinned SST-2 candidate; strict head and frozen labels; candidate only","mamba2":"SSM parameter inventory only; no SSM coefficient exclusion approved","vmamba":"SSM parameter inventory only; no SSM coefficient exclusion approved","nfnet":"raw convolution weight/bias perturbation; learned standardized-convolution gain excluded as separate auxiliary scale",
    "efficientformerv2":"relative positional attention_biases explicitly excluded; all other original B1.2 mask rules unchanged"}
def identity():
    x=b.read(ORIGINAL/"identity.json")
    expected={"spec_hash":b.digest(b.SPEC),"registry_hash":b.digest(b.REG),
        "engine_sha256":b.sha(Path(b.__file__)),
        "registry_source_sha256":b.sha(Path(b.__file__).with_name("nice_plan_b_v11_registry.py"))}
    if x!=expected:raise RuntimeError("formal identity mismatch")
    return x
def configure(n):
    if n not in NAMES:raise RuntimeError("non-detection allowlist violation")
    if b.REG[n]["adapter"] in ("legacy_yolo","legacy_detr") or (b.REG[n]["adapter"]=="pending" and n not in SST+SSM):raise RuntimeError("detector/pending prohibited")
    orig=identity();original_checkpoint=b.REG[n]["checkpoint"]
    if any((ORIGINAL/"models"/n).glob("s*_b*.jsonl")):
        raise RuntimeError("existing formal raw rows; separate review required")
    b.REG[n]=dict(b.REG[n],checkpoint=CHECKPOINTS.get(n,original_checkpoint))
    if n in SST:b.REG[n].update(adapter="legacy_bert",cohort="GLUE SST-2 validation",metric="accuracy")
    if n=="mamba2":b.REG[n].update(adapter="llm")
    if n=="vmamba":b.REG[n].update(adapter="legacy_vision")
    b.STORE=CANDIDATE
    # Reuse prior repair cache for the two already-admitted vision checkpoints.
    b.TH=(REPAIR/"repair-store/torch") if n in ("repvit","convnextv2huge") else ORIGINAL/"torch"
    b.BHF=CANDIDATE/"hf"
    b.TH.mkdir(parents=True,exist_ok=True);b.BHF.mkdir(parents=True,exist_ok=True)
    if n in ("nfnet","efficientformerv2"):
        original_masks=b.masks
        def audited_masks(model):
            es,aliases,excluded,unknown=original_masks(model)
            allowed=[]
            for key in unknown:
                parent,_,leaf=key.rpartition(".")
                module=model.get_submodule(parent)
                # Only specifically identified auxiliary parameter families are excluded.
                if n=="nfnet" and leaf=="gain" and "stdconv" in type(module).__name__.lower() and key in dict(model.named_parameters()):
                    allowed.append(key)
                elif n=="efficientformerv2" and leaf=="attention_biases" and "attention" in type(module).__name__.lower() and key in dict(model.named_parameters()):
                    allowed.append(key)
            for e in excluded:
                if e["name"] in allowed:e["reason"]="shard11_explicit_auxiliary_exclusion"
            b.emit(n,"parameter_policy",{"policy":POLICIES[n],"excluded_special":allowed,
                "remaining_unknown":[x for x in unknown if x not in allowed],"timestamp":time.time()})
            return es,aliases,excluded,[x for x in unknown if x not in allowed]
        b.masks=audited_masks
    p=b.md(n)
    return p,orig,original_checkpoint
def write_identity(n,p,orig,old):
    ready=b.read(p/"ready.json")
    record={"model":n,"original_checkpoint":old,"candidate_checkpoint":b.REG[n]["checkpoint"],
        "original_identity":orig,"candidate_registry_hash":b.digest(b.REG),"spec":b.SPEC,
        "source_ready_sha256":b.sha(p/"ready.json"),"parameter_policy":POLICIES.get(n,"original B1.2 mask"),
        "protocol":"B1.2 noise; candidate checkpoint/adapter; manual review required",
        "worker_sha256":b.sha(Path(__file__)),"promotion":"none"}
    if (p/"candidate_identity.json").exists():
        prior=b.read(p/"candidate_identity.json")
        # Prior Shard10 two candidates retain their exact inherited identity.
        if n in ("repvit","convnextv2huge"):
            if prior.get("original_identity")!=orig or prior.get("candidate_checkpoint")!=b.REG[n]["checkpoint"] or prior.get("source_ready_sha256")!=record["source_ready_sha256"] or prior.get("candidate_registry_hash")!=record["candidate_registry_hash"]:
                raise RuntimeError("inherited candidate identity mismatch")
        else:
            # JSON canonicalization makes tuple/list serialization equivalent, while
            # preserving every scientific field. The prior worker hash is allowed
            # only for an explicitly inherited, zero-row Shard11 prepared model.
            expected=dict(record)
            old_worker=Path(__file__).with_name("nice_plan_b_shard11_worker_v01.py")
            if n in REUSED and prior.get("worker_sha256")==b.sha(old_worker):
                expected["worker_sha256"]=b.sha(old_worker)
            if b.digest(prior)!=b.digest(expected):raise RuntimeError("candidate identity changed (canonical comparison)")
            if n in REUSED:
                b.emit(n,"identity_migration",{"prior_sha256":b.digest(prior),"canonical_sha256":b.digest(expected),
                    "old_worker_sha256":prior["worker_sha256"],"current_worker_sha256":record["worker_sha256"],
                    "scientific_fields_unchanged":True,"timestamp":time.time()})
    else:b.atom(p/"candidate_identity.json",record)
    return ready
def sst_model(n,dev,probe=False):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from datasets import load_dataset
    from pathlib import Path
    from types import SimpleNamespace
    p=b.md(n);meta=b.read(p/"sst_checkpoint.json");path=Path(meta["path"])
    for f,h in meta["hashes"].items():
        if not (path/f).is_file() or b.sha(path/f)!=h:raise RuntimeError("SST checkpoint file differs")
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    # Binary checkpoints are permitted only through restricted weights-only deserialization.
    m,info=AutoModelForSequenceClassification.from_pretrained(str(path),local_files_only=True,
        trust_remote_code=False,use_safetensors=meta["safetensors"],weights_only=True,output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("unexpected_keys"):
        raise RuntimeError("SST checkpoint loading is not exact")
    if m.config.num_labels!=2 or m.config.model_type!=("electra" if n=="electra" else "deberta-v2"):
        raise RuntimeError("SST architecture or head mismatch")
    labels=[str(m.config.id2label[i]).lower() for i in (0,1)]
    if labels not in (["negative","positive"],["label_0","label_1"],["0","1"]):
        raise RuntimeError("unverified SST-2 label ordering")
    ds=load_dataset("nyu-mll/glue","sst2",split="validation")
    if len(ds)!=872 or list(ds.features["label"].names)!=["negative","positive"]:
        raise RuntimeError("SST-2 frozen dataset mismatch")
    manifest=[{"idx":int(i),"label":int(y),"sentence":t} for i,y,t in zip(ds["idx"],ds["label"],ds["sentence"])]
    mh=b.old.digest(manifest)
    reference=b.read(ORIGINAL/"models/bert/baseline.json")["manifest_sha256"]
    if mh!=reference:raise RuntimeError("SST-2 manifest differs from BERT")
    b.emit(n,"manifest",{"samples":manifest,"sha256":mh})
    m.eval()
    pt=b.Probe(m) if probe else b.Noise(m,dev)
    batches=[]
    for i in range(0,len(ds),64):
        d=ds[i:i+64];x=tok(d["sentence"],padding=True,truncation=True,max_length=128,return_tensors="pt")
        batches.append(({k:v.to(dev) for k,v in x.items()},torch.tensor(d["label"],device=dev)))
    def evaluate(full=False):
        c=t=0
        with torch.inference_mode():
            for x,y in batches:
                b.old.check();c+=int((m(**x).logits.argmax(1)==y).sum());t+=y.numel()
        return c/t
    # Verify CPU clean baseline before admission without changing labels or training.
    if probe:
        clean=evaluate()
        if clean<.8:raise RuntimeError("SST clean validation accuracy below floor")
        b.emit(n,"sst_preflight",{"accuracy":clean,"labels":labels,"manifest_sha256":mh,
            "revision":meta["revision"],"label_policy":"standard SST-2 0 negative 1 positive; no post-hoc reversal"})
    return SimpleNamespace(model=m,pert=pt,manifest=mh,eval=evaluate)
def prepare_sst(n,p):
    from huggingface_hub import HfApi,snapshot_download
    repo=b.REG[n]["checkpoint"]
    info=HfApi().model_info(repo,files_metadata=True,timeout=60)
    if not info.sha:raise RuntimeError("missing immutable revision")
    files={x.rfilename for x in info.siblings}
    safe="model.safetensors" in files
    weight="model.safetensors" if safe else "pytorch_model.bin"
    if weight not in files:raise RuntimeError("no supported weight file")
    path=Path(snapshot_download(repo,revision=info.sha,allow_patterns=[weight,"config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt","spm.model","sentencepiece.bpe.model","*.model"],max_workers=2))
    if not (path/weight).is_file():raise RuntimeError("missing weight")
    hashes={f.name:b.sha(f) for f in path.iterdir() if f.is_file() and f.name in files}
    b.atom(p/"sst_checkpoint.json",{"repo":repo,"revision":info.sha,"path":str(path),"safetensors":safe,"hashes":hashes})
    m=sst_model(n,__import__("torch").device("cpu"),True)
    b.atom(p/"ready.json",{"checkpoint":repo,"model_hash":m.pert.model_hash,
        "manifest_sha256":m.manifest,"revision":info.sha,"checkpoint_hash":b.digest(b.read(p/"sst_checkpoint.json"))})
def ssm_screen(n,p):
    import torch
    # No GPU perturbation until non-affine SSM coefficients have a reviewed policy.
    if n=="vmamba":
        import timm
        available=timm.list_models("*vmamba*",pretrained=True,include_tags=True)
        b.emit(n,"ssm_preflight",{"available":available,"state":"architecture_review",
            "reason":"requires exact pretrained ImageNet-1K VMamba and verified parameter policy"})
        return
    from huggingface_hub import HfApi,hf_hub_download
    from transformers import AutoConfig,AutoModelForCausalLM
    repo=b.REG[n]["checkpoint"];info=HfApi().model_info(repo,files_metadata=True,timeout=60)
    if not info.sha:raise RuntimeError("missing immutable revision")
    cfgpath=hf_hub_download(repo,"config.json",revision=info.sha)
    cfg=AutoConfig.from_pretrained(str(Path(cfgpath).parent),local_files_only=True,trust_remote_code=False)
    if cfg.model_type!="mamba2":raise RuntimeError("unexpected SSM architecture")
    # Meta device only: no unverified checkpoint execution, no large allocation.
    with torch.device("meta"):m=AutoModelForCausalLM.from_config(cfg,trust_remote_code=False)
    special=[{"name":k,"shape":list(v.shape)} for k,v in m.named_parameters()
        if k.rsplit(".",1)[-1] in ("A_log","D","dt_bias") or "ssm" in k.lower() and not k.endswith((".weight",".bias"))]
    b.emit(n,"ssm_preflight",{"repo":repo,"revision":info.sha,"config_sha256":b.sha(cfgpath),
        "model_type":cfg.model_type,"special_parameters":special,
        "state":"parameter_policy_review","note":"Converted checkpoint candidate; no perturbation until SSM coefficient semantics reviewed"})
def prepare(n):
    import torch
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    p,orig,old=configure(n)
    if n in ("repvit","convnextv2huge"):
        raise RuntimeError("must inherit existing candidate")
    if n in SSM:ssm_screen(n,p);return
    if n in SST:
        prepare_sst(n,p);write_identity(n,p,orig,old)
        b.emit(n,"prepare_final",{"state":"ready","model":n,"candidate_checkpoint":b.REG[n]["checkpoint"],"timestamp":time.time()});return
    if n=="deeplab":
        from torchvision.datasets import VOCSegmentation
        ds=VOCSegmentation(os.environ["VOC_ROOT"],year="2012",image_set="val",download=False)
        if len(ds)!=1449:raise RuntimeError("VOC val count mismatch")
    if n=="swinv2base":
        import timm
        cfg=timm.get_pretrained_cfg(b.REG[n]["checkpoint"])
        if cfg is None or cfg.num_classes!=1000:raise RuntimeError("verified 1000-class checkpoint required")
    if n=="mistral7b":
        for f in ("ready.json","checkpoint.json"):
            shutil.copyfile(ORIGINAL/"models"/n/f,p/f)
        d=b.read(p/"ready.json");ck=b.read(p/"checkpoint.json")
        if b.digest(ck)!=d["checkpoint_hash"]:raise RuntimeError("Mistral checkpoint metadata mismatch")
        for f,x in ck["files"].items():
            q=Path(d["path"])/f
            if not q.is_file() or q.stat().st_size!=x["bytes"] or b.sha(q)!=x["sha256"]:raise RuntimeError("Mistral checkpoint hash mismatch")
    else:
        if n in PINS:
            b.atom(p/(n+"_pin.json"),{"repo":b.REG[n]["checkpoint"],"revision":PINS[n]})
        b.prep(n)
    ready=write_identity(n,p,orig,old)
    if b.REG[n]["adapter"]=="llm":
        from transformers import AutoConfig,AutoTokenizer
        cfg=AutoConfig.from_pretrained(ready["path"],local_files_only=True,trust_remote_code=False)
        tok=AutoTokenizer.from_pretrained(ready["path"],local_files_only=True,trust_remote_code=False)
        if not tok("Deterministic tokenizer preflight.",add_special_tokens=False)["input_ids"]:
            raise RuntimeError("empty tokenizer")
        b.emit(n,"tokenizer_preflight",{"type":type(tok).__name__,"is_fast":bool(tok.is_fast),
            "model_type":cfg.model_type,"timestamp":time.time()})
    b.emit(n,"prepare_final",{"state":"ready","model":n,"candidate_checkpoint":b.REG[n]["checkpoint"],
        "policy":POLICIES.get(n,"original B1.2 mask"),"timestamp":time.time()})
def compute(n,gpu,a):
    p,orig,old=configure(n)
    ready=write_identity(n,p,orig,old)
    # Verify original Shard10 baseline metadata and every inherited trial in the engine's resume gate.
    # New candidate adapters also get exact full-state restoration and deterministic seed replay.
    original_build=b.build
    def checked_build(name,dev):
        if name in SST:
            d=b.read(b.md(name)/"ready.json")
            if b.digest(b.read(b.md(name)/"sst_checkpoint.json"))!=d["checkpoint_hash"]:raise RuntimeError("SST metadata mismatch")
            m=sst_model(name,dev)
            if m.pert.model_hash!=d["model_hash"] or m.manifest!=d["manifest_sha256"]:raise RuntimeError("SST CPU/GPU identity mismatch")
        else:m,d=original_build(name,dev)
        pt=m.pert;pt.restore()
        clean=b.model_digest(m.model)
        sw=b.seed(n,a,0,"w");sb=b.seed(n,a,0,"b")
        pt.apply(a/100,sw,sb);first=b.model_digest(m.model)
        pt.apply(a/100,b.seed(n,a,1,"w"),b.seed(n,a,1,"b"));second=b.model_digest(m.model)
        pt.apply(a/100,sw,sb);replay=b.model_digest(m.model)
        pt.restore()
        if clean!=b.model_digest(m.model) or first!=replay or first==clean or first==second:
            raise RuntimeError("restore/replay gate failed")
        b.emit(n,"admission",{"stage":"gpu_identity_and_restore_pass","model":n,
            "checkpoint":b.REG[n]["checkpoint"],"mask_sha256":pt.mask_hash,"model_hash":pt.model_hash,
            "manifest_sha256":m.manifest,"eligible_weights":pt.wcount,"eligible_biases":pt.bcount,
            "seed_replay_verified":True,"timestamp":time.time(),"formal_rows_added":0})
        return m,d
    b.build=checked_build
    if n in SSM:raise RuntimeError("SSM screening only; GPU computation prohibited")
    b.run(n,gpu,a)
    if len(b.all_rows(n,a))!=b.TRIALS:raise RuntimeError("incomplete candidate group")
    b.emit(n,"compute_final",{"model":n,"sigma":a,"rows":b.TRIALS,"timestamp":time.time(),"formal_rows_added":0})
def fp32_diagnostic(n,gpu):
    # Separate diagnostic: native FP32 checkpoint, same noise law and frozen sample set.
    # Never create or alter B1.2 trial rows.
    import torch
    p,orig,old=configure(n)
    if n!="repvit":raise RuntimeError("diagnostic allowlist")
    from torch.utils.data import DataLoader,Subset
    from collections import Counter
    dev=b.old.init_torch(gpu);b.offline()
    m=b.setup_legacy(n,torch.device("cpu"),True)
    ready=b.read(p/"ready.json")
    if m.pert.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:raise RuntimeError("diagnostic source mismatch")
    # CPU adapter calls half() after Probe. Reload fresh native weights instead of casting them back.
    import timm
    model=timm.create_model(b.REG[n]["checkpoint"],pretrained=True).eval().to(dev,dtype=torch.float32)
    if b.model_digest(model)!=ready["model_hash"]:raise RuntimeError("FP32 native state differs")
    pt=b.Noise(model,dev)
    base=b.read(p/"baseline.json")
    if pt.mask_hash!=base["mask_sha256"]:raise RuntimeError("diagnostic mask differs")
    batches=[]
    for x,y in DataLoader(Subset(m.ds,m.idx),batch_size=128,shuffle=False,num_workers=4,pin_memory=True):
        batches.append((x.to(dev),y.to(dev)))
    hook=model.register_forward_hook(b.finite_hook)
    def evaluate():
        total=correct=0
        with torch.inference_mode():
            for x,y in batches:
                b.old.check();correct+=int((model(x).argmax(1)==y).sum());total+=y.numel()
        return correct/total
    pt.restore();clean=evaluate()
    if clean<=.45:raise RuntimeError("FP32 diagnostic baseline invalid")
    rows=b.all_rows(n,10)
    # Balanced deterministic sample of finite and nonfinite FP16 trials.
    good=[r for r in rows if r["status"]=="ok"][:10]
    bad=[r for r in rows if r["status"]!="ok"][:10]
    result=[]
    for r in good+bad:
        pt.apply(.1,r["seed_weight"],r["seed_bias"])
        try:score=evaluate();status="ok"
        except b.NumericFailure:score=0.;status="numeric_failure"
        result.append({"trial_id":r["trial_id"],"fp16_status":r["status"],"fp16_retention":r["retention"],
            "fp32_status":status,"fp32_retention":score/clean})
    pt.restore()
    if evaluate()!=clean:raise RuntimeError("FP32 restored baseline mismatch")
    hook.remove()
    b.emit(n,"fp32_diagnostic",{"model":n,"protocol":"separate paired FP32 diagnostic; not a formal B1.2 trial",
        "baseline":clean,"n":len(result),"rows":result,"status_counts":dict(Counter(r["fp32_status"] for r in result)),
        "timestamp":time.time()})
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        record={"spec":b.SPEC,"worker":"x","checkpoint":"y"};prior=json.loads(json.dumps(record))
        assert prior!=record and b.digest(prior)==b.digest(record)
        prior["checkpoint"]="z";assert b.digest(prior)!=b.digest(record)
        print("SHARD12_IDENTITY_SELF_TEST_PASS",flush=True);raise SystemExit(0)
    mode,n=sys.argv[1:3]
    try:
        if mode=="prepare":prepare(n)
        elif mode=="compute":compute(n,int(sys.argv[3]),int(sys.argv[4]))
        elif mode=="fp32":fp32_diagnostic(n,int(sys.argv[3]))
        else:raise RuntimeError("unknown mode")
    except Exception as e:
        # Do not include credential-bearing download exceptions in published diagnostics.
        b.emit(n,mode+"_error",{"model":n,"error_type":type(e).__name__,
            "traceback_locations":[{"file":Path(f.filename).name,"line":f.lineno,"function":f.name} for f in traceback.extract_tb(e.__traceback__)],
            "timestamp":time.time()})
        raise SystemExit(1)
