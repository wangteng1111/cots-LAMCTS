"""One isolated process per B1.2 preparation or GPU group. No formal writes."""
import os,sys,time,json,re,traceback,importlib.metadata as md
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as ex
import nice_plan_b_shard20_retry_worker_v01 as old
import nice_plan_b_repair_shard24_worker_v01 as cache
import nice_plan_b_readyfirst_shard19_worker_v01 as t5
import nice_et_campaign_extra_v01 as extra

ASR=("whispermedium","whisperlarge")
MASK=("levit","ast","mask2former")
LM=("llama32_1b","llama32_3b","gemma2_2b","gemma3_4b","llama31_8b","gemma2_9b","gemma3_12b")
TARGET={30:("levit","ast","mask2former","modernbert","wav2vec2","t5","siglip2")+ASR,31:LM}
IDS={i:"nice-error-tolerance-plan-b-20261225-v12-adaptive-shard%d"%i for i in TARGET}
IS_PARALLEL=b.JOB.name==IDS[30]+"r1p"
import nice_et_followup as follow
FOLLOW=follow.index(b.JOB.name)
IS_R1=bool(FOLLOW) or IS_PARALLEL or b.JOB.name==IDS[30]+"r1"
SHARD=30 if IS_R1 else next(i for i,s in IDS.items() if s==b.JOB.name)
if IS_R1:TARGET[30]=tuple(n for n in TARGET[30] if n not in ASR)
PREV=b.JOB.parent/(IDS[30] if IS_R1 else IDS[30]+"r1" if SHARD==31 else "nice-error-tolerance-plan-b-20261224-v12-adaptive-shard29")
def versions():
    return {k:md.version(k) for k in ("torch","transformers","tokenizers","huggingface_hub","timm")}
def special(n,key,module,shape):
    cls=type(module).__name__
    if n=="ast":
        return cls=="ASTEmbeddings" and key=="audio_spectrogram_transformer.embeddings.distillation_token" and shape==(1,1,768)
    if n=="mask2former":
        return cls=="Mask2FormerPixelDecoder" and key=="model.pixel_level_module.decoder.level_embed" and shape==(3,256)
    if n!="levit" or not key.endswith(".attention_biases") or not hasattr(module,"attention_bias_idxs"):return False
    if cls=="AttentionDownsample":
        return {"stages.1.downsample.attn_downsample.attention_biases":(8,196),
                "stages.2.downsample.attn_downsample.attention_biases":(16,49)}.get(key)==shape
    return cls in ("Attention","AttentionSubsample") and len(shape)==2
def masks(n):
    base=b.masks
    def audit(model):
        entries,aliases,excluded,unknown=base(model)
        params=dict(model.named_parameters())
        fixed={k:list(params[k].shape) for k in unknown if k in params and special(n,k,model.get_submodule(k.rpartition(".")[0]),tuple(params[k].shape))}
        for item in excluded:
            if item["name"] in fixed:item["reason"]="fixed_auxiliary_"+n
        rest=[k for k in unknown if k not in fixed]
        if fixed or rest:b.emit(n,"mask_inventory",{"fixed":fixed,"unmapped":rest,"eligible":len(entries)})
        return entries,aliases,excluded,rest
    b.masks=audit

def tokenizer(n,p,meta,preparing):
    import transformers as tr
    from tokenizers import Tokenizer
    base=Path(meta["path"])
    root=base
    if n=="t5" and not any((base/f).is_file() for f in ("spiece.model","tokenizer.json")):
        # Keep a separate pinned base-tokenizer identity; never mix its weights with the tuned copy.
        if preparing and IS_R1:
            import nice_et_cache30r1 as local_cache
            local_cache.sentencepiece(sys.modules[__name__],p,meta)
        elif preparing:
            from huggingface_hub import snapshot_download,HfApi
            repo="google/flan-t5-base"
            cfg=b.read(base/"config.json")
            if cfg.get("model_type")!="t5" or cfg.get("vocab_size")!=32128 or meta["repo"]!="tanganke/flan-t5-base_glue-sst2":raise RuntimeError("unverified T5 family")
            rev=HfApi().model_info(repo,timeout=45).sha
            root=Path(snapshot_download(repo,revision=rev,allow_patterns=["tokenizer.json","tokenizer_config.json","special_tokens_map.json","spiece.model","config.json"],max_workers=1))
            source=b.read(root/"config.json")
            if any(cfg.get(k)!=source.get(k) for k in ("vocab_size","pad_token_id","eos_token_id","decoder_start_token_id","d_model","num_layers")):raise RuntimeError("T5 special IDs or topology differ")
            files={f.name:b.sha(f) for f in root.iterdir() if f.name in ("tokenizer.json","tokenizer_config.json","special_tokens_map.json","spiece.model","config.json")}
            if "spiece.model" not in files:raise RuntimeError("missing SentencePiece")
            b.atom(p/"tokenizer_source.json",dict(repo=repo,path=str(root),revision=rev,files=files))
        info=b.read(p/"tokenizer_source.json");root=Path(info["path"])
        if any(b.sha(root/k)!=h for k,h in info["files"].items()):raise RuntimeError("T5 tokenizer drift")
        b.emit(n,"tokenizer_source",info)
    if n=="t5":
        if IS_R1 and root!=base:
            import nice_et_cache30r1 as local_cache
            if info["files"]!={"spiece.model":local_cache.SPM}:raise RuntimeError("unexpected vocabulary")
            tok=tr.T5Tokenizer(vocab_file=str(root/"spiece.model"),legacy=True,extra_ids=100)
            if len(tok)!=32100 or tok.unk_token_id!=2 or tok.convert_tokens_to_ids("<extra_id_0>")!=32099:
                raise RuntimeError("invalid T5 vocabulary")
        else:tok=tr.AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        if (tok.pad_token_id,tok.eos_token_id)!=(0,1):raise RuntimeError("T5 special token mismatch")
    else:
        raw=Tokenizer.from_file(str(base/"tokenizer.json"))
        try:tok=tr.AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
        except ValueError:
            config=b.read(base/"tokenizer_config.json")
            kw={k:v for k,v in config.items() if k.endswith("_token") and isinstance(v,str)}
            ids=b.read(base/"config.json")
            for key in ("pad","bos","eos","cls","sep","unk","mask"):
                idx=ids.get(key+"_token_id")
                if isinstance(idx,int) and raw.id_to_token(idx):kw.setdefault(key+"_token",raw.id_to_token(idx))
            tok=tr.PreTrainedTokenizerFast(tokenizer_file=str(base/"tokenizer.json"),**kw)
        if tok.pad_token_id is None or tok.pad_token_id!=b.read(base/"config.json").get("pad_token_id"):raise RuntimeError("ModernBERT padding mismatch")
        if any(tok(x)["input_ids"]!=raw.encode(x).ids for x in ("A good film.","terrible","")):raise RuntimeError("tokenizer encoding mismatch")
    from datasets import load_dataset
    texts=list(load_dataset("nyu-mll/glue","sst2",split="validation")["sentence"])
    if len(texts)!=872:raise RuntimeError("SST count mismatch")
    ids=tok(texts,truncation=True,max_length=128)["input_ids"]
    token_hash=b.digest(ids)
    if preparing:b.atom(p/"token_audit.json",{"digest":token_hash,"count":len(ids)})
    if b.read(p/"token_audit.json")["digest"]!=token_hash:raise RuntimeError("SST tokenizer drift")
    original=tr.AutoTokenizer.from_pretrained
    def local(path,*args,**kwargs):
        if Path(path)==base:return tok
        return original(path,*args,**kwargs)
    tr.AutoTokenizer.from_pretrained=staticmethod(local)

def audit_load(n,cls,meta):
    import torch
    from safetensors import safe_open
    path=Path(meta["path"])
    if any(b.sha(path/k)!=h for k,h in meta["files"].items()):raise RuntimeError("cached file mismatch")
    if n=="siglip2":
        from transformers import AutoConfig
        with torch.device("meta"):expected=cls(AutoConfig.from_pretrained(path,local_files_only=True)).state_dict()
        actual={}
        for file in meta["files"]:
            if file.endswith(".safetensors"):
                with safe_open(str(path/file),framework="pt") as fh:
                    for k in fh.keys():actual[k]=tuple(fh.get_slice(k).get_shape())
        diff={"missing":sorted(expected.keys()-actual.keys()),"extra":sorted(actual.keys()-expected.keys()),"shapes":[k for k in expected.keys()&actual.keys() if tuple(expected[k].shape)!=actual[k]]}
        b.emit(n,"checkpoint_diff",diff)
        if not any(diff.values()):
            # No conversion needed: bypass version-specific key rewriting only for exact states.
            from safetensors.torch import load_file
            model=cls(AutoConfig.from_pretrained(path,local_files_only=True))
            state={}
            for f in meta["files"]:
                if f.endswith(".safetensors"):state.update(load_file(str(path/f)))
            model.load_state_dict(state,strict=True)
            return model.eval()
    model,info=cls.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,use_safetensors=True,output_loading_info=True)
    missing=set(info.get("missing_keys",[]))
    if info.get("unexpected_keys") or info.get("mismatched_keys") or info.get("error_msgs"):raise RuntimeError("checkpoint keys differ")
    model.eval()
    if not missing:return model
    if n!="wav2vec2" or missing!={"wav2vec2.masked_spec_embed"}:raise RuntimeError("missing model parameters")
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    _,audio=extra.audio_manifest(False)
    if len(audio)!=100:raise RuntimeError("audio count mismatch")
    param=model.wav2vec2.masked_spec_embed
    with torch.inference_mode():
        for i in range(0,len(audio),8):
            x=proc(audio[i:i+8],sampling_rate=16000,padding="longest",return_attention_mask=True,return_tensors="pt")
            param.zero_();zero=model(**x).logits
            param.fill_(1)
            if not torch.equal(zero,model(**x).logits):raise RuntimeError("masked spec embedding active")
        param.zero_()
    b.emit(n,"inactive_parameter",{"key":"wav2vec2.masked_spec_embed","identical_logits":100})
    return model

def batches_for(dataset,batch_size):
    from torch.utils.data import DataLoader
    return DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=True)

class SerialVision(b.old.Vision):
    """Only the local ImageNet adapter changes. torch and timm retain their classes."""
    def eval(self,full=False):
        import torch
        from torch.utils.data import Subset
        if not full and self.cache is not None:
            return super().eval(full=False)
        dataset=self.ds if full else Subset(self.ds,self.idx)
        total=correct=0
        cached=[]
        with torch.inference_mode():
            for x,y in batches_for(dataset,self.batch):
                b.old.check()
                x=x.to(self.dev,dtype=torch.float16,non_blocking=True)
                y=y.to(self.dev,non_blocking=True)
                if not full:cached.append((x,y))
                pred=self.model(x).argmax(1)
                correct+=int((pred==y).sum())
                total+=y.numel()
        if total!=(50000 if full else 5000):raise RuntimeError("validation cohort length mismatch")
        if not full:self.cache=cached
        return correct/total


def check_restore(m,n,a):
    pt=m.pert
    pt.restore();clean=b.model_digest(m.model)
    def trial(i):
        pt.apply(a/100,b.seed(n,a,i,"w"),b.seed(n,a,i,"b"))
        return b.model_digest(m.model)
    one=trial(0);two=trial(1);again=trial(0);pt.restore()
    if one==two or one==clean or one!=again or clean!=b.model_digest(m.model):raise RuntimeError("seed replay or restoration failed")

def custom(n,p,prep,gpu,a):
    import torch
    orig=ex.identity()
    repo=old.CHECKPOINTS.get(n,b.REG[n]["checkpoint"])
    b.REG[n]=dict(b.REG[n],checkpoint=repo,adapter="llm" if n in LM else "candidate_sst" if n=="modernbert" else "candidate_audio" if n=="wav2vec2" else "candidate_siglip")
    if n=="modernbert":b.REG[n].update(adapter="legacy_bert",cohort="GLUE SST-2 validation",metric="accuracy")
    if n=="wav2vec2":b.REG[n].update(cohort="LibriSpeech clean test frozen 100",metric="max(0,1-WER)")
    if n=="siglip2":b.REG[n].update(cohort="ImageNet-1K val",metric="zero-shot top1")
    b.STORE=ex.CANDIDATE
    if n in extra.EXTRA:extra.checked_model=lambda cls,meta:audit_load(n,cls,meta)
    if prep:
        meta=cache.snapshot(repo,old.PINS.get(n),bin_ok=n=="modernbert")
        if n in LM:
            from transformers import AutoTokenizer,AutoConfig
            path=Path(meta["path"])
            cfg=AutoConfig.from_pretrained(path,trust_remote_code=False,local_files_only=True)
            if cfg.model_type not in {"llama","gemma2","gemma3","gemma3_text"}:raise RuntimeError("unexpected language model class")
            tok=AutoTokenizer.from_pretrained(path,trust_remote_code=False,local_files_only=True)
            sample=tok("Deterministic tokenizer preflight.",add_special_tokens=False)["input_ids"]
            if not sample:raise RuntimeError("empty tokenizer output")
            ck=dict(meta,files={k:dict(bytes=(path/k).stat().st_size,sha256=v) for k,v in meta["files"].items()})
            b.atom(p/"checkpoint.json",ck)
            b.atom(p/"ready.json",dict(path=str(path),checkpoint=repo,revision=meta["revision"],checkpoint_hash=b.digest(ck),tokenizer_digest=b.digest(sample)))
            b.emit(n,"access_check",dict(repo=repo,revision=meta["revision"],verified=True,model_type=cfg.model_type))
        elif n=="modernbert":
            obj=dict(repo=repo,revision=meta["revision"],path=meta["path"],hashes=meta["files"],safetensors="model.safetensors" in meta["files"])
            b.atom(p/"sst_checkpoint.json",obj)
            tokenizer(n,p,meta,True)
            m=old.sst_model(n,torch.device("cpu"),True)
            b.atom(p/"ready.json",dict(checkpoint=repo,revision=meta["revision"],checkpoint_hash=b.digest(obj),manifest_sha256=m.manifest,model_hash=m.pert.model_hash))
        else:
            extra.safe_snapshot=lambda repo:meta
            extra.prepare(n,p,repo)
    ready=b.read(p/"ready.json")
    policy="text causal LM; frozen common WikiText; affine and bias only" if n in LM else old.POLICIES[n]
    identity=dict(model=n,candidate_checkpoint=repo,original_identity=orig,source_ready_sha256=b.sha(p/"ready.json"),spec=b.SPEC,worker_sha256=b.sha(__file__),parameter_policy=policy,promotion="none")
    if prep:
        b.atom(p/"candidate_identity.json",identity)
        return
    if FOLLOW:
        identity["worker_sha256"]=b.read(p/"repair_runtime.json")["worker_sha256"]
    if b.digest(b.read(p/"candidate_identity.json"))!=b.digest(identity):raise RuntimeError("candidate identity drift")
    original=b.build
    def build(name,dev):
        if n in LM:
            import transformers as tr
            fn=tr.AutoModelForCausalLM.from_pretrained
            def verified(*args,**kw):
                model,info=fn(*args,**kw)
                bad=[k for k in info.get("unexpected_keys",[]) if not (n.startswith("gemma3_") and k.startswith(("vision_tower.","multi_modal_projector.","model.vision_tower.","model.multi_modal_projector.")))]
                if bad or info.get("error_msgs"):raise RuntimeError("unaccounted text keys")
                if info.get("unexpected_keys"):b.emit(n,"text_only",{"excluded_keys":sorted(info["unexpected_keys"])})
                return model,info
            tr.AutoModelForCausalLM.from_pretrained=staticmethod(verified)
            m,_=original(n,dev)
        elif n=="modernbert":
            meta=b.read(p/"sst_checkpoint.json")
            if b.digest(meta)!=ready["checkpoint_hash"]:raise RuntimeError("SST weights changed")
            tokenizer(n,p,meta,False)
            m=old.sst_model(n,dev)
            if m.pert.model_hash!=ready["model_hash"] or m.manifest!=ready["manifest_sha256"]:raise RuntimeError("SST identity mismatch")
        else:m,_=extra.build(n,dev,p)
        check_restore(m,n,a)
        b.emit(n,"admission",dict(sigma=a,seed_replay_verified=True,model_hash=m.pert.model_hash,manifest=m.manifest,mask=m.pert.mask_hash))
        return m,ready
    b.build=build
    b.run(n,gpu,a)

def execute(mode,n,gpu=None,a=None):
    if FOLLOW:
        if n not in follow.GROUPS[FOLLOW]:raise ValueError("outside followup assignment")
        if n=="whispermedium":
            if mode!="compute" or a!=50 or gpu!=0:raise ValueError("invalid ASR assignment")
            import nice_et_asr30 as asr
            return asr.compute(n,gpu,a)
        if n=="wav2vec2":
            import nice_et_wav30r1 as wav
            import nice_et_adapters30r1 as adapters
            adapters._ctc_conv=wav.materialize
            old.POLICIES[n]+="; exact positional kernel parameter registration sha256="+b.sha(wav.__file__)
    if n not in TARGET[SHARD] or mode not in ("prepare","compute"):raise ValueError("outside assignment")
    prep=mode=="prepare"
    if not prep and (gpu not in (0,1) or a not in (b.LEVELS if FOLLOW in (33,34) else ex.BASE)):raise ValueError("invalid device or level")
    if any((ex.ORIGINAL/"models"/n).glob("s*_b*.jsonl")):raise RuntimeError("formal ledger collision")
    p=ex.CANDIDATE/"models"/n
    if n in ASR:
        import nice_et_asr30 as asr
        if prep:raise ValueError("already prepared")
        return asr.compute(n,gpu,a)
    cache.ACTIVE=n
    env={"versions":versions(),"worker_sha256":b.sha(__file__)}
    if IS_R1:
        import nice_et_cache30r1 as resolver
        import nice_et_adapters30r1 as adapters
        env.update(resolver.install(n,sys.modules[__name__]))
        adapters.install(n,sys.modules[__name__])
        env["adapters"]=b.sha(adapters.__file__)
    if prep:
        import torch
        if torch.cuda.is_available():raise RuntimeError("CPU only")
        torch.set_num_threads(2)
        if p.exists():raise RuntimeError("existing prep directory")
        p.mkdir(parents=True)
    else:
        for f in ("tokenizer_source.json","token_audit.json","download_pin.json"):
            if (p/f).exists():env[f]=b.sha(p/f)
        if FOLLOW:follow.verify_runtime(b,p,env,n)
        elif b.read(p/"repair_runtime.json")!=env:raise RuntimeError("runtime changed")
    if n in MASK:
        masks(n)
        if n=="levit":b.old.Vision=SerialVision
        if n=="mask2former":
            import nice_et_shard25_datasets_v01 as data
            def mask_cohort(name,path,model):
                if model.config.num_labels!=150:raise RuntimeError("ADE checkpoint class mismatch")
                return data.mask_cohort()
            ex.make_cohort=mask_cohort
        extra.safe_snapshot=lambda repo:cache.snapshot(repo)
        if prep:
            ex.prepare(n)
            inv=b.read(b.ART/(n+"_mask_inventory.json"))
            if inv["unmapped"] or not inv["fixed"]:raise RuntimeError("incomplete mask review")
            f=p/"candidate_identity.json";rec=b.read(f)
            rec.update(parameter_policy="B1.2 with explicitly fixed auxiliary embeddings or position biases",auxiliary_fixed=inv["fixed"],repair_worker_sha256=b.sha(__file__))
            b.atom(f,rec)
        else:ex.compute(n,gpu,a)
    elif n=="t5":
        def snap(name):
            meta=cache.snapshot(t5.CHECKPOINTS[n],"62a43ddcbedb1ce131eff675cb2c619af41bf8b9")
            tokenizer(n,p,meta,True)
            return meta
        t5.snapshot=snap
        if prep:t5.prepare(n)
        else:
            tokenizer(n,p,b.read(p/"readyfirst_checkpoint.json"),False)
            t5.compute(n,gpu,a)
    else:custom(n,p,prep,gpu,a)
    if prep:
        for f in ("tokenizer_source.json","token_audit.json","download_pin.json"):
            if (p/f).exists():env[f]=b.sha(p/f)
        b.atom(p/"repair_runtime.json",env)
        b.emit(n,"prepare_final",dict(state="ready",checkpoint=b.read(p/"ready.json")["checkpoint"],timestamp=time.time()))

if __name__=="__main__":
    mode,n=sys.argv[1:3]
    try:
        execute(mode,n,*map(int,sys.argv[3:]))
    except Exception as exc:
        frames=[dict(file=Path(x.filename).name,line=x.lineno,function=x.name) for x in traceback.extract_tb(exc.__traceback__)[-15:]]
        err=dict(model=n,error_type=type(exc).__name__,http_status=getattr(getattr(exc,"response",None),"status_code",None),timestamp=time.time(),traceback_locations=frames)
        if type(exc) in (RuntimeError,ValueError,TypeError,KeyError,AttributeError):
            msg=re.sub(r'https?://\S+|hf_[A-Za-z0-9_-]+','[redacted]',str(exc))
            if not re.search(r'(?i)authorization|bearer|password|token=',msg):err["message"]=msg[:480]
        b.emit(n,mode+"_error",err)
        raise SystemExit(1)
