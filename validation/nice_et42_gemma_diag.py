"""Paired Gemma diagnostics on the admitted B1.2 targets. No ledger writes."""
from collections import Counter
import fcntl
import gc
import hashlib
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et42_gemma as core
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20270102-v12-repair-gemmadiag-"
RAW = "cc65dfb82ed5804b5f788f5c13f57dd83258d84b5d24155ce02e9ac97538e3e8"
IDS = "f4b26d9ca2817e7d4a3c0decb2906663f4cd5cb9b5785655e2307d0856e3e5c8"
STATE = "c668184118ec73aa0aca6f1e71552cd5e7d5ba2c105efbab6807fbcfe3619836"
R1_NLL = 43683.78951263428
MODES = ("fp16", "bf16", "fp32")


def sequence(window, bos=None):
    require(1 < len(window) <= 512, "window length")
    if bos is None:
        return window, window[1:], 0
    # Last target is predicted by its predecessor, so we can drop that input.
    return [bos]+window[:-1], window[1:], 1


def summary(values, first):
    count = sum(row["n"] for row in values)
    require(count == 7927 and len(values) == 16 and len(first) in (0,16),
            "paired target count")
    total = math.fsum(row["nll_sum"] for row in values)
    require(math.isfinite(total) and all(math.isfinite(x) for x in first),"nonfinite loss")
    result = dict(scored_tokens=count, nll_sum=total, perplexity=math.exp(total/count),
                  windows=values)
    if first:
        result["first_token_count"] = len(first)
        result["first_token_nll_sum"] = math.fsum(first)
        result["perplexity_including_first"] = math.exp((total+math.fsum(first))/(count+len(first)))
    return result


def score(net, ids, dev, b, bos=None):
    import torch
    import torch.nn.functional as F
    rows, first = [], []
    with torch.inference_mode():
        for pos in range(0,len(ids),512):
            b.old.check()
            raw, targets, shift = sequence(ids[pos:pos+512], bos)
            x = torch.tensor([raw],device=dev)
            labels = torch.tensor(targets,device=dev)
            logits = net(input_ids=x,use_cache=False).logits[0]
            require(logits.shape[0] == len(raw) and torch.isfinite(logits).all().item(),
                    "nonfinite output or wrong length")
            if shift:
                first.append(float(F.cross_entropy(logits[:1].float(),
                             torch.tensor([ids[pos]],device=dev),reduction="sum")))
            y = logits[shift:shift+len(targets)]
            nll = 0.
            for j in range(0,len(targets),64):
                nll += float(F.cross_entropy(y[j:j+64].float(),labels[j:j+64],reduction="sum"))
            rows.append(dict(offset=pos,n=len(targets),nll_sum=nll))
            del y,logits
    return summary(rows, first)


def corpus(folder,b,tr):
    from datasets import load_from_disk
    frozen = b.A31/"benchmark-cache"
    ref = b.read(frozen/"reference_path.json")
    text = "\n\n".join(load_from_disk(str(frozen/"wikitext_frozen"))["text"])
    qt = tr.AutoTokenizer.from_pretrained(ref["path"],local_files_only=True,trust_remote_code=False)
    reference = qt(text,add_special_tokens=False,return_offsets_mapping=True)
    require(b.old.digest(reference["input_ids"][:8192]) == b.large.QWEN_HASH, "frozen reference")
    common = text[:reference["offset_mapping"][8191][1]]
    tok = tr.AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    ids = tok(common,add_special_tokens=False)["input_ids"]
    require(hashlib.sha256(common.encode()).hexdigest()==RAW and len(ids)==7943
            and b.old.digest(ids)==IDS and type(tok.bos_token_id) is int,"tokenizer drift")
    return ids,tok.bos_token_id


def trial(folder,mode,backend,ids,bos,dev,b,tr):
    import torch
    dtype = dict(fp16=torch.float16,bf16=torch.bfloat16,fp32=torch.float32)[mode]
    opts = {} if backend=="default" else {"attn_implementation":backend}
    # Every run reloads native CPU weights. Never widen a previous test's model.
    net,detail = tr.AutoModelForCausalLM.from_pretrained(folder, dtype="auto",local_files_only=True,
             trust_remote_code=False,use_safetensors=True,output_loading_info=True,**opts)
    require(not any(detail.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
            and type(net).__name__=="Gemma2ForCausalLM" and net.config.bos_token_id==bos,
            "Gemma load mismatch")
    native = Counter(str(p.dtype) for p in net.parameters())
    require(b.model_digest(net)==STATE,"native state changed")
    actual = net.config._attn_implementation
    require(backend=="default" or actual==backend, "backend fallback")
    net.to(device=dev,dtype=dtype).eval()
    net.tie_weights()
    require(net.get_input_embeddings().weight is net.get_output_embeddings().weight
            and all(p.dtype==dtype and p.device==dev for p in net.parameters()), "dtype/alias drift")
    result=dict(native_parameter_tensor_counts=dict(native), run_dtype=str(dtype), backend=actual,
                attention_softcap=getattr(net.config,"attn_logit_softcapping",None))
    result["plain"]=score(net,ids,dev,b)
    result["bos"]=score(net,ids,dev,b,bos)
    result["peak_bytes"]=torch.cuda.max_memory_allocated(dev)
    return result


def worker(out):
    import nice_plan_b_v12 as b
    b.offline()
    w = prep.configure()
    meta = core.snapshot(w)
    import torch
    import transformers as tr
    from safetensors import safe_open
    folder=meta["path"]
    source=Counter()
    for k in meta["files"]:
        if k.endswith(".safetensors"):
            with safe_open(str(Path(folder)/k),framework="pt",device="cpu") as f:
                source.update(f.get_slice(name).get_dtype() for name in f.keys())
    require(sum(source.values()) == 288, "on-disk tensor count")
    ids,bos=corpus(folder,b,tr)
    out.update(model_state_sha256=STATE, handoff_sha256=core.PIN, revision=core.REV,
               manifest_sha256=IDS, text_sha256=RAW, raw_tensor_dtype_counts=dict(source),
               targets_sha256=b.old.digest([x for i,x in enumerate(ids) if i%512]),
               bos_id=bos,window=512,tokens=len(ids),common_targets=7927,
               torch=str(torch.__version__),transformers=tr.__version__,results={})
    dev=b.old.init_torch(0)
    free,total=torch.cuda.mem_get_info(dev)
    require(free>18*core.GIB and total-free<3*core.GIB,"busy GPU")
    b.smoke(dev)
    for mode in MODES:
        for backend in ("default", "alternate"):
            if backend=="alternate":
                actual=out["results"][mode+"_default"].get("backend")
                backend="sdpa" if actual=="eager" else "eager"
            key=mode+"_"+backend
            b.emit("gemmadiag","status",dict(out,phase=key,timestamp=time.time(),job_id=b.JOB.name))
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                out["results"][key]=trial(folder,mode,backend,ids,bos,dev,b,tr)
            except Exception as exc:
                out["results"][key]=dict(error=prep.diagnostics(exc))
            finally:
                gc.collect()
                torch.cuda.empty_cache()
    require(all("bos" in out["results"][m+"_default"] for m in MODES),"precision pass incomplete")
    before=out["results"]["fp16_default"]["plain"]["nll_sum"]
    out.update(r1_nll_difference=before-R1_NLL, fp16_r1_reproduced=before==R1_NLL,
               alternate_complete=all("bos" in v for v in out["results"].values()))
    require(before==R1_NLL,"R1 mismatch")
    out["state"]="verified"


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["args"]==["validation/nice_et42_gemma_diag.py"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py","bad Gemma diagnostic request")
    if sys.argv[1:]==["--child",core.MODEL]:
        out=dict(state="pending",formal_rows_added=0,new_candidate_rows=0)
        try:
            worker(out)
        except Exception as exc:
            out.update(state="blocked",error=prep.diagnostics(exc))
        b.emit(core.MODEL,"stage",out)
        return
    require(len(sys.argv)==1,"bad arguments")
    doc=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],passed=False,
             model=core.MODEL,scope="diagnostic_only",formal_rows_added=0,new_candidate_rows=0)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require(core.MODEL in prep.gate(job.parent)["outstanding"],"scope mismatch")
            for k in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN","HF_TOKEN_PATH"):
                os.environ.pop(k,None)
            os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1")
            stage=prep.run_child(Path(__file__),core.MODEL,tmp,1350,False)
            doc["stage"]=stage
            doc["passed"]=stage["state"]=="verified" and stage["fp16_r1_reproduced"]
    except Exception as exc:
        doc["error"]=prep.diagnostics(exc)
    finally:
        doc.update(timestamp=time.time())
        b.atom(art/"gemmadiag_status.json",dict(doc,phase="finished"))
        b.atom(art/"gemmadiag_report.json",doc)
    return int(not doc["passed"])


if __name__=="__main__":
    raise SystemExit(main())
