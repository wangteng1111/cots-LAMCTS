"""Verify text-only compatibility against the two real Qwen indexes before weight transfer."""
import fcntl
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_snapshot as snaps
from nice_et40_audit import require

INDEX_JOB=audit.PREFIX+"index-r1"
INDEX_SHA="cec154ae249aca4c68f259dbe88f9569822b6bea5369ec41399a89390ee0f486"


def index_evidence(root):
    return prep.completed(root,INDEX_JOB,"index_report.json",INDEX_SHA)["stages"]


def text_map(weight_map):
    text, visual, extra = {}, [], []
    for k in weight_map:
        if k.startswith(("model.visual.", "visual.", "vision_tower.", "model.vision_tower.")):
            visual.append(k)
        elif k.startswith(("mtp.", "model.mtp.")):
            extra.append(k)
        else:
            name=re.sub(r"^model\.language_model\.", "model.", k)
            require(name not in text, "overlapping checkpoint keys")
            text[name]=k
    return text,visual,extra


def check_layout(n, result):
    import torch
    import transformers as tr
    w=prep.configure()
    w.b.offline()
    b=w.b
    repo,rev,receipts=snaps._identity(w,n)
    evidence=index_evidence(b.JOB.parent)[n]
    require(evidence["revision"]==rev and evidence["state"]=="index_verified","revision drift")
    repo_dir="models--"+repo.replace("/","--")
    index=b.JOB.parent/INDEX_JOB/"index-cache"/repo_dir/"snapshots"/rev/snaps.INDEX
    require(b.sha(index)==evidence["index_sha256"],"index drift")
    raw=index.read_bytes()
    require(snaps._shards(raw)==evidence["filenames"], "shard list drift")
    keys=json.loads(raw,object_pairs_hook=snaps._unique)["weight_map"]
    text,visual,extra=text_map(keys)
    root=w.cache.repo_cache(repo)
    candidates=[base/"snapshots"/rev/"config.json" for base in snaps._roots(w,repo)]
    config=next((p for p in candidates if p.is_file() and b.sha(p)==receipts[0]["config_sha256"]),None)
    result.update(revision=rev,transformers=tr.__version__,checkpoint=repo,torch=str(torch.__version__),
                  visual_count=len(visual),text_count=len(text),auxiliary_count=len(extra),
                  reserve_ok=shutil.disk_usage(root.parent).free>evidence["bytes"]+10*1024**3,
                  config_verified=config is not None)
    require(config is not None,"no verified config")
    cfg=b.read(config)["text_config"]
    result["text_type"]=cfg["model_type"]
    linear=[i for i,kind in enumerate(cfg["layer_types"]) if kind=="linear_attention"]
    require(len(linear)==24,"unexpected linear attention count")
    pairs={}
    for leaf in ("dt_bias","A_log"):
        pairs[leaf]=sorted(int(m[1]) for k in text
                           if (m:=re.fullmatch(r"model\.layers\.(\d+)\.linear_attn\."+leaf,k)))
    result.update(linear_layers=linear,recurrence=pairs,layout_match=all(ix==linear for ix in pairs.values()),
                  tie_expected=cfg.get("tie_word_embeddings",False),separate_lm_head="lm_head.weight" in text)
    require(result["layout_match"], "linear attention keys differ")
    full=tr.AutoConfig.from_pretrained(str(config.parent),local_files_only=True,trust_remote_code=False)
    c=full.text_config
    require(c.model_type==cfg["model_type"],"text config drift")
    with torch.device("meta"):
        model=tr.AutoModelForCausalLM.from_config(c,trust_remote_code=False)
        model.tie_weights()
    require(all(p.is_meta for p in model.parameters()),"unexpected weight allocation")
    params=set(model.state_dict())
    tied=model.get_input_embeddings().weight is model.get_output_embeddings().weight
    allowed={"lm_head.weight"} if tied and "model.embed_tokens.weight" in text else set()
    missing=sorted(params-set(text)-allowed)
    unexpected=sorted(set(text)-params)
    result.update(text_class=type(model).__name__,tied=tied,missing_count=len(missing),
                  unexpected_count=len(unexpected),missing=missing[:8],unexpected=unexpected[:8])
    require(tied==bool(c.tie_word_embeddings) and not missing and not unexpected,"text layout incompatible")
    result["state"]="layout_verified"


def main():
    import nice_plan_b_v12 as b
    job,art,token=audit.identity("layout")
    if sys.argv[1:2]==["--child"]:
        n=sys.argv[2]
        require(n in snaps.QWEN,"layout target")
        report=dict(state="blocked",weight_data_loaded=False,formal_rows_added=0)
        try:
            check_layout(n,report)
        except Exception as exc:
            report.update(prep.diagnostics(exc))
        b.emit(n,"stage",report)
        return
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prep.gate(job.parent)
        index_evidence(job.parent)
        report=dict(job_id=job.name,request_sha256=token,code_commit=os.environ["COTS_GIT_COMMIT"],
                    formal_rows_added=0,new_candidate_rows=0,stages={})
        for n in snaps.QWEN:
            report["stages"][n]=prep.run_child(Path(__file__),n,tmp,180,True)
        report["passed"]=all(x["state"]=="layout_verified" for x in report["stages"].values())
        report["timestamp"]=time.time()
        b.atom(art/"layout_report.json",report)
        return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
