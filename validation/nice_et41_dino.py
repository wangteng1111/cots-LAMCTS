"""Verify the CanViT linear head and original frozen ImageNet cohort.

Explicit diagnostic configuration. No Hub code, untrusted pickles, shared
environment changes, automatic license acceptance or candidate writes.
"""
import fcntl
import os
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_snapshot as snap
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20261231-v12-repair-dino-"
HEAD = "canvit/dinov3-vitb16-lvd1689m-in1k-512x512-linear-clf-probe"
REV = "ab1b8a65ed15b927ae6023ec2f04e3b2301d5b78"
BACK = "facebook/dinov3-vitb16-pretrain-lvd1689m"
FILES = {"config.json":"5e02552eac7ed95956455695f72c5b1311648eabb6c072c001087c380e3f655c",
         "model.safetensors":"4fb3d100046f78811980f6e7008753469502b54e8c8e3443ce0f7939554cc6da"}
# Canonical JSON digest of timm/data/_info/imagenet_synsets.txt, one WNID per line.
# Source blob 88aa58f966b3c4b7264a52bb71dcb25e856f6c1f.
SYNSETS = "5e738e464c43c92037bbb4252eeb6ba2c306091861443ae7e182e28c9662324e"
MANIFEST = "5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898"
# m2b3/dinov3-in1k-probes/dinov3_in1k_probes/data/__init__.py
# blob 4865410de7f3afaa64be1a5fedd23916922d144c. eval_in1k.py uses ImageFolder.
TF = dict(shorter_side=512,center_crop=512,interpolation="PIL bicubic",mode="RGB",
          mean=[.485,.456,.406],std=[.229,.224,.225])


def identity():
    job=Path(os.environ["COTS_JOB_DIR"])
    art=Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req,token=audit.request(job)
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve()
            and req["entrypoint"]=="scripts/cuda_venv_exec.py"
            and req["args"]==["validation/nice_et41_dino.py"]
            and req["code_commit"]==os.environ["COTS_GIT_COMMIT"],"DINO diagnostic identity")
    return job,art,token


def cached(w,repo,revision=None):
    for root in snap._roots(w,repo):
        for folder in sorted((root/"snapshots").glob("*")):
            if (re.fullmatch("[a-f0-9]{40}",folder.name) and revision in (None,folder.name)
                    and all((folder/k).is_file() for k in FILES)):
                for k in FILES:
                    snap._verify(w,root,folder/k)
                return folder


def download(w,repo,rev,auth):
    from huggingface_hub import hf_hub_download
    require(repo in (HEAD,BACK) and re.fullmatch("[0-9a-f]{40}",rev) and
            ((repo==HEAD and rev==REV and auth is False) or (repo==BACK and auth is True)),
            "unapproved source")
    require(os.getenv("ET_CACHE_ONLY")!="1" and os.getenv("HF_HUB_OFFLINE")!="1","offline only")
    cache=w.JOB/"diagnostic-hub"
    expected=cache/("models--"+repo.replace("/","--"))/"snapshots"/rev
    require(shutil.disk_usage(w.JOB).free>9*1024**3,"disk reserve")
    for name in FILES:
        w.b.old.check()
        p=Path(hf_hub_download(repo,name,revision=rev,token=auth,cache_dir=str(cache),etag_timeout=20))
        require(p==expected/name,"unexpected snapshot location")
        snap._verify(w,expected.parent.parent,p)
    return expected


def check_head_config(c):
    require(c["in_features"]==768 and c["out_features"]==1000
            and c["config_metadata"]["image_size"]==512
            and c["config_metadata"]["model_name"]=="dinov3_vitb16"
            and c["trial_params"]["total_steps"]==25040,"incompatible probe")


def head(b,folder):
    import torch
    from safetensors.torch import load_file
    require(folder.name==REV and all(b.sha(folder/k)==v for k,v in FILES.items()),"probe digest")
    check_head_config(b.read(folder/"config.json"))
    weights=load_file(str(folder/"model.safetensors"),device="cpu")
    require({k:list(v.shape) for k,v in weights.items()}=={"weight":[1000,768],"bias":[1000]}
            and all(v.dtype==torch.float32 and torch.isfinite(v).all().item()
                    for v in weights.values()),"probe tensor mismatch")
    probe=torch.nn.Linear(768,1000,device="meta")
    probe.load_state_dict(weights,strict=True,assign=True)
    require(all(torch.equal(v,weights[k]) for k,v in probe.named_parameters()),"probe load mismatch")
    return probe.eval().requires_grad_(False)


def check_classes(ds):
    require(len(ds)==len(ds.targets)==len(ds.samples)==50000 and len(ds.classes)==1000
            and audit.canonical(list(ds.classes))==SYNSETS
            and ds.class_to_idx=={x:i for i,x in enumerate(ds.classes)},"ImageNet class order")
    groups=[[] for _ in range(1000)]
    for i,t in enumerate(ds.targets):
        require(type(t) is int and 0<=t<1000 and ds.samples[i][1]==t,"invalid ImageNet label")
        groups[t].append(i)
    require(all(len(g)==50 for g in groups),"ImageNet class counts")
    rng=random.Random(20261201)
    return sorted(i for group in groups for i in rng.sample(group,5))


def cohort(w):
    from torchvision import transforms as t
    transform=t.Compose([t.Resize(TF["shorter_side"],interpolation=t.InterpolationMode.BICUBIC),
                         t.CenterCrop(TF["center_crop"]),t.ToTensor(),t.Normalize(TF["mean"],TF["std"])])
    ds=w.b.old.find_imagenet(transform)
    idx=check_classes(ds)
    paths=[str(Path(ds.samples[i][0]).relative_to(ds.root)) for i in idx]
    baseline=w.b.read(w.ex.ORIGINAL/"models/resnet/baseline.json")
    require(len(set(paths))==5000 and w.b.old.digest(paths)==baseline["manifest_sha256"]==MANIFEST,
            "frozen cohort mismatch")
    example,label=ds[idx[0]]
    require(list(example.shape)==[3,512,512] and label==ds.targets[idx[0]]
            and example.isfinite().all().item(),"invalid probe preprocessing")
    return ds,idx,dict(samples=5000,classes=1000,per_class=5,manifest_sha256=MANIFEST,
                       labeled_manifest_sha256=audit.canonical(list(zip(paths,[ds.targets[i] for i in idx]))),
                       class_order_sha256=SYNSETS,transform=TF)


def backbone(w,folder,auth):
    from huggingface_hub import HfApi
    # Missing permission and a missing official cache are never worked around.
    if folder is None and not auth:
        return None,dict(state="no_cache_or_credential",repo=BACK)
    if os.getenv("ET_CACHE_ONLY")=="1" or os.getenv("HF_HUB_OFFLINE")=="1":
        return None,dict(state="metadata_pending",repo=BACK)
    info=HfApi(token=auth).model_info(BACK,revision=folder.name if folder else None,
                                      timeout=20,files_metadata=True)
    rev=info.sha
    require(info.id==BACK and re.fullmatch("[a-f0-9]{40}",rev)
            and (folder is None or folder.name==rev),"wrong Meta revision")
    names={f.rfilename:f for f in info.siblings}
    wt=names["model.safetensors"]
    config=names["config.json"]
    lfs=wt.lfs
    digest=lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
    require(re.fullmatch("[a-f0-9]{64}",digest or "") and 300_000_000<wt.size<400_000_000
            and 0<config.size<65536,"unknown official checkpoint")
    folder=folder or download(w,BACK,rev,True)
    require(w.b.sha(folder/"model.safetensors")==digest
            and w.cache.sha1git(folder/"config.json")==config.blob_id,"Meta file digest mismatch")
    cfg=w.b.read(folder/"config.json")
    require(cfg["model_type"]=="dinov3_vit" and cfg["hidden_size"]==768 and cfg["patch_size"]==16
            and cfg["num_hidden_layers"]==12 and not cfg.get("auto_map"),"incompatible backbone")
    return folder,dict(repo=BACK,state="verified",revision=rev,files={
        "config.json":w.b.sha(folder/"config.json"),"model.safetensors":digest})


def preflight(w):
    from huggingface_hub import get_token
    b=w.b
    auth=bool(get_token())
    local=cached(w,HEAD,REV)
    base=cached(w,BACK)
    report=dict(credential_present=auth,head_cached=local is not None,backbone_cached=base is not None)
    b.emit("dinov3","cache",report)
    path=local or download(w,HEAD,REV,False)
    probe=head(b,path)
    report["head"]=dict(state="verified",repo=HEAD,revision=REV,files=FILES,readout="CLS token 0",
                        params=sum(p.numel() for p in probe.parameters()))
    b.emit("dinov3","head",report["head"])
    _,_,report["cohort"]=cohort(w)
    b.emit("dinov3","cohort",report["cohort"])
    try:
        folder,report["backbone"]=backbone(w,base,auth)
    except Exception as e:
        problem=snap._failure(e)
        if problem["state"] not in ("access_denied","network_pending"):
            raise
        folder=None
        report["backbone"]=dict(repo=BACK,**problem)
    report["state"]="prepared" if folder else "head_verified"
    if folder:
        meta=prep.diagnostic_path("dinov3")/"input.json"
        b.atom(meta,dict(probe=str(path),backbone=str(folder),verification=report))
        report["input_sha256"]=b.sha(meta)
    return report


def score(w,expected):
    import torch
    from transformers import DINOv3ViTModel
    from torch.utils.data import DataLoader,Subset
    b=w.b
    b.offline()
    src=prep.diagnostic_path("dinov3")/"input.json"
    require(b.sha(src)==expected,"input manifest changed")
    raw=b.read(src)
    check=raw["verification"]
    folder=Path(raw["backbone"])
    require(check["backbone"]["repo"]==BACK and folder.name==check["backbone"]["revision"]
            and all(b.sha(folder/f)==v for f,v in check["backbone"]["files"].items()),"backbone drift")
    probe=head(b,Path(raw["probe"]))
    net,info=DINOv3ViTModel.from_pretrained(str(folder),local_files_only=True,weights_only=True,
                                          use_safetensors=True,output_loading_info=True)
    require(not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),
            "inexact backbone load")
    ds,idx,details=cohort(w)
    require(details==check["cohort"],"cohort changed")
    dev=b.old.init_torch(0)
    net=net.eval().requires_grad_(False).to(dev,dtype=torch.float16)
    probe=probe.to(dev,dtype=torch.float16)
    preds=[]
    correct=0
    with torch.inference_mode():
        for images,labels in DataLoader(Subset(ds,idx),batch_size=16,shuffle=False,num_workers=4):
            b.old.check()
            features=net(pixel_values=images.to(dev,dtype=torch.float16)).last_hidden_state[:,0]
            logits=probe(features)
            require(list(logits.shape)==[len(labels),1000] and torch.isfinite(logits).all().item(),
                    "invalid FP16 logits")
            pred=logits.argmax(1).cpu()
            correct+=int((pred==labels).sum())
            preds.extend(pred.tolist())
    require(len(preds)==5000,"incomplete evaluation")
    return dict(state="baseline_verified" if correct>=2250 else "below_floor",precision="FP16",
                samples=5000,top1=correct/5000,correct=correct,predictions_sha256=b.digest(preds),
                frozen_subset_only=True,peak_bytes=torch.cuda.max_memory_allocated())


def main():
    import nice_plan_b_v12 as b
    job,art,token=identity()
    if sys.argv[1:2]==["--child"]:
        name=sys.argv[2]
        require((name=="dinov3" and len(sys.argv)==3) or (name=="dino_eval" and len(sys.argv)==4),
                "invalid child stage")
        try:
            w=prep.configure()
            result=preflight(w) if name=="dinov3" else score(w,sys.argv[3])
        except Exception as e:
            result=prep.diagnostics(e)
            result.update(snap._failure(e))
        b.emit(name,"stage",result)
        return 0
    require(len(sys.argv)==1,"no extra DINO arguments")
    report=dict(job_id=job.name,request_sha256=token,code_commit=os.environ["COTS_GIT_COMMIT"],
                scope="diagnostic",formal_rows_added=0,new_candidate_rows=0,passed=False,baseline_verified=False)
    with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (art/"dino_report.json").exists(),"job already recorded")
        try:
            previous=prep.gate(job.parent)
            require("dinov3" in previous["outstanding"] and "dinov3" not in previous["ledger"],
                    "unexpected target")
            report["preflight"]=p=prep.run_child(Path(__file__),"dinov3",tmp,300,True)
            if p["state"]=="prepared":
                report["evaluation"]=ev=prep.run_child(Path(__file__),"dino_eval",tmp,480,False,
                                                         (p["input_sha256"],))
                report["baseline_verified"]=ev["state"]=="baseline_verified"
            report["passed"]=p["state"]=="head_verified" or report["baseline_verified"]
        except Exception as exc:
            report["error"]=prep.diagnostics(exc)
            raise
        finally:
            report["timestamp"]=time.time()
            b.atom(art/"dino_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
