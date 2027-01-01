"""Independent VMamba-T s1l8 inference check, never a formal ET row.

Architecture, preprocessing and checkpoint identities are pinned in nice_et41_vmamba.
No upstream imports, compiled extensions, pickle loads or shared package changes.
The four directional recurrences have scalar state. Compose affine maps as a
balanced tree, then compare real-image logits against a serial evaluation.
"""
import fcntl
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import zipfile

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et41_dino as img
import nice_et41_vmamba as vm
import nice_et42_vmamba as static
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20270102-v12-repair-vmforward-"
# Git blobs reviewed at vm.COMMIT, recorded for reproducibility only.
SOURCES = dict(model=vm.SOURCE["architecture_blob"], defaults=vm.SOURCE["defaults_blob"],
               scan="2c28bafadc9da5626891ab67be763348bb28b3ce",
               merge="5b7cbd8a081a25b3e4438249907ed92e248e5dc7")
CHECK = [i*625 for i in range(8)]


def serial(a,b):
    """h_t = a_t h_{t-1} + b_t with h_{-1} = 0."""
    out = b.clone() if hasattr(b,"clone") else b.copy()
    for i in range(1, b.shape[-1]):
        out[...,i] = a[...,i]*out[...,i-1] + b[...,i]
    return out


def tree(a,b):
    """Reduce adjacent affine maps, then reconstruct the missing prefixes."""
    n = b.shape[-1]
    if n == 1:
        return b
    x = a[...,1::2]
    half = tree(x*a[...,0:n-1:2], b[...,1::2]+x*b[...,0:n-1:2])
    out = b.clone() if hasattr(b,"clone") else b.copy()
    out[...,1::2] = half
    if n > 2:
        out[...,2::2] = b[...,2::2]+a[...,2::2]*half[...,:(n-1)//2]
    return out


def receipt(root, revision):
    require(re.fullmatch(r"r[1-9][0-9]*",revision),"static job revision")
    source = root/(static.PREFIX[:-1]+revision)
    req,key = audit.request(source)
    done = audit.read(source/"worker-exit.json")
    f = source/"artifacts/vmamba_report.json"
    blob = f.read_bytes()
    prior = prep.completed(root,source.name,f.name,audit.digest(blob))
    stage = prior["stage"]
    require(req["args"] == ["validation/nice_et42_vmamba.py"]
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and prior["scope"] == "static_only" and key == prior["request_sha256"]
            and prior["code_commit"] == done["code_commit"]
            and stage == audit.read(source/"artifacts/vmamba_stage.json")
            and stage["state"] == "static_layout_verified"
            and stage["handoff_verified"] and stage["layout_verified"] and stage["data_verified"]
            and stage["source"] == vm.SOURCE and stage["config"] == vm.CONFIGURATION
            and stage["preprocessing"] == vm.TRANSFORM, "missing verified static stage")
    return stage,audit.digest(blob)


def read_weights(prior,dev):
    import torch
    current = {}
    buf = static.incoming(current)
    vm.inspect_zip(io.BytesIO(buf),current)
    for k in ("copies","layout","classifier.head.weight","classifier.head.bias"):
        require(audit.canonical(current[k]) == audit.canonical(prior[k]), "static input drift")
    weights = {}
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        pkl, = [p for p in z.namelist() if p.endswith("/data.pkl")]
        layout = vm.scan(z.read(pkl))
        require(audit.canonical(layout) == prior["layout"]["tensor_directory_sha256"],
                "tensor directory drift")
        for key,(dims,storage,kind) in layout.items():
            require(kind == "torch FloatStorage", "reference requires fp32 checkpoint")
            data = z.read(pkl[:-8]+"data/"+storage)
            weights[key] = torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(dims).to(dev)
    return weights


def layer_norm(x,w,k):
    import torch.nn.functional as F
    y = F.layer_norm(x.movedim(1,-1),(x.shape[1],),w[k+".weight"],w[k+".bias"],eps=1e-5)
    return y.movedim(-1,1).contiguous()


def project(x,w,k,stride=1):
    import torch.nn.functional as F
    kernel = w[k+".weight"]
    if kernel.ndim == 2:
        kernel = kernel[:,:,None,None]
    return F.conv2d(x,kernel,w.get(k+".bias"),stride,kernel.shape[-1]//2)


def cross(x):
    import torch
    lines = torch.stack((x.flatten(2),x.transpose(-1,-2).flatten(2)),dim=1)
    return torch.cat((lines,lines.flip(-1)),dim=1)


def merge(y,h,w):
    lines = y[:,:2]+y[:,2:].flip(-1)
    return lines[:,0].unflatten(-1,(h,w))+lines[:,1].unflatten(-1,(w,h)).transpose(-1,-2)


def scan(x,w,p,accumulate):
    import torch
    import torch.nn.functional as F
    n,d,h,width = x.shape
    length = h*width
    channels = project(x,w,p+".in_proj")
    channels = F.silu(F.conv2d(channels,w[p+".conv2d.weight"],padding=1,groups=d))
    u = cross(channels)
    r = d//16
    features = F.conv1d(u.flatten(1,2), w[p+".x_proj_weight"].reshape(4*(r+2),d,1), groups=4)
    steps,source,output = features.view(n,4,r+2,length).split((r,1,1),dim=2)
    delta = F.conv1d(steps.reshape(n,4*r,length),w[p+".dt_projs_weight"].reshape(4*d,r,1),groups=4)
    # Accumulation and directional summation always use FP32, including the optional FP16 probe.
    dt = F.softplus(delta.view(n,4,d,length).float()+w[p+".dt_projs_bias"].float().unsqueeze(-1))
    rates = -w[p+".A_logs"].float().exp().reshape(1,4,d,1)
    u = u.float()
    hidden = accumulate(torch.exp(rates*dt),dt*u*source.float())
    y = hidden*output.float()+u*w[p+".Ds"].float().reshape(1,4,d,1)
    z = layer_norm(merge(y,h,width),w,p+".out_norm")
    return project(z.to(x.dtype),w,p+".out_proj")


def forward(x,w,accumulate):
    import torch.nn.functional as F
    for conv,norm in [(0,2),(5,7)]:
        x = project(x,w,"patch_embed."+str(conv),2)
        x = layer_norm(x,w,"patch_embed."+str(norm))
        if conv == 0:
            x = F.gelu(x)
    for level,depth in enumerate(vm.DEPTHS):
        root = "layers."+str(level)
        for block in range(depth):
            p = root+".blocks."+str(block)
            x = x+scan(layer_norm(x,w,p+".norm"),w,p+".op",accumulate)
            expanded = project(layer_norm(x,w,p+".norm2"),w,p+".mlp.fc1")
            x = x+project(F.gelu(expanded),w,p+".mlp.fc2")
        if level < 3:
            x = project(x,w,root+".downsample.1",2)
            x = layer_norm(x,w,root+".downsample.3")
    pooled = layer_norm(x,w,"classifier.norm").mean(dim=(2,3))
    return F.linear(pooled,w["classifier.head.weight"],w["classifier.head.bias"])


def dataset(b,prior):
    from torchvision import transforms as T
    require(vm.data_check(b) == prior["local_data"],"data changed")
    tf = vm.TRANSFORM
    transform = T.Compose([T.Resize(tf["resize_short"],interpolation=T.InterpolationMode.BICUBIC),
                           T.CenterCrop(tf["center_crop"]),T.ToTensor(),T.Normalize(tf["mean"],tf["std"])])
    ds = b.old.find_imagenet(transform)
    ids = img.check_classes(ds)
    paths = [str(Path(ds.samples[i][0]).relative_to(ds.root)) for i in ids]
    require(len(set(paths)) == 5000 and b.old.digest(paths) == img.MANIFEST == b.large.IMG_HASH,
            "manifest drift")
    return ds,ids,audit.canonical(list(zip(paths,[ds.targets[i] for i in ids])))


def compare(ds,ids,dev,w,out):
    import torch
    samples = [ds[ids[i]] for i in CHECK]
    labels = [v for x,v in samples]
    inputs = torch.stack([x for x,v in samples]).to(dev)
    require(tuple(inputs.shape) == (8,3,224,224) and inputs.isfinite().all().item()
            and labels == [ds.targets[ids[i]] for i in CHECK],"probe image mismatch")
    marker = torch.arange(63,device=dev).reshape(1,1,7,9)
    lines = cross(marker)
    require(lines[0,1,0,1].item()==9 and torch.equal(merge(lines,7,9),4*marker),
            "cross-scan inverse mismatch")
    out["cross_merge_verified"] = True
    a = forward(inputs,w,serial)
    b = forward(inputs,w,tree)
    require(tuple(a.shape) == tuple(b.shape) == (8,1000)
            and a.isfinite().all().item() and b.isfinite().all().item(), "nonfinite FP32 control")
    pred = b.argmax(1)
    delta = (a-b).abs()
    out["probe"] = dict(indices=CHECK,labels=labels,serial=a.argmax(1).tolist(),tree=pred.tolist(),
                        max_abs=delta.max().item(),mean_abs=delta.mean().item(),
                        atol=1e-3,rtol=1e-4,correct=sum(x==y for x,y in zip(labels,pred.tolist())))
    require(torch.equal(a.argmax(1),pred) and torch.allclose(a,b,atol=1e-3,rtol=1e-4),
            "parallel/serial disagreement")
    # A separate precision probe. No claim of equivalence to compiled Oflex.
    half = {k:(v if k.endswith((".A_logs",".Ds",".dt_projs_bias",".out_norm.weight",
                                  ".out_norm.bias")) else v.half()) for k,v in w.items()}
    y = forward(inputs.half(),half,tree).float()
    mask = y.isfinite().all(1)
    out["fp16_probe"] = dict(samples=8,finite=int(mask.sum().item()),
                             scan_arithmetic="FP32",agreement=int(((y.argmax(1)==pred)&mask).sum().item()))
    if mask.all().item():
        out["fp16_probe"]["max_abs_vs_fp32"] = (y-b).abs().max().item()


def evaluate(b,revision,out):
    import torch
    from torch.utils.data import DataLoader,Subset
    b.offline()
    prior,sha = receipt(b.JOB.parent,revision)
    out.update(static_sha256=sha,asset_sha256=static.SHA,source_blobs=SOURCES,
               transform=vm.TRANSFORM,variant=vm.CONFIGURATION["variant"],
               manifest=img.MANIFEST,label_order=img.SYNSETS)
    ds,ids,out["labeled_manifest"] = dataset(b,prior)
    dev = b.old.init_torch(0)
    free,total = torch.cuda.mem_get_info(dev)
    require(free > 12*1024**3 and total-free < 3*1024**3, "busy GPU")
    torch.cuda.reset_peak_memory_stats(dev)
    torch.backends.cudnn.deterministic=True
    start = time.monotonic()
    with torch.inference_mode():
        w = read_weights(prior,dev)
        compare(ds,ids,dev,w,out)
        preds=[]
        correct=0
        def progress():
            b.emit("vmforward","status",dict(job_id=b.JOB.name,timestamp=time.time(),phase="subset",
                   seen=len(preds),correct=correct,probe=out["probe"],fp16_probe=out["fp16_probe"]))
        progress()
        for inputs,labels in DataLoader(Subset(ds,ids),batch_size=32,shuffle=False,num_workers=2):
            b.old.check()
            expected = [ds.targets[i] for i in ids[len(preds):len(preds)+len(labels)]]
            require(expected == labels.tolist(),"sample label drift")
            logits = forward(inputs.to(dev),w,tree)
            require(list(logits.shape) == [len(labels),1000] and logits.isfinite().all().item(),
                    "nonfinite or malformed logits")
            pr = logits.argmax(1).cpu()
            correct += int((pr==labels).sum())
            preds.extend(pr.tolist())
            if len(preds)%512 == 0:
                progress()
    require(len(preds)==5000,"incomplete frozen subset")
    require([preds[i] for i in CHECK] == out["probe"]["tree"], "probe label replay mismatch")
    out.update(state="reference_subset_verified" if correct>=2250 else "below_floor",
               passed=correct>=2250,correct=correct,samples=len(preds),top1=correct/len(preds),
               probe_repeated_predictions=[preds[i] for i in CHECK],predictions_sha256=b.digest(preds),
               elapsed=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(dev))
    b.emit("vmforward","predictions",dict(job_id=b.JOB.name,manifest=img.MANIFEST,
           labels=[ds.targets[i] for i in ids],predictions=preds))


def main():
    import nice_plan_b_v12 as b
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    revision = sys.argv[-1]
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and re.fullmatch(r"r[1-9][0-9]*",revision)
            and job.name==os.environ["COTS_JOB_ID"] and art.resolve()==(job/"artifacts").resolve()
            and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["entrypoint"]=="scripts/cuda_venv_exec.py"
            and req["args"]==["validation/nice_et42_vmforward.py",revision],"vmforward identity")
    if sys.argv[1:]==["--child","vmamba",revision]:
        out=dict(passed=False,state="blocked",precision="FP32",scope="independent_reference_subset",
                 operator_policy="pending_review",official_kernel_equivalence=False)
        try:
            evaluate(b,revision,out)
        except Exception as exc:
            out.update(state="blocked",passed=False,error=prep.diagnostics(exc))
        b.emit("vmamba","stage",out)
        return
    require(len(sys.argv)==2,"unexpected arguments")
    report=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],
                formal_rows_added=0,new_candidate_rows=0,architecture_rows_added=0,
                static_job=static.PREFIX[:-1]+revision,scope="independent_reference_subset",passed=False)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require("vmamba" in prep.gate(job.parent)["outstanding"],"unplanned target")
            os.environ.update(HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",ET_CACHE_ONLY="1")
            v=prep.run_child(Path(__file__),"vmamba",tmp,470,False,(revision,))
            report.update(stage=v,passed=v.get("passed") is True and v["state"]=="reference_subset_verified")
    except Exception as exc:
        report["error"]=prep.diagnostics(exc)
    finally:
        report["timestamp"]=time.time()
        b.emit("vmforward","report",report)
        b.emit("vmforward","status",dict(report,phase="finished"))
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
