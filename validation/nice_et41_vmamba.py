"""VMamba-T s1l8 preflight. No deserialization, remote code or inference.

Inspect the official release as inert ZIP members and protocol-2 opcodes.
A recognized layout is not evidence of the published accuracy or authorization
to alter the independent-architecture perturbation policy.
"""
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import pickletools
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile

import nice_et40_audit as audit
import nice_et40_prepare as prep
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20261231-v12-repair-vmamba-r"
COMMIT = "0e090290618e74c47433d7d35f2f864a19308d56"
CONFIG = "classification/configs/vssm/vmambav2v_tiny_224.yaml"
ASSET = "vssm1_tiny_0230s_ckpt_epoch_264.pth"
URL = "https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/" + ASSET
BASE = "https://api.github.com/repos/MzeroMiko/VMamba/releases/"
API = BASE+"assets/170189363"
SIZE = 121094026
SOURCE = dict(checkpoint=URL, asset_api=API, release_id=146881449, asset_id=170189363,
              bytes=SIZE, tag="#v2cls", release_commit=COMMIT, config=CONFIG,
              config_sha256="6a7a22e91e4d74039d07a7b4cdf39da1b3510245d834ccebf74a003ffcb6d81b",
              defaults_blob="3743bb784b7db8ffd01abb6684bb671e949860f1",
              transforms_blob="60f5bd5b5c7f275b05348011959e3a2c99d0a256",
              architecture_blob="033761f9d6c6120a2b5293282d09ac5bef35864d")
DEPTHS = [2,2,8,2]
CONFIGURATION = dict(name="vssm1_tiny_0230s",variant="VMamba-T[s1l8]",depths=DEPTHS,embed_dim=96,
                     d_state=1,ssm_ratio=1,groups=4,dt_rank="auto",ssm_conv=3,conv_bias=False,
                     forward_type="v05_noz",mlp_ratio=4,downsample="v3",patchembed="v2",norm="ln2d",
                     drop_path_rate=0.2,num_classes=1000)
TRANSFORM = dict(dataset="ImageNet-1K",interpolation="bicubic",resize_short=256,center_crop=224,
                 mean=[.485,.456,.406],std=[.229,.224,.225],class_order="ImageFolder sorted WNIDs")


def identity():
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req, token = audit.request(job)
    require(job.name == os.environ["COTS_JOB_ID"] and art.resolve() == (job/"artifacts").resolve()
            and re.fullmatch(PREFIX+"[1-9][0-9]*",job.name)
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"] == ["validation/nice_et41_vmamba.py"]
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"], "preflight identity")
    return job,art,token


def check_url(url):
    u = urllib.parse.urlsplit(url)
    require(u.scheme=="https" and u.netloc in ("github.com","api.github.com",
            "release-assets.githubusercontent.com","objects.githubusercontent.com"),
            "unexpected asset host")


class GithubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdr, newurl):
        check_url(newurl)
        return super().redirect_request(req,fp,code,msg,hdr,newurl)


def retrieve(url, binary=False, output=None):
    check_url(url)
    require(url in (URL, API, BASE+"146881449"), "unexpected location")
    accept = "application/octet-stream" if binary else "application/vnd.github+json"
    h = {"Accept":accept,"User-Agent":"ET-VMamba-inventory","Accept-Encoding":"identity"}
    request = urllib.request.Request(url, headers=h)
    with urllib.request.build_opener(GithubRedirect()).open(request,timeout=55) as r:
        check_url(r.geturl())
        require(r.status==200, "unexpected HTTP response")
        if not binary:
            data = r.read(256*1024+1)
            require(len(data)<=256*1024,"oversized release metadata")
            return json.loads(data)
        hasher = hashlib.sha256()
        left = SIZE
        while left:
            buf = r.read(min(left,1024**2))
            require(buf,"short asset")
            left -= len(buf)
            hasher.update(buf)
            if output is not None:
                output.write(buf)
        require(not r.read(1),"oversized asset")
        return hasher.hexdigest()


def check_release(doc):
    require(doc["id"]==146881449 and doc["tag_name"]=="#v2cls" and not doc["draft"]
            and doc["author"]["id"]==45236610, "release identity")
    items = [x for x in doc["assets"] if x["name"]==ASSET]
    require(len(items)==1,"missing or ambiguous checkpoint")
    a = items[0]
    require(a["id"]==170189363 and a["state"]=="uploaded" and a["size"]==SIZE
            and a["url"]==API and a["browser_download_url"]==URL and a["uploader"]["id"]==45236610
            and a["updated_at"]=="2024-05-26T15:23:35Z", "asset metadata drift")
    digest = a.get("digest")
    require(digest is None or re.fullmatch(r"sha256:[0-9a-f]{64}",digest),"unknown checksum")
    return dict(published=doc["published_at"],asset_updated=a["updated_at"],upstream_digest=digest)


def download(job,report):
    require(os.getenv("ET_CACHE_ONLY")!="1","offline preflight")
    meta = check_release(retrieve(BASE+"146881449"))
    report["release"] = meta
    dest = job/"diagnostic-store"/"vmamba"
    dest.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(dest).free > SIZE + 2**30, "disk reserve")
    target = dest/"official-checkpoint.raw"
    require(not target.exists(),"stale snapshot")
    with tempfile.NamedTemporaryFile(dir=dest) as f:
        digest = retrieve(API,True,f)
        f.flush()
        meta["asset_sha256"] = digest
        if meta["upstream_digest"]:
            require("sha256:"+digest==meta["upstream_digest"],"upstream checksum mismatch")
        else:
            # This legacy asset has no published hash. Cross-check separately
            # via the README release path. Both routes originate at GitHub.
            meta["release_path_sha256"] = retrieve(URL,True)
            require(meta["release_path_sha256"]==digest,"two-path download mismatch")
        os.link(f.name,target)
    require(target.stat().st_size==SIZE,"wrong length")
    return target


def expected_shapes():
    shapes = {}
    def pair(prefix,*dims):
        shapes[prefix+".weight"] = dims
        shapes[prefix+".bias"] = dims[:1]
    pair("patch_embed.0",48,3,3,3)
    pair("patch_embed.2",48)
    pair("patch_embed.5",96,48,3,3)
    pair("patch_embed.7",96)
    for i,count in enumerate(DEPTHS):
        d = 96*2**i
        rank = d//16
        if i<3:
            pair(f"layers.{i}.downsample.1",2*d,d,3,3)
            pair(f"layers.{i}.downsample.3",2*d)
        for j in range(count):
            p = f"layers.{i}.blocks.{j}."
            for name in ("norm","norm2","op.out_norm"):
                pair(p+name,d)
            pair(p+"mlp.fc1",4*d,d)
            pair(p+"mlp.fc2",d,4*d)
            for k,shape in {"A_logs":(4*d,1),"Ds":(4*d,),"x_proj_weight":(4,rank+2,d),
                            "dt_projs_weight":(4,d,rank),"dt_projs_bias":(4,d),
                            "in_proj.weight":(d,d),"out_proj.weight":(d,d),
                            "conv2d.weight":(d,1,3,3)}.items():
                shapes[p+"op."+k] = shape
    pair("classifier.norm",768)
    pair("classifier.head",1000,768)
    return shapes


def scan(raw):
    # No stack machine. Only identify the literal storage and shape fields of
    # the standard torch.save protocol-2 tensor descriptor. No GLOBAL is loaded
    # and no REDUCE, BUILD, persistent ID or other instruction is executed.
    require(len(raw)<=2**20 and raw[:2]==b"\x80\x02", "unsupported metadata encoding")
    memo, ops = {}, []
    ints = ("BININT","BININT1","BININT2")
    for op,arg,pos in pickletools.genops(raw):
        require(len(ops)<100000,"excess metadata")
        if op.name in ("BINPUT","LONG_BINPUT"):
            require(ops and arg not in memo,"ambiguous memo")
            memo[arg] = ops[-1]
        elif op.name in ("BINGET","LONG_BINGET"):
            ops.append(memo[arg])
        else:
            ops.append((op.name,arg))
    require(ops[-1][0]=="STOP" and pos+1==len(raw),"trailing metadata")
    def dims(k):
        mark = ops[k][0]=="MARK"
        k += int(mark)
        out = []
        while ops[k][0] in ints and len(out)<5:
            out.append(ops[k][1])
            k += 1
        require(1<=len(out)<=4 and ops[k][0]==("TUPLE" if mark else "TUPLE"+str(len(out))),
                "unsupported tensor shape")
        return tuple(out),k+1
    records = {}
    for i,(op,arg) in enumerate(ops):
        if op!="BINPERSID":
            continue
        require(i>=10 and ops[i-9]==("GLOBAL","torch._utils _rebuild_tensor_v2")
                and ops[i-8][0]==ops[i-7][0]=="MARK" and ops[i-6]==("BINUNICODE","storage")
                and ops[i-5][0]=="GLOBAL" and ops[i-4][0]=="BINUNICODE"
                and ops[i-3][0]=="BINUNICODE" and ops[i-2][0] in ints and ops[i-1][0]=="TUPLE"
                and ops[i+1][0] in ints and ops[i+1][1]==0, "nonstandard tensor descriptor")
        name = ops[i-10][1]
        require(ops[i-10][0]=="BINUNICODE" and len(name)<180
                and re.fullmatch(r"[A-Za-z0-9_.]+",name) and name not in records, "invalid tensor name")
        storage = ops[i-4][1]
        dtype = ops[i-5][1]
        require(re.fullmatch(r"[0-9]{1,6}",storage) and dtype in
                ("torch FloatStorage","torch HalfStorage","torch BFloat16Storage"), "storage format")
        shape,k = dims(i+2)
        strides,_ = dims(k)
        require(all(x>0 for x in shape) and math.prod(shape)==ops[i-2][1]
                and strides==tuple(math.prod(shape[j+1:]) for j in range(len(shape))),
                "unsupported non-contiguous tensor")
        records[name] = (shape,storage,dtype)
    require(records and len(set(v[1] for v in records.values()))==len(records),
            "absent or shared storages")
    return records


def inspect_zip(path,report):
    import numpy as np
    expected = expected_shapes()
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        names = set(z.namelist())
        require(len(entries)==len(names) and len(entries)<1000
                and all(x.compress_type==zipfile.ZIP_STORED and not x.flag_bits&1 for x in entries)
                and sum(x.file_size for x in entries)<=SIZE,"unsupported archive")
        pkls = [x for x in entries if re.fullmatch(r"[A-Za-z0-9_.-]+/data\.pkl",x.filename)]
        require(len(pkls)==1 and pkls[0].file_size<=2**20,"missing or oversized metadata")
        prefix = pkls[0].filename[:-8]
        if prefix+"byteorder" in names:
            require(z.read(prefix+"byteorder")==b"little","unexpected endianness")
        records = scan(z.read(pkls[0]))
        shapes = {k:v[0] for k,v in records.items()}
        mismatch = {k:[v,expected[k]] for k,v in shapes.items() if k in expected and v!=expected[k]}
        report["layout"] = dict(tensors=len(records),parameters=sum(math.prod(v) for v in shapes.values()),
                missing=sorted(set(expected)-set(shapes))[:16],unexpected=sorted(set(shapes)-set(expected))[:16],
                mismatch=dict(list(mismatch.items())[:16]),
                recurrence={k:sum(x.endswith(".op."+k) for x in shapes) for k in
                            ("A_logs","Ds","x_proj_weight","dt_projs_weight","dt_projs_bias")},
                head_weight=shapes.get("classifier.head.weight"),head_bias=shapes.get("classifier.head.bias"))
        require(shapes==expected,"architecture shape mismatch")
        require({prefix+"data/"+v[1] for v in records.values()}==
                {n for n in names if n.startswith(prefix+"data/")},"extra or missing backing data")
        # Inspect raw numeric bytes only. No object, tensor or pickle loader.
        for key,(dims,sid,typ) in records.items():
            member = prefix+"data/"+sid
            dtype = {"torch FloatStorage":"<f4","torch HalfStorage":"<f2","torch BFloat16Storage":"<u2"}[typ]
            require(z.getinfo(member).file_size==math.prod(dims)*np.dtype(dtype).itemsize,"tensor size drift")
            buf = z.read(member)
            values = np.frombuffer(buf,dtype=dtype)
            if dtype=="<u2":
                values = (values.astype("<u4")<<16).view("<f4")
            require(np.isfinite(values).all(),"nonfinite parameter")
            if key.startswith("classifier.head."):
                std = float(np.std(values,dtype=np.float64))
                require(std>0,"constant head")
                report[key] = dict(shape=dims,stdev=std,sha256=hashlib.sha256(buf).hexdigest())
        report["layout"].update(all_finite=True,tensor_directory_sha256=audit.canonical(records))


def data_check(b):
    from torchvision import transforms as T
    from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    require(list(IMAGENET_DEFAULT_MEAN)==TRANSFORM["mean"] and list(IMAGENET_DEFAULT_STD)==TRANSFORM["std"],
            "normalization changed")
    transform = T.Compose([T.Resize(256,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224),
                           T.ToTensor(),T.Normalize(IMAGENET_DEFAULT_MEAN,IMAGENET_DEFAULT_STD)])
    ds = b.old.find_imagenet(transform)
    require(len(ds)==50000 and len(ds.classes)==1000 and ds.classes==sorted(ds.classes)
            and ds.class_to_idx=={label:i for i,label in enumerate(ds.classes)}
            and all(re.fullmatch(r"n[0-9]{8}",x) for x in ds.classes),"unverified ImageFolder order")
    groups = [[] for _ in ds.classes]
    for i,y in enumerate(ds.targets):
        groups[y].append(i)
    require(all(len(g)==50 for g in groups),"imbalanced validation set")
    rng = random.Random(20261201)
    ids = sorted(i for g in groups for i in rng.sample(g,5))
    manifest = [str(Path(ds.samples[i][0]).relative_to(ds.root)) for i in ids]
    require(b.old.digest(manifest)==b.large.IMG_HASH, "ImageNet manifest mismatch")
    image,y = ds[ids[0]]
    require(list(image.shape)==[3,224,224] and y==ds.targets[ids[0]] and image.isfinite().all().item(),
            "preprocessing failed")
    return dict(frozen_images=len(ids),manifest_sha256=b.large.IMG_HASH,classes_sha256=b.digest(ds.class_to_idx),
                sample_shape=list(image.shape),label_order="verified_local_sorted_WNIDs")


def check(report):
    import nice_plan_b_v12 as b
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU isolation")
    report.update(state="blocked",model="vmamba",source=SOURCE,config=CONFIGURATION,preprocessing=TRANSFORM,
                  remote_code=False,pickle_deserialized=False,accuracy_tested=False,standard_eligible=False,
                  operator_policy="pending_review",implementation_verified=False)
    packages = {}
    for lib in ("torch","torchvision","timm","einops","triton","fvcore","numpy"):
        try:
            packages[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            packages[lib] = None
    report["packages"] = packages
    report["modules_discoverable"] = {n:importlib.util.find_spec(n) is not None for n in
                  ("selective_scan_cuda_oflex","csm_triton","csms6s","vmamba")}
    try:
        path = download(b.JOB,report)
        inspect_zip(path,report)
        report["state"] = "static_layout_verified"
    except Exception as exc:
        report["asset_error"] = prep.diagnostics(exc)
        report["asset_error"]["http"] = getattr(exc,"code",None)
    b.offline()
    try:
        report["local_data"] = data_check(b)
    except Exception as exc:
        report["data_error"] = prep.diagnostics(exc)
    report["passed"] = report["state"]=="static_layout_verified" and "local_data" in report


def main():
    import nice_plan_b_v12 as b
    job,art,token = identity()
    if sys.argv[1:] == ["--child","vmamba"]:
        result = {"passed":False}
        try:
            check(result)
        except Exception as exc:
            result.update(prep.diagnostics(exc))
        b.emit("vmamba","stage",result)
        return
    require(len(sys.argv)==1,"unexpected arguments")
    report = dict(job_id=job.name,request_sha256=token,code_commit=os.environ["COTS_GIT_COMMIT"],
                  passed=False,formal_rows_added=0,new_candidate_rows=0,architecture_rows_added=0)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            require("vmamba" in prep.gate(job.parent)["outstanding"], "unplanned target")
            result = prep.run_child(Path(__file__),"vmamba",tmp,690,True)
            report["stages"] = {"vmamba":result}
            report["passed"] = result.get("passed",False)
    except Exception as exc:
        report["error"] = prep.diagnostics(exc)
    finally:
        report["timestamp"] = time.time()
        b.atom(art/"vmamba_report.json",report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
