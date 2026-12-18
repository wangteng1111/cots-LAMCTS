#!/usr/bin/env python3
"""Frozen validation datasets for Shard25, no downloaded dataset source code execution."""
import io,os,random,hashlib,tarfile,tempfile,shutil,time,re
from pathlib import Path
import nice_plan_b_v12 as b
ROOT=b.JOB.parent.parent/"state/et-shard25-data"
ADE_REPO="danjacobellis/scene_parse_150"
ADE_FILE="data/validation-00000-of-00001.parquet"
ADE_SHA="9da4450269c4682221f1c1fc993ebc46018875783decae3fbfaf6cac88ed2108"
NYU_REPO="sayakpaul/nyu_depth_v2"
NYU_FILES=("data/val-000000.tar","data/val-000001.tar")
def pick(n,src,seed):
    return sorted(random.Random(seed).sample(sorted(src),n))
def dataset_files(repo,files,pin):
    from huggingface_hub import HfApi,hf_hub_download
    if pin.is_file():
        d=b.read(pin)
        if d["repo"]!=repo or set(d["files"])!=set(files):raise RuntimeError("dataset pin identity changed")
    else:
        info=HfApi().dataset_info(repo,files_metadata=True,timeout=60)
        if not info.sha:raise RuntimeError("dataset immutable revision absent")
        fs={}
        for f in info.siblings:
            if f.rfilename not in files:continue
            lfs=f.lfs
            sha=(lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None))
            if not sha or not f.size:raise RuntimeError("dataset SHA256 or size absent")
            fs[f.rfilename]={"sha256":sha,"size":f.size}
        if set(fs)!=set(files):raise RuntimeError("dataset validation files absent")
        d={"repo":repo,"revision":info.sha,"files":fs};b.atom(pin,d)
    out=[]
    for f in files:
        p=Path(hf_hub_download(repo,f,repo_type="dataset",revision=d["revision"]))
        if p.stat().st_size!=d["files"][f]["size"] or b.sha(p)!=d["files"][f]["sha256"]:raise RuntimeError("dataset bytes violate pin")
        out.append(p)
    return d,out
def ade_root():
    import numpy as np,pyarrow.parquet as pq
    from PIL import Image
    options=[os.environ.get("ADE_ROOT"),*[str(Path("/mnt/data/share/datasets")/x) for x in ("ADEChallengeData2016","ADE20K/ADEChallengeData2016","ADE20K","ade20k/ADEChallengeData2016","ade20k")]]
    def valid(root):
        imgs=sorted((root/"images/validation").glob("*.jpg"))
        return len(imgs)==2000 and all((root/"annotations/validation"/(x.stem+".png")).is_file() for x in imgs)
    for q in options:
        if q and valid(Path(q)):return Path(q),{"source":"local_2000_image_ADE20K_validation"}
    dest=ROOT/"ade20k"
    if (dest/"source.json").is_file() and valid(dest):
        meta=b.read(dest/"source.json")
        if meta.get("parquet_sha256")!=ADE_SHA:raise RuntimeError("ADE source identity changed")
        return dest,meta
    if dest.exists():raise RuntimeError("unverified ADE target exists")
    ROOT.mkdir(parents=True,exist_ok=True)
    pin,files=dataset_files(ADE_REPO,(ADE_FILE,),ROOT/"ade-pin.json")
    if b.sha(files[0])!=ADE_SHA:raise RuntimeError("ADE parquet differs from predeclared source hash")
    pf=pq.ParquetFile(files[0])
    if pf.metadata.num_rows!=2000:raise RuntimeError("ADE validation count mismatch")
    with tempfile.TemporaryDirectory(prefix="ade25-",dir=ROOT) as temp:
        tmp=Path(temp)/"data";imdir=tmp/"images/validation";tgtdir=tmp/"annotations/validation"
        imdir.mkdir(parents=True);tgtdir.mkdir(parents=True)
        source=[];classes=set()
        for batch in pf.iter_batches(batch_size=16,columns=["image","annotation"]):
            for rec in batch.to_pylist():
                i=len(source);x=rec["image"];y=rec["annotation"];raw=x["bytes"];ann=y["bytes"]
                if not raw or not ann:raise RuntimeError("ADE encoded samples absent")
                im=Image.open(io.BytesIO(raw));mask=Image.open(io.BytesIO(ann));arr=np.array(mask)
                if im.format!="JPEG" or mask.format!="PNG" or im.size!=mask.size or arr.ndim!=2 or arr.min()<0 or arr.max()>150:raise RuntimeError("ADE source encoding or label mapping mismatch")
                classes.update(int(v) for v in np.unique(arr));ident="ADE_val_%08d"%(i+1)
                a=imdir/(ident+".jpg");z=tgtdir/(ident+".png")
                a.write_bytes(raw);z.write_bytes(ann);source.append({"id":ident,"image_sha256":b.sha(a),"mask_sha256":b.sha(z),"source_index":i})
        if len(source)!=2000 or not set(range(1,151))<=classes:raise RuntimeError("ADE population/labels incomplete")
        meta={"source":ADE_REPO,"revision":pin["revision"],"parquet_sha256":ADE_SHA,"population":2000,"encoding":"original image/annotation bytes; deterministic row ID","all_rows_sha256":b.digest(source)}
        b.atom(tmp/"source.json",meta);b.atom(tmp/"population_hashes.json",source)
        os.replace(tmp,dest)
    return dest,meta
def ade_manifest():
    from PIL import Image
    import numpy as np
    root,meta=ade_root()
    imgs=sorted((root/"images/validation").glob("*.jpg"))
    rows=[]
    for p in pick(100,imgs,20261201):
        q=root/"annotations/validation"/(p.stem+".png")
        with Image.open(p) as im,Image.open(q) as mask:
            y=np.asarray(mask)
            if im.size!=mask.size or y.ndim!=2 or y.min()<0 or y.max()>150:raise RuntimeError("invalid ADE annotation")
        rows.append({"image":p.name,"mask":q.name,"image_sha256":b.sha(p),"mask_sha256":b.sha(q)})
    return root,{"population":2000,"subset":100,"seed":20261201,"rows":rows,"classes":150,"ignore_raw_label":0,"label_offset":-1,"source":meta}
def mask_cohort():
    root,data=ade_manifest()
    return {"dataset":"ADE20K validation shared 100-image cohort","selection":"same population/IDs/seed as SegFormer and UPerNet","shared_ade_manifest_sha256":b.digest(data),"source":data["source"],"rows":[{"id":Path(r["image"]).stem,"image":str(root/"images/validation"/r["image"]),"target":str(root/"annotations/validation"/r["mask"]),"image_sha256":r["image_sha256"],"target_sha256":r["mask_sha256"]} for r in data["rows"]]}
def nyu_cohort():
    import h5py,numpy as np
    from PIL import Image
    ROOT.mkdir(parents=True,exist_ok=True)
    dest=ROOT/"nyu-rank-100"
    if (dest/"cohort.json").is_file():
        d=b.read(dest/"cohort.json")
        if len(d["rows"])!=100:raise RuntimeError("NYU cohort count mismatch")
        for row in d["rows"]:
            if any(b.sha(row[k])!=row[k+"_sha256"] for k in ("image","target")):raise RuntimeError("NYU bytes changed")
        return d
    if dest.exists():raise RuntimeError("unverified NYU target exists")
    pin,archives=dataset_files(NYU_REPO,NYU_FILES,ROOT/"nyu-pin.json")
    records=[]
    for i,p in enumerate(archives):
        with tarfile.open(p,"r:*") as t:
            for m in t.getmembers():
                if not m.isfile() or not m.name.endswith(".h5"):continue
                if m.size<=0 or m.size>64*1024**2:raise RuntimeError("NYU member out of size bounds")
                records.append((i,m.name))
    if len(records)!=654 or len(set(records))!=654:raise RuntimeError("NYU validation population mismatch")
    sample=set(pick(100,records,20261201));rows=[]
    with tempfile.TemporaryDirectory(prefix="nyu25-",dir=ROOT) as temp:
        tmp=Path(temp)/"data";tmp.mkdir()
        for i,p in enumerate(archives):
            with tarfile.open(p,"r:*") as t:
                for m in t.getmembers():
                    if (i,m.name) not in sample:continue
                    with t.extractfile(m) as f:raw=f.read()
                    with h5py.File(io.BytesIO(raw),"r") as h:
                        # Explicit data access only; no remote dataset loader or archive extraction.
                        if not all(isinstance(h.get(x,getlink=True),h5py.HardLink) for x in ("rgb","depth")):raise RuntimeError("unexpected HDF5 references")
                        rgb=np.asarray(h["rgb"]);dep=np.asarray(h["depth"],dtype=np.float32)
                    if rgb.ndim!=3 or rgb.shape[0]!=3 or rgb.dtype!=np.uint8:raise RuntimeError("NYU RGB encoding mismatch")
                    rgb=np.transpose(rgb,(1,2,0))
                    if dep.shape!=rgb.shape[:2] or not np.isfinite(dep).all() or np.count_nonzero(dep>0)<5000:raise RuntimeError("NYU paired depth encoding mismatch")
                    ident=hashlib.sha256(("%d:%s"%(i,m.name)).encode()).hexdigest()[:24]
                    img=tmp/(ident+".png");gt=tmp/(ident+".tiff")
                    Image.fromarray(rgb).save(img);Image.fromarray(dep).save(gt)
                    if not np.array_equal(np.array(Image.open(gt)),dep):raise RuntimeError("NYU depth serialization changed")
                    rows.append({"id":ident,"image":str(dest/img.name),"target":str(dest/gt.name),"image_sha256":b.sha(img),"target_sha256":b.sha(gt),"archive":i,"member_sha256":hashlib.sha256(raw).hexdigest()})
        if len(rows)!=100:raise RuntimeError("NYU frozen cohort incomplete")
        d={"dataset":"NYU Depth V2 validation repack","source":pin,"population":654,"selection":"100 deterministic samples, original float32 depth, ordinal ranking","rows":sorted(rows,key=lambda x:x["id"])}
        b.atom(tmp/"cohort.json",d);os.replace(tmp,dest)
    return d
