"""Resume only the pinned public 9B Base checkpoint. No edits to shared caches.
Use the same offline scorer as the 4B control. Never write the experiment ledger.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import nice_et40_audit as audit
import nice_et40_prepare as prep
import nice_et40_snapshot as snap
import nice_et41_qwen as q
from nice_et40_audit import require

PREFIX="nice-error-tolerance-plan-b-20270102-v12-repair-qwen9fetch-"
MODEL="qwen35_9b"
REPO="Qwen/Qwen3.5-9B-Base"
REV="68c46c4b3498877f3ef123c856ecfde50c39f404"
TOTAL=19329294358
OLD="0700f8c317c96cd46533ba6248f298a853a44063a7d8a3b8fc8499011f2a4258"
SMALL="22c5a38aea555bfe298f6134b56dfd948d4ab4abe38ce47248459998b20e3f95"
INDEX="026b9d9fe03f19fd065f2a2f56a332c67640878106c0ca6be2f60c655ed5a8c1"
CONFIG="d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05"
ORIGIN="https://huggingface.co"
CURL="/usr/bin/curl"


def predecessor(root):
    d=prep.completed(root,q.PREFIX+"qwen4-r2","qwen_report.json",SMALL)
    require(d["stages"]["qwen35_4b"]["state"]=="baseline_verified","4B gate")
    f=root/(q.PREFIX+"qwen9-r1")
    req,k=audit.request(f)
    ex=audit.read(f/"worker-exit.json")
    data=(f/"artifacts/qwen_report.json").read_bytes()
    r=json.loads(data)
    require(audit.digest(data)==OLD and r["job_id"]==ex["job_id"]==f.name
            and req["code_commit"]==r["code_commit"]==ex["code_commit"]
            and r["request_sha256"]==k and ex["returncode"]==1 and not ex["timed_out"] and not ex["stopped"]
            and r["stages"]["transfer"]["state"]=="network_pending" and r["revision"]==REV,
            "not a failed transfer")
    idx,prev=q.evidence(root,MODEL)
    require(prev["checkpoint"]==REPO and idx["index_sha256"]==INDEX and idx["bytes"]==TOTAL
            and idx["revision"]==REV and idx["tensor_count"]==775,"pinned index mismatch")
    return idx,prev


def inventory(doc,idx,index):
    require(doc["id"]==REPO and doc["sha"]==REV and audit.digest(index)==INDEX,"metadata identity")
    listing={v["rfilename"]:v for v in doc["siblings"]}
    require(len(listing)==len(doc["siblings"]) and snap._shards(index)==idx["filenames"],"index mismatch")
    names=snap._manifest(MODEL,listing,lambda:index)
    rows={}
    for k in names:
        item=listing[k]
        lfs=item.get("lfs")
        sha=(lfs.get("sha256") or lfs.get("oid")) if lfs else item["blobId"]
        n=item["size"]
        require(re.fullmatch("[A-Za-z0-9_.-]+",k) and type(n) is int and n>=0
                and re.fullmatch("[a-f0-9]{64}" if lfs else "[a-f0-9]{40}",sha)
                and (k not in idx["filenames"] or (lfs and lfs["size"]==n)),"bad file metadata")
        rows[k]=(n,sha)
    require(sum(v[0] for v in rows.values())==TOTAL and len(idx["filenames"])==4,"wrong size")
    return rows


def valid(p,n,oid):
    if not p.is_file() or p.is_symlink() or p.stat().st_size!=n:
        return False
    h=hashlib.sha256() if len(oid)==64 else hashlib.sha1(("blob %d\0"%n).encode())
    with p.open("rb") as f:
        for data in iter(lambda:f.read(8<<20),b""):
            h.update(data)
    return h.hexdigest()==oid


def fetch(b,url,dst,size,done,key,metadata=False):
    require(url.startswith(ORIGIN+"/") and not dst.is_symlink() and not dst.exists(),"invalid destination")
    part=dst.with_suffix(dst.suffix+".part")
    require(not part.exists() and not part.is_symlink(),"unexpected partial file")
    for attempt in range(1,4):
        b.old.check()
        remaining=int(b.old.deadline()-time.time())
        require(remaining>15 and shutil.disk_usage(dst.parent).free>10*q.GIB,"reserve")
        offset=part.stat().st_size if part.exists() else 0
        require(0<=offset<size,"partial overflow")
        # Keep the site's configured HTTPS proxy and certificate verification.
        # Only public, immutable HF URLs. No bearer, netrc, curlrc or cookie jar.
        cmd=[CURL,"-q","-4","--silent","--fail","--location","--proto","=https","--proto-redir","=https",
             "--max-redirs","7","--connect-timeout","30","--max-time",str(min(remaining-5,85 if metadata else 1200)),
             "--speed-time","100","--speed-limit","1024","--max-filesize",str(size),
             "--output",str(part),"--write-out","%{http_code}"]
        if offset:cmd+=["--continue-at","-"]
        cmd.append(url)
        def stamp(code=None,http=None):
            amount=0 if metadata or not part.exists() else part.stat().st_size
            b.emit("qwen","progress",dict(job_id=b.JOB.name,phase="transfer",timestamp=time.time(),
                   item=key,cache_bytes=done+amount,planned_bytes=TOTAL,attempt=attempt,curl=code,http=http))
        stamp()
        with subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as p:
            try:
                while True:
                    try:
                        data,_=p.communicate(timeout=22)
                        break
                    except subprocess.TimeoutExpired:
                        b.old.check()
                        stamp()
            finally:
                if p.poll() is None:p.kill();p.wait()
        http=data.decode("ascii","replace")[:3]
        stamp(p.returncode,http)
        actual=part.stat().st_size if part.exists() else 0
        if p.returncode==0 and http==("206" if offset else "200") and (actual==size or (metadata and 0<actual<size)):
            part.rename(dst)
            return
        require(http not in ("401","403","404","429") and p.returncode not in (51,60),
                "endpoint declined or certificate check failed")
        if metadata and actual:raise ValueError("partial metadata")
        if attempt<3:time.sleep(5*attempt)
    raise TimeoutError("public transfer incomplete")


def transfer():
    w=prep.configure()
    b=w.b
    n=MODEL
    idx,prev=predecessor(w.ROOT)
    repo,rev,history=snap._identity(w,n)
    require(repo==REPO and rev==REV and history and os.environ["CUDA_VISIBLE_DEVICES"]==""
            and os.getenv("HF_ENDPOINT",ORIGIN).rstrip("/")==ORIGIN
            and not any(os.getenv(k,"").upper() in ("1","TRUE","YES","ON") for k in
                        ("HF_HUB_OFFLINE","ET_CACHE_ONLY","TRANSFORMERS_OFFLINE")),"repository or mode drift")
    source=snap._roots(w,repo)[0]
    index=(w.ROOT/q.layout.INDEX_JOB/"index-cache"/source.name/"snapshots"/rev/snap.INDEX).read_bytes()
    store=b.JOB/"pinned-access"
    folder=store/"snapshot"
    folder.mkdir(parents=True)
    require(shutil.disk_usage(folder).free>TOTAL+10*q.GIB,"insufficient storage")
    catalog=store/"metadata.json"
    cached=None
    revision=int(b.JOB.name.split("-r")[-1])
    prior=None
    if revision>=2:
        import nice_et42_qwen_stream as stream
        cached,raw=stream.prior(w.ROOT,PREFIX+"r1",REV,REPO)
        if revision>2:
            code={3:stream.FIRST_CODE,4:stream.SECOND_CODE}.get(revision,os.environ["COTS_GIT_COMMIT"])
            prior=stream.closed_transfer(w.ROOT,PREFIX+"r"+str(revision-1),code,REV,REPO)
        catalog.write_bytes(raw)
    else:
        fetch(b,ORIGIN+"/api/models/"+REPO+"/revision/"+REV+"?blobs=true",catalog,4<<20,0,"metadata",True)
    rows=inventory(json.loads(catalog.read_bytes(),object_pairs_hook=snap._unique),idx,index)
    b.emit("qwen","inventory",dict(revision=REV,files={k:dict(size=rows[k][0],sha256=rows[k][1]) for k in idx["filenames"]}))
    if prior:
        require(b.sha(b.ART/"qwen_inventory.json")==stream.EXPECTED_INVENTORY,"shard manifest drift")
    completed=0
    reused=[]
    for k,(size,oid) in sorted(rows.items(),key=lambda kv:(kv[1][0],kv[0])):
        b.old.check()
        dest=folder/k
        src=source/"blobs"/oid
        if prior and (prior/k).exists():
            require(valid(prior/k,size,oid),"closed transfer digest mismatch")
            shutil.copyfile(prior/k,dest)
            reused.append(k)
        elif cached and valid(cached/"snapshot"/k,size,oid):
            shutil.copyfile(cached/"snapshot"/k,dest)
            reused.append(k)
        elif valid(src,size,oid):
            shutil.copyfile(src,dest)
            reused.append(k)
        elif k==snap.INDEX:
            dest.write_bytes(index)
        elif cached:
            require(k in idx["filenames"],"missing prior verified metadata file")
            partial=prior/(k+".incomplete") if prior else None
            stream.download(b,ORIGIN+"/"+REPO+"/resolve/"+REV+"/"+k,dest,size,oid,completed,TOTAL,partial)
        else:
            fetch(b,ORIGIN+"/"+REPO+"/resolve/"+REV+"/"+k,dest,size,completed,k)
        require(valid(dest,size,oid),"integrity check failed for "+k)
        completed+=size
        if k in idx["filenames"]:
            b.emit("qwen","shard_"+str(idx["filenames"].index(k)+1),dict(
                job_id=b.JOB.name,file=k,bytes=size,sha256=oid,revision=REV,reused=k in reused))
        b.emit("qwen","progress",dict(job_id=b.JOB.name,timestamp=time.time(),phase="verified_file",
               item=k,cache_bytes=completed,planned_bytes=TOTAL))
    hashes={k:b.sha(folder/k) for k in rows}
    require(hashes["config.json"]==CONFIG and hashes[snap.INDEX]==INDEX
            and all(hashes[k]==rows[k][1] for k in idx["filenames"]),"content drift")
    meta=dict(repo=REPO,revision=rev,files=hashes,path=str(folder))
    mode="official_public_isolated"
    q.check_snapshot(n, meta, idx, prev)
    snapshot = prep.diagnostic_path(n)/"snapshot.json"
    b.atom(snapshot, meta)
    # Freeze exactly the historical raw-text prefix before switching runtimes.
    b.offline()
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    frozen = b.A31/"benchmark-cache"
    ref = b.read(frozen/"reference_path.json")
    text = "\n\n".join(load_from_disk(str(frozen/"wikitext_frozen"))["text"])
    tokenizer = AutoTokenizer.from_pretrained(ref["path"], local_files_only=True, trust_remote_code=False)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    require(b.old.digest(tokens["input_ids"][:8192]) == b.large.QWEN_HASH, "frozen reference drift")
    common = text[:tokens["offset_mapping"][8191][1]].encode()
    (snapshot.parent/"prefix.txt").write_bytes(common)
    return dict(reused=reused,shard_hashes={k:hashes[k] for k in idx["filenames"]},state="prepared", mode=mode, revision=rev, bytes=idx["bytes"],
                shards=idx["shards"], files_sha256=b.digest(meta["files"]),
                snapshot_sha256=b.sha(snapshot), text_sha256=hashlib.sha256(common).hexdigest(),
                dataset_fingerprint=ref["dataset_fingerprint"], reference_sha256=b.large.QWEN_HASH)


def main():
    import nice_plan_b_v12 as b
    import nice_plan_b_v12_shards36_40 as old
    job,art=b.JOB,b.ART
    req,token=audit.request(job)
    require(re.fullmatch(PREFIX+r"r[1-9][0-9]*",job.name) and job.name==os.environ["COTS_JOB_ID"]
            and art.resolve()==(job/"artifacts").resolve() and req["code_commit"]==os.environ["COTS_GIT_COMMIT"]
            and req["args"]==["validation/nice_et42_qwen9.py"] and req["entrypoint"]=="scripts/cuda_venv_exec.py",
            "bad 9B job identity")
    if sys.argv[1:2]==["--child"]:
        phase=sys.argv[2]
        result=dict(state="blocked",formal_rows_added=0)
        try:
            if phase=="transfer":result.update(transfer())
            elif phase=="stage":q.baseline(MODEL,result)
            else:raise ValueError("unknown phase")
        except Exception as e:
            result.update(prep.diagnostics(e))
            if isinstance(e,TimeoutError):result["state"]="network_pending"
        b.emit(MODEL,phase,result)
        return 0
    require(len(sys.argv)==1,"bad arguments")
    doc=dict(job_id=job.name,request_sha256=token,code_commit=req["code_commit"],passed=False,
             model=MODEL,checkpoint=REPO,revision=REV,planned_bytes=TOTAL,protocol="ET38-fixed-recurrence",
             scope="isolated_diagnostics",formal_rows_added=0,new_candidate_rows=0,architecture_rows_added=0,stages={})
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock,tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require(MODEL in prep.gate(job.parent)["outstanding"],"scope drift")
            predecessor(job.parent)
            for k in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HUGGINGFACE_HUB_TOKEN","HF_TOKEN_PATH"):
                os.environ.pop(k,None)
            os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1")
            def child(phase,timeout):
                env=old.environment(MODEL,time.time()+timeout-20,tmp,phase=="transfer")
                file=art/(MODEL+"_"+phase+".json")
                require(not file.exists(),"repeat child")
                p=subprocess.run([str(old.PY),"-B","-u",str(Path(__file__).resolve()),"--child",phase],
                            env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=timeout)
                require(p.returncode==0 and file.is_file(),"missing child receipt")
                return audit.read(file)
            def status(phase):
                b.emit("qwen","status",dict(job_id=job.name,phase=phase,timestamp=time.time()))
            status("transfer")
            doc["stages"]["transfer"]=child("transfer",min(req["timeout_sec"]-1200,19200))
            require(doc["stages"]["transfer"]["state"]=="prepared","transfer incomplete")
            status("dependencies")
            q.layout.prepare_dependencies(job,art)
            status("baseline")
            doc["stages"][MODEL]=child("stage",710)
            doc["passed"]=doc["stages"][MODEL]["state"]=="baseline_verified"
    except Exception as exc:
        doc["error"]=prep.diagnostics(exc)
    finally:
        doc.update(timestamp=time.time(),phase="finished")
        b.emit("qwen","report",doc)
        b.emit("qwen","status",dict(job_id=job.name,phase="finished",timestamp=doc["timestamp"]))
    return int(not doc["passed"])


if __name__=="__main__":
    raise SystemExit(main())
