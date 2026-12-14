#!/usr/bin/env python3
"""Independent ET research archive. Read-only sources, no REST outbox deletion."""
import argparse,base64,collections,csv,fcntl,hashlib,io,json,math,os,re,shutil,statistics,subprocess,tempfile,time
from pathlib import Path

VERSION="0.1.2"
BRANCH="workstation-et-archive"
REF="refs/bridge-recovery/et-archive-v01"
CHUNK=512*1024
BATCH_BYTES=8*1024*1024
BATCH_FILES=64
SEED_VERSION="B-v1.2-20261203"
BLOCK_RE=re.compile(r"s(\d{3})_b(\d{2})\.jsonl$")
ET_JOB=re.compile(r"nice-(?:weight-variation-|error-tolerance-|et-)")
SAFE_META=re.compile(r"(?:identity|summary|baseline|ready|floor_only|checkpoint|pin|candidate_identity|resume_audit|shard_completion|resume_manifest|priority_policy|repair_manifest|dependency_status|scheduler_status|shard[0-9]+_validation_status|candidate_lineage|detection_pilot_status|repair_policy_review|pending_adapter_inventory|extension_eligibility|experiment_plan|plan|[A-Za-z0-9_-]+_(?:summary|baseline|manifest|ready|checkpoint|pin|floor_only|pilot_identity|pilot_summary|parameter_audit|timm_candidates|admission|admission_final|candidate_identity|candidate_ready|candidate_baseline|candidate_summary|candidate_floor_only|fp32_diagnostic|parameter_policy|prepare_final|compute_final|tokenizer_preflight))\.json$")
def sha(x):return hashlib.sha256(x).hexdigest()
def encode(x):return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
def strict_json(x):
    def bad(v):raise ValueError("nonfinite JSON constant")
    return json.loads(x,parse_constant=bad)
def read_json(p):
    try:return strict_json(p.read_bytes())
    except (OSError,ValueError,UnicodeError):return None
def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+".tmp")
    with t.open("wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def digest(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def seed(*x):return int(digest([SEED_VERSION,*x])[:15],16)
def safe_name(n):return re.fullmatch(r"[A-Za-z0-9_.-]+",n) is not None and n not in (".","..")
def selected(p):return p.suffix==".jsonl" or SAFE_META.fullmatch(p.name) is not None
def sources(root):
    jobs=root/"jobs"
    # Persistent stores are authoritative; artifact copies are retained separately.
    for store,kind in (("nice-et-b-v12-store","B1.2"),("nice-et-b-v11-store","B1.1")):
        base=jobs/store
        if not base.is_dir():continue
        p=base/"identity.json"
        if p.is_file() and not p.is_symlink():yield p,kind,"metadata"
        for model in sorted((base/"models").glob("*")):
            if not model.is_dir() or model.is_symlink():continue
            for f in sorted(model.iterdir()):
                if f.is_file() and not f.is_symlink() and selected(f):
                    yield f,kind,"authoritative" if BLOCK_RE.fullmatch(f.name) else "metadata"
    for job in sorted(jobs.glob("nice-*")):
        if not job.is_dir() or job.is_symlink() or not ET_JOB.match(job.name):continue
        if job.name in ("nice-et-b-v12-store","nice-et-b-v11-store"):continue
        for store in ("candidate-store","repair-store"):
            for model in sorted((job/store/"models").glob("*")):
                if not model.is_dir() or model.is_symlink():continue
                for f in sorted(model.iterdir()):
                    if f.is_file() and not f.is_symlink() and selected(f):
                        yield f,"candidate:"+job.name,"candidate" if BLOCK_RE.fullmatch(f.name) else "metadata"
        art=job/"artifacts"
        if not art.is_dir() or art.is_symlink():continue
        for f in sorted(art.iterdir()):
            if not f.is_file() or f.is_symlink() or not selected(f):continue
            if f.name.endswith("_pilot.jsonl"):kind,role="NMS:"+job.name,"paired"
            elif f.name.endswith("_raw.jsonl") and job.name.startswith("nice-weight-variation-"):
                kind,role=("RMS:" if "rms" in job.name.lower() or "rms" in f.name.lower() else "A:")+job.name,"historical"
            else:kind,role="artifact:"+job.name,"artifact_copy" if f.suffix==".jsonl" else "metadata"
            yield f,kind,role
def capture(p):
    # One fixed prefix from the same opened inode; concurrent appends are not consumed.
    with p.open("rb") as f:
        st=os.fstat(f.fileno());data=f.read(st.st_size)
    if len(data)!=st.st_size:raise OSError("source truncated during capture")
    trailing=0
    if p.suffix==".jsonl" and data and not data.endswith(b"\n"):
        i=data.rfind(b"\n")+1;trailing=len(data)-i;data=data[:i]
    return data,st.st_size,trailing,st.st_mtime
def quant(v,p):
    i=(len(v)-1)*p;j=int(i)
    return v[j]+(v[min(j+1,len(v)-1)]-v[j])*(i-j)
class Aggregate:
    def __init__(self):
        self.groups={};self.issues=[];self.issue_count=0
    def issue(self,source,reason):
        self.issue_count+=1
        if len(self.issues)<300:self.issues.append({"source":source,"reason":reason})
    def add(self,kind,role,source,rows,base,model_hint):
        for row in rows:
            try:
                if not isinstance(row,dict):raise ValueError("row is not object")
                if role=="paired":
                    n=model_hint;a=int(row["sigma"]);k=int(row["trial"])
                    g=self.groups.setdefault((kind,n,a),{"paired":{},"source_role":role})
                    if k in g["paired"]:raise ValueError("duplicate paired trial")
                    g["paired"][k]=row
                    continue
                n=str(row.get("model",model_hint));a=int(row["sigma_pct"])
                k=int(row.get("trial_id",row.get("trial")))
                score=float(row["score"])
                b=float(row.get("baseline_score",row.get("baseline_subset",base.get("subset",0))))
                if not math.isfinite(score) or not math.isfinite(b) or b<=0 or score<0:raise ValueError("invalid score or baseline")
                v=float(row.get("retention",score/b))
                if not math.isfinite(v) or not math.isclose(v,score/b,rel_tol=1e-10,abs_tol=1e-12):raise ValueError("retention mismatch")
                if role in ("authoritative","candidate"):
                    m=BLOCK_RE.fullmatch(Path(source).name)
                    if not m or int(m[1])!=a or int(m[2])!=k//100 or not 0<=k<1000:
                        raise ValueError("block/level/trial mismatch")
                    if n!=model_hint or row.get("experiment")!=("B1.1" if kind=="B1.1" else "B1.2"):
                        raise ValueError("model/protocol mismatch")
                    for field in ("mask_sha256","manifest_sha256","model_state_sha256"):
                        if not base.get(field) or row.get(field)!=base[field]:raise ValueError("baseline provenance mismatch:"+field)
                    if float(base.get("subset",-1))!=b:raise ValueError("baseline mismatch")
                    if kind!="B1.1" and (row.get("seed_weight")!=seed(n,a,k,"w") or row.get("seed_bias")!=seed(n,a,k,"b")):
                        raise ValueError("seed mismatch")
                g=self.groups.setdefault((kind,n,a),{"rows":{},"baseline":b,"source_role":role})
                if g["baseline"]!=b:raise ValueError("mixed baselines")
                if k in g["rows"]:raise ValueError("duplicate trial id in source protocol")
                g["rows"][k]=(v,score,row.get("status","ok")!="ok")
            except (ValueError,TypeError,KeyError,OverflowError) as exc:
                self.issue(source,str(exc))
    def summary(self):
        out=[];pairs=[]
        for (kind,n,a),g in sorted(self.groups.items()):
            if "paired" in g:
                r=list(g["paired"].values());good=[x for x in r if x.get("status")=="ok" and "reference" in x.get("variants",{})]
                for variant in sorted(set(k for x in good for k in x["variants"])):
                    p=[(x["variants"]["reference"],x["variants"][variant]) for x in good if variant in x["variants"]]
                    times=[float(x["nms_sec"])/float(y["nms_sec"]) for x,y in p if float(y["nms_sec"])>0]
                    pairs.append({"protocol":kind,"model":n,"sigma_pct":a,"variant":variant,"n":len(r),"paired_finite":len(p),
                        "max_abs_map_delta":max((abs(float(x["score"])-float(y["score"])) for x,y in p),default=None),
                        "identical_detections":sum(bool(y.get("identical_detections")) for _,y in p),
                        "reference_timeouts":sum(bool(x.get("timeout_warning")) for x,_ in p),
                        "variant_timeouts":sum(bool(y.get("timeout_warning")) for _,y in p),
                        "median_nms_speedup":statistics.median(times) if times else None})
                continue
            values=list(g["rows"].values());v=sorted(x[0] for x in values);N=len(v)
            if not N:continue
            target=1000 if g["source_role"] in ("authoritative","candidate") else None
            out.append({"protocol":kind,"model":n,"sigma_pct":a,"n":N,"expected":target,
                "complete":N==target and set(g["rows"])==set(range(target)) if target else None,
                "baseline":g["baseline"],"minimum_score":min(x[1] for x in values),
                "minimum_retention":v[0],"mean_retention":statistics.mean(v),
                "median_retention":statistics.median(v),"std_retention":statistics.stdev(v) if N>1 else 0.,
                "p001":quant(v,.001),"p01":quant(v,.01),"p05":quant(v,.05),"p95":quant(v,.95),
                "numeric_or_other_failures":sum(x[2] for x in values),
                **{"yield_ge_"+str(t):sum(x>=t/100 for x in v)/N for t in (50,70,80,90,95,99)}})
        return out,pairs
def csv_bytes(rows):
    if not rows:return b""
    buf=io.StringIO(newline="")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    w=csv.DictWriter(buf,fieldnames=fields);w.writeheader();w.writerows(rows)
    return buf.getvalue().encode()
def archive(root,stage):
    ag=Aggregate();entries=[];objects={};started=time.time();baseline_cache={}
    def add_file(logical,kind,role,data,observed,tail,mtime):
        chunks=[]
        for i in range(0,len(data),CHUNK):
            part=data[i:i+CHUNK];h=sha(part);key="archive/objects/"+h[:2]+"/"+h
            if key not in objects:
                p=stage/"objects"/h[:2]/h;atomic(p,part);objects[key]=p
            chunks.append({"sha256":h,"bytes":len(part),"path":key})
        entries.append({"source":logical,"protocol":kind,"role":role,"sha256":sha(data),
             "bytes":len(data),"observed_bytes":observed,"omitted_incomplete_tail_bytes":tail,
             "mtime":mtime,"chunks":chunks})
    for p,kind,role in sources(root):
        logical=str(p.relative_to(root))
        try:data,size,tail,mtime=capture(p)
        except OSError as exc:ag.issue(logical,type(exc).__name__);continue
        add_file(logical,kind,role,data,size,tail,mtime)
        if p.suffix==".json":
            try:strict_json(data)
            except (ValueError,UnicodeError):ag.issue(logical,"invalid JSON metadata")
            continue
        rows=[]
        for i,line in enumerate(data.splitlines(),1):
            if not line.strip():continue
            try:rows.append(strict_json(line))
            except (ValueError,UnicodeError):ag.issue(logical,"invalid complete JSONL line "+str(i))
        entries[-1]["parsed_rows"]=len(rows)
        if role not in ("authoritative","candidate","historical","paired"):continue
        n=p.parent.name if role in ("authoritative","candidate") else p.name.removesuffix("_pilot.jsonl").removesuffix("_raw.jsonl")
        bf=p.parent/"baseline.json" if role in ("authoritative","candidate") else p.parent/(n+"_baseline.json")
        if bf not in baseline_cache:baseline_cache[bf]=read_json(bf) or {}
        ag.add(kind,role,logical,rows,baseline_cache[bf],n)
    # Snapshot pending research artifact publications independently. Never replay/delete queue.
    pending=[];outbox=root/"state/outbox_v06"
    for p in sorted(outbox.glob("*.json")):
        try:
            r=strict_json(p.read_bytes());dest=r["path"];h=r["sha256"]
            parts=dest.split("/")
            if not isinstance(dest,str) or not all(safe_name(x) for x in parts):raise ValueError("unsafe destination")
            rec={"remote_path":dest,"sha256":h,"queued_at":r.get("queued_at"),"archived":False}
            if len(parts)==4 and parts[:2]==["remote","artifacts"] and ET_JOB.match(parts[2]) and selected(Path(parts[3])):
                data=base64.b64decode(r["data_b64"],validate=True)
                if sha(data)!=h:raise ValueError("outbox payload hash mismatch")
                add_file("pending-publication/"+dest,"REST-pending","artifact_copy",data,len(data),0,p.stat().st_mtime)
                rec["archived"]=True
            pending.append(rec)
        except (OSError,ValueError,TypeError,KeyError) as exc:ag.issue("outbox/"+p.name,type(exc).__name__)
    groups,pairs=ag.summary()
    formal=[r for r in groups if r["protocol"]=="B1.2"]
    idx={(r["model"],str(r["sigma_pct"])):r for r in formal}
    for p in (root/"jobs/nice-et-b-v12-store/models").glob("*/summary.json"):
        saved=read_json(p)
        if not isinstance(saved,dict):continue
        for level,ref in saved.get("levels",{}).items():
            if not ref.get("complete"):continue
            row=idx.get((p.parent.name,level))
            if not row or not row["complete"] or row["n"]!=ref["n"] or not math.isclose(row["minimum_retention"],ref["normalized_minimum"],rel_tol=1e-12,abs_tol=1e-12):
                ag.issue(str(p.relative_to(root)),"completed group does not match raw ledger: "+level)
    formal_count=sum(r["n"] for r in formal)
    completed_levels=sum(bool(r["complete"]) for r in formal)
    levels=collections.defaultdict(set)
    for r in formal:
        if r["complete"]:levels[r["model"]].add(r["sigma_pct"])
    base_models=sum(set((10,20,30,40,50))<=a for a in levels.values())
    previous=[]
    for job in (root/"jobs").glob("nice-error-tolerance-*"):
        p=job/"artifacts/shard_completion.json";d=read_json(p)
        if isinstance(d,dict) and isinstance(d.get("formal_rows"),int):
            previous.append((d.get("timestamp",0),d["formal_rows"],job.name))
    last=max(previous,default=None)
    if last and formal_count<last[1]:ag.issue("B1.2","raw ledger count below latest completion")
    protocols=dict(collections.Counter({}))
    for r in groups:protocols[r["protocol"]]=protocols.get(r["protocol"],0)+r["n"]
    audit={"issue_count":ag.issue_count,"issues":ag.issues,"formal_B12_rows":formal_count,
           "formal_B12_complete_groups":completed_levels,"formal_B12_complete_base_models":base_models,
           "latest_local_completion":last,"counts_by_protocol_not_pooled":protocols,
           "pending_outbox_records_seen":len(pending),"pending_research_payloads_archived":sum(x["archived"] for x in pending),
           "snapshot_start":started,"snapshot_end":time.time(),
           "snapshot_semantics":"per-file fixed prefix, not a global atomic snapshot; live tails may be omitted",
           "note":"A runs may overlap/resume; artifact copies and pending publications never counted as formal trials"}
    manifest={"version":VERSION,"files":entries,"pending_outbox_inventory":pending,
              "audit":audit,"unique_chunks":len(objects)}
    outputs={"archive/latest/manifest.json":encode(manifest),"archive/latest/audit.json":encode(audit),
             "archive/latest/groups.json":encode(groups),"archive/latest/groups.csv":csv_bytes(groups),
             "archive/latest/nms_pairs.json":encode(pairs),"archive/latest/nms_pairs.csv":csv_bytes(pairs)}
    # Manifest itself may exceed the Contents API size limit; publish a small pointer plus
    # chunked manifest under ordinary content addressing, and retain the complete Git file.
    manifest_bytes=outputs["archive/latest/manifest.json"];manifest_parts=[]
    for i in range(0,len(manifest_bytes),CHUNK):
        part=manifest_bytes[i:i+CHUNK];h=sha(part);key="archive/objects/"+h[:2]+"/"+h
        if key not in objects:
            p=stage/"objects"/h[:2]/h;atomic(p,part);objects[key]=p
        manifest_parts.append({"path":key,"sha256":h,"bytes":len(part)})
    outputs["archive/latest/index.json"]=encode({"version":VERSION,"manifest_sha256":sha(manifest_bytes),
         "manifest_bytes":len(manifest_bytes),"manifest_parts":manifest_parts,
         "audit_sha256":sha(outputs["archive/latest/audit.json"]),
         "groups_sha256":sha(outputs["archive/latest/groups.csv"]),
         "nms_pairs_sha256":sha(outputs["archive/latest/nms_pairs.csv"]),
         "formal_B12_rows":formal_count,"audit_pass":ag.issue_count==0,
         "file_count":len(entries),"snapshot_end":audit["snapshot_end"]})
    return objects,outputs,audit
class GitError(RuntimeError):pass
class RetryableGitError(GitError):pass
class Publisher:
    def __init__(self,mirror,stage):
        self.mirror=mirror;self.stage=stage;self.env=os.environ.copy()
        self.env.update(GIT_TERMINAL_PROMPT="0",GIT_AUTHOR_NAME="COTS ET Archive",GIT_AUTHOR_EMAIL="bridge@localhost",
                        GIT_COMMITTER_NAME="COTS ET Archive",GIT_COMMITTER_EMAIL="bridge@localhost")
        for k in list(self.env):
            if k.startswith("GIT_TRACE") or k in ("GIT_CURL_VERBOSE","GIT_INDEX_FILE") or k.lower() in ("http_proxy","https_proxy","all_proxy","no_proxy"):self.env.pop(k)
    def git(self,args,data=None,env=None,timeout=180,allow=()):
        remote=args[0] in ("ls-remote","fetch","push")
        # Explicit direct Git transport for this publisher only; retain authentication and TLS verification.
        cmd=["git","-C",str(self.mirror)]
        if remote:cmd+=["-c","http.proxy=","-c","remote.origin.proxy="]
        try:
            p=subprocess.run(cmd+args,input=data,env=env or self.env,
                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
        except subprocess.TimeoutExpired:
            if remote:raise RetryableGitError(args[0]+": timeout") from None
            raise
        if p.returncode and p.returncode not in allow:
            # Classify, never disclose actual stderr (may contain credentials).
            err=p.stderr.lower()
            auth=any(x in err for x in (b"authentication failed",b"invalid username",b"permission denied",b"could not read username",b"403",b"401",b"repository not found"))
            tls=any(x in err for x in (b"certificate verification",b"ssl certificate problem",b"server certificate verification"))
            if remote and not (auth or tls):
                category="non-fast-forward" if b"non-fast-forward" in err or b"fetch first" in err else "transport_or_remote"
                raise RetryableGitError(args[0]+": "+category+" (exit "+str(p.returncode)+")")
            raise GitError(args[0]+": "+("authentication_or_access" if auth else "certificate" if tls else "local_git")+" (exit "+str(p.returncode)+")")
        return p.stdout.strip(),p.returncode
    def parent(self):
        raw,rc=self.git(["ls-remote","--exit-code","origin","refs/heads/"+BRANCH],allow=(2,))
        if rc==2:return None
        if not raw:raise GitError("empty remote branch response")
        self.git(["fetch","--no-tags","--no-write-fetch-head","origin","refs/heads/"+BRANCH+":"+REF])
        return self.git(["rev-parse",REF])[0].decode()
    def tree(self,parent):
        if not parent:return {}
        raw=self.git(["ls-tree","-rz",parent])[0]
        d={}
        for line in raw.split(b"\0"):
            if not line:continue
            meta,path=line.split(b"\t",1);mode,typ,oid=meta.split()
            if typ==b"blob":d[path.decode()]=oid.decode()
        return d
    def blob(self,data):
        return self.git(["hash-object","-w","--stdin"],data)[0].decode()
    def commit(self,parent,changes,message):
        with tempfile.TemporaryDirectory(prefix="et-index-",dir=self.stage) as td:
            env=dict(self.env,GIT_INDEX_FILE=str(Path(td)/"index"))
            self.git(["read-tree",parent] if parent else ["read-tree","--empty"],env=env)
            records=b"".join(("100644 "+oid+"\t"+path).encode()+b"\0" for path,oid in changes.items())
            self.git(["update-index","-z","--index-info"],records,env)
            tree=self.git(["write-tree"],env=env)[0].decode()
            args=["commit-tree",tree]+(["-p",parent] if parent else [])+["-m",message]
            commit=self.git(args,env=env)[0].decode()
            # Normal fast-forward only. A rejected push aborts without changing the queue.
            self.git(["push","origin",commit+":refs/heads/"+BRANCH],timeout=240)
            return commit
    def sync(self,objects,outputs):
        parent=self.parent();remote=self.tree(parent);needed={};sizes={}
        for path,p in objects.items():
            data=p.read_bytes();expected=path.rsplit("/",1)[-1]
            if sha(data)!=expected:raise GitError("local chunk hash mismatch")
            oid=self.blob(data);needed[path]=oid;sizes[path]=len(data)
        missing={k:v for k,v in needed.items() if remote.get(k)!=v}
        batch={};nbytes=0;total=len(missing);done=0
        for path,oid in sorted(missing.items()):
            batch[path]=oid;nbytes+=sizes[path]
            if nbytes>=BATCH_BYTES or len(batch)>=BATCH_FILES:
                parent=self.commit(parent,batch,"ET archive content batch")
                done+=len(batch);print("BATCH_PUSH",done,"/",total,flush=True);batch={};nbytes=0
        if batch:
            parent=self.commit(parent,batch,"ET archive content batch");done+=len(batch)
            print("BATCH_PUSH",done,"/",total,flush=True)
        # Independently fetch remote tree and confirm every referenced content object.
        parent=self.parent();remote=self.tree(parent)
        if any(remote.get(k)!=v for k,v in needed.items()):raise GitError("remote object verification failed")
        meta={k:self.blob(v) for k,v in outputs.items()}
        changes={k:v for k,v in meta.items() if remote.get(k)!=v}
        if changes:parent=self.commit(parent,changes,"ET archive verified snapshot and summaries")
        final=self.parent();remote=self.tree(final)
        if any(remote.get(k)!=v for k,v in {**needed,**meta}.items()):raise GitError("remote manifest verification failed")
        return final,done,total
def sync_with_retry(pub,objects,outputs,on_retry=None,delays=(10,20,40,60,90,120)):
    # Retry at whole-sync boundary, not blindly replaying an uncertain push.
    # Each attempt re-reads remote HEAD and verifies existing content before continuing.
    for attempt in range(len(delays)+1):
        try:return pub.sync(objects,outputs)
        except RetryableGitError as exc:
            if attempt==len(delays):raise
            delay=delays[attempt]
            print("BATCH_RETRY",attempt+1,"/",len(delays),"delay",delay,"s",str(exc),flush=True)
            if on_retry:on_retry(attempt+1,delay,str(exc))
            time.sleep(delay)
def self_test():
    # Synthetic authoritative fixture, duplicate test, fixed-prefix and local bare-Git test.
    with tempfile.TemporaryDirectory() as td:
        r=Path(td);root=r/"root";p=root/"jobs/nice-et-b-v12-store/models/toy";p.mkdir(parents=True)
        base={"subset":.8,"mask_sha256":"m","manifest_sha256":"d","model_state_sha256":"w"}
        atomic(p/"baseline.json",encode(base))
        rows=[]
        for k,score in enumerate((.8,.4)):
            rows.append(dict(model="toy",experiment="B1.2",sigma_pct=10,trial_id=k,score=score,retention=score/.8,
                 baseline_score=.8,seed_weight=seed("toy",10,k,"w"),seed_bias=seed("toy",10,k,"b"),
                 mask_sha256="m",manifest_sha256="d",model_state_sha256="w",status="ok"))
        atomic(p/"s010_b00.jsonl",b"".join(json.dumps(x).encode()+b"\n" for x in rows)+b'{"incomplete":')
        stage=r/"stage";stage.mkdir()
        objs,outputs,audit=archive(root,stage)
        assert audit["formal_B12_rows"]==2 and audit["issue_count"]==0
        g=strict_json(outputs["archive/latest/groups.json"])[0]
        assert g["minimum_retention"]==.5 and g["mean_retention"]==.75
        ag=Aggregate();ag.add("B1.2","authoritative","s010_b00.jsonl",rows+rows,base,"toy")
        assert ag.issue_count==2
        bare=r/"remote.git";mirror=r/"mirror"
        subprocess.run(["git","init","--bare",str(bare)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        subprocess.run(["git","init",str(mirror)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        subprocess.run(["git","-C",str(mirror),"remote","add","origin",str(bare)],check=True)
        pub=Publisher(mirror,stage);commit,done,total=pub.sync(objs,outputs)
        assert done==total and total>0
        commit2,done2,total2=pub.sync(objs,outputs)
        assert commit2==commit and done2==total2==0
        original=pub.sync;calls=[]
        def transient(objects,outputs):
            calls.append(1)
            if len(calls)==1:raise RetryableGitError("synthetic transport failure")
            return original(objects,outputs)
        pub.sync=transient
        c3,d3,t3=sync_with_retry(pub,objs,outputs,delays=(0,))
        assert len(calls)==2 and c3==commit and d3==t3==0
        print("SELF_TEST_PASS: prefix, statistics, duplicate detection, batch push, remote verification, idempotence, retry recovery",flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("/var/lib/cots-lamcts"))
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    if args.self_test:self_test();return 0
    root=args.root;state=root/"state/et-git-batch-v01";state.mkdir(parents=True,exist_ok=True)
    if not (root/"jobs/nice-et-b-v12-store/identity.json").is_file():
        raise RuntimeError("authoritative B1.2 identity missing")
    with (state/"publisher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if shutil.disk_usage(state).free<2*1024**3:raise RuntimeError("less than 2 GiB free staging space")
        status={"version":VERSION,"phase":"capturing","timestamp":time.time(),"branch":BRANCH}
        atomic(state/"status.json",encode(status))
        try:
            with tempfile.TemporaryDirectory(prefix="snapshot-",dir=state) as td:
                stage=Path(td);objects,outputs,audit=archive(root,stage)
                for k,v in outputs.items():atomic(state/"latest"/Path(k).name,v)
                status.update(phase="captured",audit=audit,unique_chunks=len(objects),timestamp=time.time())
                atomic(state/"status.json",encode(status))
                print("CAPTURED",json.dumps(audit,ensure_ascii=False),flush=True)
                if args.dry_run:return 0
                status["phase"]="publishing";atomic(state/"status.json",encode(status))
                def retry_status(attempt,delay,reason):
                    status.update(phase="publishing_retry",retry_count=attempt,retry_delay_sec=delay,
                                  last_transport_error=reason,timestamp=time.time())
                    atomic(state/"status.json",encode(status))
                commit,done,total=sync_with_retry(Publisher(root/"repo",stage),objects,outputs,retry_status)
                status.update(phase="verified",commit=commit,uploaded_chunks=done,
                              missing_chunks_at_start=total,timestamp=time.time())
                atomic(state/"status.json",encode(status))
                print("BATCH_VERIFIED",commit,"formal rows",audit["formal_B12_rows"],"issues",audit["issue_count"],flush=True)
                return 0 if audit["issue_count"]==0 else 2
        except Exception as exc:
            status.update(phase="failed",error_type=type(exc).__name__,timestamp=time.time())
            atomic(state/"status.json",encode(status))
            print("BATCH_FAILED",type(exc).__name__,str(exc) if isinstance(exc,GitError) else "",flush=True)
            return 1
if __name__=="__main__":raise SystemExit(main())
