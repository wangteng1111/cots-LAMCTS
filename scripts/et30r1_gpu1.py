#!/usr/bin/env python3
"""Start a single, unprivileged, GPU-1-only Shard 30R1 run from the local Bridge mirror."""
import fcntl, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path("/var/lib/cots-lamcts")
REPO = ROOT/"repo"
JOBS = ROOT/"jobs"
PREV = JOBS/"nice-error-tolerance-plan-b-20261225-v12-adaptive-shard30"
CANON = JOBS/(PREV.name+"r1")
SIDE = JOBS/(PREV.name+"r1p")
BOOT = "scripts/et30r1_gpu1.py"
PIN30 = "0956fd1fca081d731d3fa2e465e9e6fea9e21e2c"
SOURCES = (
    "nice_et_parallel30r1", "nice_et_handoff30r1", "nice_et_worker3031", "nice_plan_b_v12_repair_shards30_31",
    "nice_et_hf_probe30r1", "nice_et_adapters30r1", "nice_et_cache30r1",
    "nice_plan_b_v12", "nice_plan_b_expansion_worker_v01", "nice_plan_b_shard20_retry_worker_v01",
    "nice_plan_b_repair_shard24_worker_v01", "nice_plan_b_readyfirst_shard19_worker_v01",
    "nice_et_campaign_extra_v01", "nice_et_shard25_datasets_v01", "nice_plan_b_v11_registry",
    "nice_weight_variation_plan_a2_v10", "nice_weight_variation_plan_a31_v10", "nice_weight_variation_plan_a3_v11",
)
FILES = (BOOT, "validation/et_pins26.json", *("validation/"+p+".py" for p in SOURCES))

def need(ok, why):
    if not ok: raise RuntimeError(why)

def git(*args):
    return subprocess.check_output(["/usr/bin/git","--no-replace-objects","-C",str(REPO),*args],timeout=15)

def smi(query):
    out = subprocess.check_output(["/usr/bin/nvidia-smi","--query-"+query,"--format=csv,noheader,nounits"],
                                  timeout=12, text=True)
    return [[p.strip() for p in row.split(",")] for row in out.splitlines() if row.strip()]

def read(path):
    return json.loads(path.read_bytes())

def write(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    os.replace(tmp,path)

def pinned(rev):
    need(re.fullmatch("[0-9a-f]{40}",rev),"expected exact code commit")
    git("merge-base","--is-ancestor",rev,"origin/main")
    for job in (CANON.name,PREV.name[:-2]+"31"):
        queue=json.loads(git("show","origin/main:remote/queue/"+job+".json"))
        need(queue["job_id"]==job and queue["code_commit"]==rev,"queue not synchronized with requested code")
    for jid in (PREV.name,CANON.name,SIDE.name):
        control="remote/control/"+jid+".json"
        if git("ls-tree","origin/main","--",control).strip():
            need(json.loads(git("show","origin/main:"+control)).get("action")!="stop","stop requested")

def active():
    need(not CANON.exists() and not (PREV/"worker-exit.json").exists(),"serial continuation already due")
    request=read(PREV/"worker-request.json")
    need(request["job_id"]==PREV.name and request["code_commit"]==PIN30,"unexpected parent")
    snap=read(PREV/"artifacts/scheduler_status.json")
    v=snap["validation"]
    need(-10<=time.time()-snap["timestamp"]<180 and snap["deadline"]>time.time()+1200,"stale or finishing parent")
    need(v["campaign_shard"]==30 and v["phase"]=="non_detection" and set(v["gpu"])=={"0"} and
         v["gpu"]["0"]["model"]=="whispermedium" and v["tasks"]["whispermedium"]["state"]=="running",
         "GPU 0 must still be running Whisper Medium alone")
    large=v["tasks"]["whisperlarge"]
    need(large["state"]=="completed_candidate_base" and large["candidate_rows"]==5000 and
         all(v["candidate_levels"]["whisperlarge"][str(a)]["n"]==1000 for a in (10,20,30,40,50)),
         "Whisper Large is not complete")
    need(all(v["tasks"][n]["candidate_rows"]==0 and v["tasks"][n]["state"]=="blocked_prepare"
             for n in ("levit","ast","mask2former","modernbert","wav2vec2","t5","siglip2")),
         "overlapping target detected")
    return snap["deadline"]-600

def verify_large():
    for a in (10,20,30,40,50):
        seen=set()
        for f in (PREV/"candidate-store/models/whisperlarge").glob("s%03d_b*.jsonl"%a):
            for line in f.read_text().splitlines():
                row=json.loads(line)
                need(row["model"]=="whisperlarge" and row["experiment"]=="B1.2" and
                     row["sigma_pct"]==a and row["trial_id"] not in seen,"invalid Large record")
                seen.add(row["trial_id"])
        need(seen==set(range(1000)),"incomplete Whisper Large raw group")

def free_gpu():
    cards={i:(uuid,int(mb)) for i,uuid,mb in smi("gpu=index,uuid,memory.free")}
    uuid,mb=cards["1"]
    need(re.fullmatch(r"GPU-[a-fA-F0-9-]{36}",uuid) and uuid!=cards["0"][0] and mb>=24576,
         "GPU 1 missing or low on memory")
    running=smi("compute-apps=gpu_uuid,pid")
    need(not any(u==uuid for u,pid in running),"GPU 1 has a compute process")
    for u,pid in running:
        if u!=cards["0"][0] or not pid.isdigit():continue
        try: args=(Path("/proc")/pid/"cmdline").read_bytes().split(b"\0")
        except OSError:continue
        target=os.fsencode(PREV/"src/validation/nice_et_worker3031.py")
        if target in args:
            idx=args.index(target)
            if args[idx+1:idx+4]==[b"compute",b"whispermedium",b"0"]:return uuid
    raise RuntimeError("cannot confirm the existing Whisper Medium process on GPU 0")

def bootstrap(rev):
    need(os.geteuid()!=0 and os.geteuid()==PREV.stat().st_uid,"use the non-root Bridge account")
    need(not SIDE.exists(),"parallel run already exists; no overwrite")
    pinned(rev)
    active()
    verify_large()
    expected=free_gpu()
    need(shutil.disk_usage(JOBS).free>8*1024**3,"disk reserve")
    # Stage only the pinned source files. No git checkout, hooks, network or access to Bridge secrets.
    contents={name:git("cat-file","blob",rev+":"+name) for name in FILES}
    for name,raw in contents.items():
        if name.endswith(".py"):compile(raw,name,"exec")
    need(set(json.loads(contents["validation/et_pins26.json"]))==
         {"levit","ast","mask2former","modernbert","wav2vec2","t5","siglip2"},"pin mismatch")
    active()
    need(free_gpu()==expected,"GPU 1 changed")
    SIDE.mkdir(mode=0o750)
    lease=os.open(SIDE/"gpu1.lock",os.O_RDWR|os.O_CREAT|os.O_EXCL,0o600)
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.set_inheritable(lease,True)
    src=SIDE/"src"
    for name,raw in contents.items():
        p=src/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(raw)
    (SIDE/"artifacts").mkdir()
    os.chdir(src)
    env={k:v for k,v in os.environ.items() if k in {
        "PATH","HOME","USER","LOGNAME","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME",
        "HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HF_HOME","HF_TOKEN_PATH","HF_ENDPOINT","HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "https_proxy","http_proxy","no_proxy","all_proxy","HTTPS_PROXY","HTTP_PROXY","NO_PROXY","ALL_PROXY",
        "SSL_CERT_FILE","REQUESTS_CA_BUNDLE","CURL_CA_BUNDLE"}}
    env.update(COTS_JOB_ID=SIDE.name,COTS_JOB_DIR=str(SIDE),COTS_JOB_ARTIFACT_DIR=str(SIDE/"artifacts"),
               COTS_GIT_COMMIT=rev,CUDA_VISIBLE_DEVICES=expected,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    os.execve("/usr/bin/python3",["/usr/bin/python3","-IBu",str(src/BOOT),"--execute",str(lease)],env)

def execute(lease):
    need(os.geteuid()!=0 and Path(__file__).resolve()==SIDE/"src"/BOOT,"invalid execution directory")
    need(os.path.samestat(os.fstat(lease),(SIDE/"gpu1.lock").stat()),"missing lease")
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.set_inheritable(lease,False)
    terminal=dict(job_id=SIDE.name,code_commit=os.environ["COTS_GIT_COMMIT"],returncode=1,started_at=time.time())
    try:
        until=active()
        gpu=free_gpu()
        need(gpu==os.environ["CUDA_VISIBLE_DEVICES"] and not (SIDE/"handoff.request").exists(),"admission changed")
        sys.path.insert(0,str(SIDE/"src/validation"))
        import nice_et_parallel30r1 as runner
        write(SIDE/"artifacts/parallel_start.json",dict(job_id=SIDE.name,code_commit=terminal["code_commit"],
              timestamp=time.time(),physical_gpu=1,logical_gpu=0,gpu_uuid=gpu,predecessor=PREV.name,deadline=until))
        print("ET30R1 GPU 1 admitted",flush=True)
        runner.run(gpu,until,lease)
        need(read(SIDE/"artifacts/parallel_seal.json")["audit"]=="verified","seal missing")
        terminal["returncode"]=0
    except BaseException as exc:
        terminal["error_type"]=type(exc).__name__
        raise
    finally:
        terminal["finished_at"]=time.time()
        write(SIDE/"worker-exit.json",terminal)

if __name__=="__main__":
    os.umask(0o027)
    if len(sys.argv)==2:bootstrap(sys.argv[1])
    elif len(sys.argv)==3 and sys.argv[1]=="--execute":execute(int(sys.argv[2]))
    else:raise SystemExit("usage: et30r1_gpu1.py COMMIT")
