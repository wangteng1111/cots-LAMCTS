#!/usr/bin/env python3
"""Narrow Bridge V0.6 control fetch without restarting the daemon.

Run locally as root. Inherits existing service authentication without displaying it.
No task submission, claim deletion, worker stop, or changes to archive refs.
"""
import os, sys, pwd, subprocess, json, time, re, pathlib, fcntl
ROOT=pathlib.Path("/var/lib/cots-lamcts")
MIRROR=ROOT/"repo"
UNIT="cots-lamcts-bridge.service"
STATE=ROOT/"state"
JOB="nice-error-tolerance-plan-b-20261217-v12-adaptive-shard19"
REFS=["+refs/heads/main:refs/remotes/origin/main",
      "+refs/heads/workstation-results:refs/remotes/origin/workstation-results"]
KEYS={"remote.origin.fetch":REFS,"remote.origin.tagOpt":["--no-tags"],
      "remote.origin.proxy":[""]}

def main():
    if os.geteuid()!=0:raise RuntimeError("run as root")
    pid=int(subprocess.check_output(["systemctl","show",UNIT,"-p","MainPID","--value"],text=True).strip())
    if pid<=0:raise RuntimeError("Bridge service not running")
    proc=pathlib.Path("/proc")/str(pid)
    pw=pwd.getpwnam("cotslamcts")
    if proc.stat().st_uid!=pw.pw_uid:raise RuntimeError("unexpected Bridge user")
    cmd=proc.joinpath("cmdline").read_bytes().split(b"\0")
    if not any(b"cots_workstation_bridge_v06" in a for a in cmd):raise RuntimeError("unexpected Bridge runtime")
    env={}
    for item in proc.joinpath("environ").read_bytes().split(b"\0"):
        if b"=" in item:
            k,v=item.split(b"=",1);env[os.fsdecode(k)]=os.fsdecode(v)
    for k in list(env):
        if k.lower() in ("http_proxy","https_proxy","all_proxy","no_proxy") or k.startswith("GIT_TRACE") or k in ("GIT_CURL_VERBOSE","GIT_INDEX_FILE","GIT_DIR","GIT_WORK_TREE"):
            env.pop(k,None)
    env["HOME"]=pw.pw_dir;env["GIT_TERMINAL_PROMPT"]="0"
    os.initgroups(pw.pw_name,pw.pw_gid);os.setgid(pw.pw_gid);os.setuid(pw.pw_uid)
    os.umask(0o077)
    base=STATE/"control-repair-v01";base.mkdir(exist_ok=True,parents=True)
    def git(args,timeout=15,check=True):
        p=subprocess.run(["git","-C",str(MIRROR),*args],env=env,stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,text=True)
        if check and p.returncode:raise RuntimeError("git "+args[0]+" failed rc="+str(p.returncode))
        return p
    def values(key):
        p=git(["config","--local","--null","--get-all",key],check=False)
        if p.returncode not in (0,1):raise RuntimeError("config read failed")
        return p.stdout.split("\0")[:-1] if p.returncode==0 else []
    def setvalues(key,vals):
        p=git(["config","--local","--unset-all",key],check=False)
        if p.returncode not in (0,1,5):raise RuntimeError("config unset failed")
        for v in vals:git(["config","--local","--add",key,v])
    def save(p,d):
        tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2)+"\n");os.replace(tmp,p)
    with (base/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        origin=git(["remote","get-url","origin"]).stdout.strip()
        if not re.search(r"(?:github\.com[:/])wangteng1111/cots-LAMCTS(?:\.git)?$",origin,re.I):
            raise RuntimeError("unexpected origin")
        before={k:values(k) for k in KEYS}
        backup=base/("config-before-"+str(time.time_ns())+".json")
        save(backup,before)
        print("CONTROL_CONFIG_BACKUP",backup.name,flush=True)
        # Direct, explicit two-ref fetch first. Avoid printing remote URLs or credentials.
        args=["-c","http.proxy=","-c","remote.origin.proxy=","fetch","--atomic","--no-tags",
              "--no-recurse-submodules","--no-write-fetch-head","origin",*REFS]
        ok=False
        for attempt in range(1,4):
            try:
                p=git(args,timeout=180,check=False)
                if p.returncode==0:ok=True;break
                print("CONTROL_FETCH_RETRY",attempt,"rc",p.returncode,flush=True)
            except subprocess.TimeoutExpired:print("CONTROL_FETCH_RETRY",attempt,"timeout",flush=True)
            if attempt<3:time.sleep(5*attempt)
        if not ok:raise RuntimeError("direct control fetch failed; config unchanged")
        mainsha=git(["rev-parse","refs/remotes/origin/main"]).stdout.strip()
        resultsha=git(["rev-parse","refs/remotes/origin/workstation-results"]).stdout.strip()
        qpath="remote/queue/"+JOB+".json"
        q=json.loads(git(["show","refs/remotes/origin/main:"+qpath]).stdout)
        if q.get("job_id")!=JOB or not re.fullmatch("[0-9a-f]{40}",q.get("code_commit","")):
            raise RuntimeError("unexpected Shard19 queue")
        git(["merge-base","--is-ancestor",q["code_commit"],"refs/remotes/origin/main"])
        changed=[]
        try:
            for key,vals in KEYS.items():
                if values(key)!=vals:
                    changed.append(key);setvalues(key,vals)
            if any(values(k)!=v for k,v in KEYS.items()):raise RuntimeError("config verification failed")
        except Exception:
            for k in reversed(changed):setvalues(k,before[k])
            raise
        t=time.time()
        save(base/"latest.json",{"timestamp":t,"state":"config_applied","main":mainsha,
             "results":resultsha,"queue_verified":JOB,"backup":backup.name})
        print("CONTROL_FETCH_VERIFIED",mainsha[:12],resultsha[:12],flush=True)
        print("CONTROL_CONFIG_APPLIED",flush=True)
        # Wait for actual daemon's own sync (not a forged heartbeat).
        for _ in range(24):
            time.sleep(5)
            try:d=json.loads((STATE/"control_sync_v06.json").read_text())
            except (OSError,ValueError):continue
            if d.get("last_success_unix",0)>=t and d.get("error_type") is None:
                print("BRIDGE_CONTROL_SYNC_PASS",flush=True)
                return
        print("BRIDGE_CONTROL_SYNC_PENDING; inspect daemon status; no restart performed",flush=True)
        raise SystemExit(2)
if __name__=="__main__":
    try:main()
    except Exception as e:
        print("CONTROL_REPAIR_FAILED",type(e).__name__,str(e),file=sys.stderr,flush=True)
        raise SystemExit(1)
