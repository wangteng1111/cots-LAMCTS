#!/usr/bin/env python3
"""Stage as the service account. Change the unit only at a verified idle boundary."""
import fcntl,hashlib,json,os,pwd,shutil,subprocess,sys,tempfile,time,signal
from pathlib import Path
UNIT="cots-lamcts-bridge.service"
ROOT=Path("/var/lib/cots-lamcts")
STATE=ROOT/"state"
JID="nice-error-tolerance-plan-b-20261226-v12-adaptive-shard34"
EXPECTED="76715e052bd761dcdacd0f4af8f75fdd65443f02"
REQ="ceea22f84810555e970b5542dca5dda57bbb98cc956231be0e7fc47a445860cf"
DIAG="nice-et-whisper-diagnostic-20261223-28"
SCHEDULE="cots-bridge-064-idle"
SERVICE_USER="cotslamcts"
COMMIT='28d1a871c1dfd96c189cd6f3e638a6337b6bbe95'
HASHES={
    "infra/cots_workstation_bridge.py": "1fc31017da875727ffa9af9a74c6eaabcc38848d27a53474bf1453d3d42a8931",
    "infra/cots_workstation_bridge_v04.py": "3d53e368e3ac59e104b966497d7ee1af9a6a1fc9881f0cf8b037f8ff5289cdbf",
    "infra/cots_workstation_bridge_v05.py": "7bd93fb2325f71ad37f24ebcfbd822d862a73595ce11970bbee3157618a0e9ee",
    "infra/cots_workstation_bridge_v06.py": "0bd1e7a462a6592234c44606eac7bfc740b2c7b0105db416b06e70dfdccd0ef5",
    "infra/cots_workstation_bridge_v06_git_primary.py": "fcdb5468a912bc1b9eb7739ab57a9c3d55db614fb6c18d4b4ca1ceb4e649c975",
    "infra/cots_bridge_worker.py": "3356d46db69a2cf31b164c60986c0c0887733b03bd59c91c7df6eee621df123b",
    "infra/cots_bridge_git_policy_v02.py": "9d347074531fafe5c4161a93b144479befa7f06c883d8e8ade97e26bb375d2d8",
    "infra/cots_rest_outbox_git_recovery_v01.py": "e879a89f6a3118833c7ff422cbe97deeeb86dffc09c8ab46f4ce17a72c0dd236",
    "infra/cots_et_git_batch_v01.py": "322445374823e8c248454123cb2cf1305719c4fe01ade18ddb0e99b9519ef03e",
    "infra/qfilm_convergence_status.py": "83ebc632f1b4e7dc4a9112b59da974be12b0183698e1dd274227492469b0d302",
    "scripts/test_bridge_v06.py": "42765e564f343a6a0ca499f1192af4e16faefa59ab36bd3723057212442f4ca5",
    "infra/cots_bridge_v062_handoff.py": "7f559821651ad05001ff5976727038e12cbab5037e10f47af7c8b9e02b2ea151",
    "scripts/test_bridge_v062_handoff.py": "46d22a8c489c35604467f7d92425a4e18bddeff2f96897104661a691c77c20e4",
    "infra/cots_terminal_audit_v063.py": "507509202e02c44e1ee5ed4ef0f943d4d80d4f54a9baee61ea7c1c86f3fdd141",
    "infra/cots_bridge_v063.py": "39300c08349b80f286a075c9afb55f017d31fcbd3cebac38664cf84b8907ddb8",
    "scripts/test_bridge_v063.py": "595518853e7303f201b024978409f4153451521ee60872c6657c6fe9d673bb72",
    "infra/cots_bridge_v064.py": "75a3ade0076abaf184b41e15526388cf27fd1f9baa2666b6b3060b16297cc1e9",
    "scripts/test_bridge_v064.py": "6b90619c6f239c6733c3a16e7673df44dd3aa2f5cd4a382e68f57b0ab65d06dc"
}
VERSION="0.6.4-git-primary"
DROP=Path('/etc/systemd/system')/(UNIT+'.d')/'zzzzzz-cots-bridge-v064.conf'
ENTRY='infra/cots_bridge_v064.py'
PY='/usr/bin/python3'
def require(ok,reason):
    if not ok:raise RuntimeError(reason)
def read(p):
    if p.is_symlink():raise RuntimeError('unexpected symlink: '+p.name)
    try:return json.loads(p.read_bytes())
    except (ValueError,OSError):return {}
def ctl(*args):
    return subprocess.check_output(['/usr/bin/systemctl',*args],text=True,timeout=120)
def props():
    keys='User,KillMode,MainPID,ExecStart,ExecStop,ExecStopPost,ExecStartPre,ExecStartPost,ActiveState,SubState,Type,DynamicUser,RemoveIPC,RuntimeDirectory,PrivateTmp,ExitType,SendSIGHUP,KillSignal,RootDirectory,RootImage,PartOf,BindsTo,ControlGroup,Restart'
    return dict(x.split('=',1) for x in ctl('show',UNIT,'--property='+keys).splitlines() if '=' in x)
def proc(pid):
    try:
        p=Path('/proc')/str(int(pid))
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return fields[19],(p/'cmdline').read_bytes().split(b'\0')
    except (ValueError,TypeError,IndexError,OSError):return None
def identity(d):
    j=read(STATE/'daemon_identity_v06.json')
    p=proc(d['MainPID'])
    require(d['ActiveState']=='active' and d['SubState']=='running' and p and int(d['MainPID'])>1 and
        str(j.get('pid'))==d['MainPID'] and str(j.get('start_ticks'))==p[0],'unexpected bridge daemon identity')
    return j
def stage(user):
    runuser=shutil.which('runuser')
    require(runuser and user and pwd.getpwnam(user).pw_uid!=0,'requires existing non-root service account')
    # All git operations and tests run unprivileged, using only already-fetched blobs.
    def as_user(*args,timeout=90):
        return subprocess.check_output([runuser,'-u',user,'--',*args],cwd='/',timeout=timeout,
              env={'PATH':'/usr/local/bin:/usr/bin:/bin','LANG':'C.UTF-8','HOME':pwd.getpwnam(user).pw_dir})
    dest=Path(tempfile.mkdtemp(prefix='cots-v064-',dir='/opt'))
    try:
        for name,sha in HASHES.items():
            raw=as_user('/usr/bin/git','--no-replace-objects','-C',str(ROOT/'repo'),'cat-file','blob',COMMIT+':'+name)
            require(hashlib.sha256(raw).hexdigest()==sha,'source verification failed '+name)
            p=dest/name;p.parent.mkdir(mode=0o755,exist_ok=True);p.parent.chmod(0o755)
            p.write_bytes(raw);p.chmod(0o644)
        dest.chmod(0o755)
        for test in ('scripts/test_bridge_v06.py','scripts/test_bridge_v062_handoff.py','scripts/test_bridge_v063.py','scripts/test_bridge_v064.py'):
            print(as_user(PY,'-I','-B',str(dest/test),timeout=420).decode().strip().splitlines()[-1:],flush=True)
        return dest
    except BaseException:
        shutil.rmtree(dest);raise
def write_drop(dest):
    DROP.parent.mkdir(exist_ok=True,mode=0o755)
    require(not DROP.parent.is_symlink() and DROP.parent.stat().st_uid==0 and DROP.parent.stat().st_mode & 0o022==0,'unsafe systemd drop-in directory')
    require(not DROP.is_symlink() and not DROP.exists(),'existing override requires review')
    content='[Service]\nExecStart=\nExecStart='+PY+' -B '+str(dest/ENTRY)+'\nWorkingDirectory='+str(dest/'infra')+'\nKillMode=process\nEnvironment=COTS_HANDOFF_JOB=\n'
    with tempfile.NamedTemporaryFile(dir=DROP.parent,delete=False,mode='w') as f:
        f.write(content);f.flush();os.fsync(f.fileno())
    os.chmod(f.name,0o644);os.replace(f.name,DROP)

def service(d,version):
    # PrivateTmp is preserved. No active-worker restart, even on a non-private unit.
    expected=dict(User=SERVICE_USER,Type="simple",KillMode="process",ExitType="main",
                  DynamicUser="no",RemoveIPC="no",SendSIGHUP="no",Restart="always")
    mismatch=[f"{k}={d.get(k,'absent')}" for k,x in expected.items() if d.get(k)!=x]
    if d.get("KillSignal") not in ("15","SIGTERM"):mismatch.append("KillSignal")
    if d.get("PrivateTmp") not in ("yes","no","disconnected"):mismatch.append("PrivateTmp")
    mismatch.extend(k for k in ("RootImage","RootDirectory","ExecStartPre","ExecStartPost",
                                  "ExecStop","ExecStopPost","RuntimeDirectory") if d.get(k))
    require(not mismatch,"unexpected unit properties "+repr(mismatch))
    require(d.get("ControlGroup","").endswith("/"+UNIT),"unknown service cgroup")
    if version:
        j=identity(d)
        require(j.get("version")==version and int(d["MainPID"])>1,"changed daemon identity")
        return j

def terminal():
    # The supervisor and the durable scheduler receipt must both agree with
    # the real process exit, including on a partial (returncode=1) shard.
    job=ROOT/"jobs"/JID
    req=read(job/"worker-request.json")
    require(req.get("job_id")==JID and req.get("code_commit")==EXPECTED and
            req.get("request_sha256")==REQ,"unexpected Shard 34 request")
    ex=read(job/"worker-exit.json")
    if not ex:return False
    st=read(job/"supervisor-status.json")
    rec=read(STATE/"receipts_v05"/(JID+".json"))
    return (ex.get("job_id")==JID and ex.get("code_commit")==EXPECTED and
            type(ex.get("returncode")) is int and st.get("code_commit")==EXPECTED and
            st.get("state") in ("finished","failed","timed_out","stopped") and
            st["state"]==rec.get("state") and
            all(r.get("job_id")==JID and r.get("returncode")==ex["returncode"]
                and r.get("request_sha256")==REQ for r in (st,rec)))

def alone(d):
    # Include descendants. A child created by a freshly claimed job vetoes the switch.
    cg=Path("/sys/fs/cgroup")/d["ControlGroup"].lstrip("/")
    require((cg/"cgroup.procs").is_file(),"unavailable cgroup v2 process list")
    members={pid for file in cg.rglob("cgroup.procs") for pid in file.read_text().split()}
    return members=={d["MainPID"]}

def idle(d):
    if not terminal() or not alone(d):return False
    # Old abandoned claims are not live workers. Check for an in-flight claim
    # as well as enumerating all wrapper PIDs and all cgroup processes.
    cutoff=time.time()-3600
    for f in (STATE/"receipts_v05").glob("*.json"):
        r=read(f)
        if r.get("state")=="claimed" and f.stat().st_mtime>=cutoff and not (ROOT/"jobs"/f.stem/"worker-exit.json").exists():
            return False
    for f in (ROOT/"jobs").glob("*/supervisor-status.json"):
        if read(f).get("state")=="running" and f.stat().st_mtime>=cutoff and not (f.parent/"worker-exit.json").is_file():return False
    adopted=read(STATE/"adopted_processes_v06.json")
    if adopted.get("processes")!=[] or not 0<=time.time()-adopted.get("observed_at",0)<180:return False
    for f in (ROOT/"jobs").glob("*/worker-process.json"):
        w=read(f)
        p=proc(w.get("wrapper_pid"))
        if p and p[0]==str(w.get("wrapper_start_ticks")):return False
    return True

def active(target,started):
    end=time.monotonic()+240
    while time.monotonic()<end:
        d=props()
        if d.get("ActiveState")=="failed":raise RuntimeError("Bridge startup failed")
        j=read(STATE/"daemon_identity_v06.json")
        if d["ActiveState"]=="active" and j.get("version")==target and str(j["pid"])==d["MainPID"]:
            service(d,target)
            h=read(STATE/"publisher_health_v06.json")
            if h.get("version")==target and h.get("observed_at",0)>=started:return
        time.sleep(2)
    raise RuntimeError("Bridge publisher startup not confirmed")

OLD="0.6.3-git-primary"

def switch(dest,old):
    d=props()
    require(service(d,OLD)==old and idle(d),"idle gate changed before activation")
    write_drop(dest)
    restarting=False
    try:
        ctl("daemon-reload")
        ready=props()
        require(service(ready,OLD)==old and str(dest/ENTRY) in ready["ExecStart"] and
                ready["PrivateTmp"]==d["PrivateTmp"],"unexpected unit change")
        if not idle(ready):
            DROP.unlink()
            ctl("daemon-reload")
            return False
        # Briefly fence only the verified, idle dispatcher between the final
        # claim check and systemd's process-only restart. Never target a group.
        fd=os.pidfd_open(int(ready["MainPID"]))
        fenced=False
        try:
            require(identity(ready)==old,"daemon changed")
            args=proc(ready["MainPID"])[1]
            require(any(x.endswith(b"/cots_bridge_v063.py") for x in args),"wrong dispatcher")
            signal.pidfd_send_signal(fd,signal.SIGSTOP)
            fenced=True
            for _ in range(100):
                stat=(Path("/proc")/ready["MainPID"]/"stat").read_text().rsplit(")",1)[1].split()
                if stat[0]=="T":break
                time.sleep(.01)
            require(stat[0]=="T" and stat[19]==str(old["start_ticks"]),"dispatcher fence not confirmed")
            if not idle(ready):
                DROP.unlink()
                ctl("daemon-reload")
                return False
            started=time.time()
            restarting=True
            ctl("restart",UNIT)
        finally:
            try:
                if fenced:signal.pidfd_send_signal(fd,signal.SIGCONT)
            except ProcessLookupError:pass
            finally:os.close(fd)
        active(VERSION,started)
        return True
    except BaseException:
        if DROP.exists():DROP.unlink()
        ctl("daemon-reload")
        if restarting:
            d=props()
            service(d,None)
            require("cots_bridge_v063.py" in d["ExecStart"],"rollback descriptor mismatch")
            # Never roll back through a newly started job.
            if d["ActiveState"]=="active":
                require(idle(d),"rollback deferred because a new worker or helper is running")
            t=time.time()
            ctl("restart",UNIT)
            active(OLD,t)
            print("ROLLBACK VERIFIED",flush=True)
        raise

def verify(start):
    end=time.monotonic()+1800
    while True:
        h=read(STATE/"publisher_health_v06.json")
        proof=read(STATE/"terminal-audit-v063"/(DIAG+".json"))
        rest=h.get("rest_detail",{})
        result=dict(version=h.get("version"),rest=rest,initial_paths_remaining=h.get("initial_paths_remaining"),
                    audit_pending=h.get("audit_pending"),git_error=h.get("git_recovery_error"),
                    whisper_verified=proof.get("verified") is True and proof.get("checked_at",0)>=start)
        print("POSTCHECK",json.dumps(result,sort_keys=True),flush=True)
        if (h.get("version")==VERSION and h.get("startup_pending") is False
            and result["initial_paths_remaining"]==0 and result["audit_pending"]=={}
            and result["whisper_verified"] and not result["git_error"] and not h.get("audit_error")
            and rest.get("state") in ("read_verified","acknowledged")):
            print("PASS: activation and readback complete",flush=True)
            return 0
        if time.monotonic()>end:
            print("ACTIVE, pending records retained for review",flush=True)
            return 2
        time.sleep(30)

def run_idle():
    # Only this transient root service, never a benchmark process, holds the installation lock.
    lock=open("/run/cots-bridge-v062-activate.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=props()
    old=service(d,OLD)
    dest=Path(__file__).resolve().parent
    require(dest.parent==Path("/opt") and dest.name.startswith("cots-v064-") and dest.stat().st_uid==0
            and dest.stat().st_mode & 0o022==0,"invalid release location")
    for k,h in HASHES.items():
        require(hashlib.sha256((dest/k).read_bytes()).hexdigest()==h,"changed release file "+k)
    print("WAITING FOR VERIFIED SHARD 34 EXIT",flush=True)
    limit=time.monotonic()+7*86400
    stable=None
    while time.monotonic()<limit:
        if not terminal():
            time.sleep(30)
            continue
        d=props()
        require(service(d,OLD)==old,"old service changed while waiting")
        if idle(d):
            if stable is not None and time.monotonic()-stable>=10:
                start=time.time()
                if switch(dest,old):
                    print("ACTIVE",VERSION,flush=True)
                    return verify(start)
                stable=None
            elif stable is None:stable=time.monotonic()
        else:stable=None
        time.sleep(4)
    raise RuntimeError("no safe idle window in seven days, service left unchanged")

def main():
    require(os.geteuid()==0,"administrator permissions needed")
    os.environ["PATH"]="/usr/sbin:/usr/bin:/sbin:/bin"
    os.umask(0o022)
    require(os.getpid()>1,"not an init process")
    if sys.argv[1:]==["--wait-idle"]:return run_idle()
    require(sys.argv[1:] in ([],["--check"]),"unknown option")
    d=props()
    if identity(d).get("version")==VERSION:
        print("Already active",read(STATE/"publisher_health_v06.json"))
        return 0
    service(d,OLD)
    require("cots_bridge_v063.py" in d["ExecStart"],"unexpected installed bridge")
    require(hasattr(signal,"pidfd_send_signal") and hasattr(os,"pidfd_open"),"pidfd support required")
    require(not DROP.exists() and not DROP.is_symlink(),"existing override, inspect before proceeding")
    terminal()
    alone(d)
    if subprocess.call(["/usr/bin/systemctl","is-active","--quiet",SCHEDULE+".service"])==0:
        print("Upgrade already scheduled")
        return 0
    print("PRECHECK",d["PrivateTmp"],"Shard 34 terminal",terminal(),flush=True)
    dest=stage(d["User"])
    if "--check" in sys.argv:
        shutil.rmtree(dest)
        print("CHECK PASS, service unchanged")
        return 0
    task=dest/"activate-idle.py"
    task.write_bytes(Path(__file__).read_bytes())
    task.chmod(0o600)
    subprocess.run(["/usr/bin/systemd-run","--unit="+SCHEDULE,"--collect","--service-type=exec",
                    "--description=Verified idle upgrade after ET Shard 34",
                    PY,"-I","-B","-u",str(task),"--wait-idle"],check=True)
    print("SCHEDULED: cots-bridge-064-idle.service. No active worker restart.",flush=True)
    return 0

if __name__=="__main__":raise SystemExit(main())
