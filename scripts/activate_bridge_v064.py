#!/usr/bin/env python3
"""One-time administrator activation on the existing COTS workstation.
No token input, no changes to job files, no signals to workers, no outbox deletion.
Run with --check for a non-activating preflight. The service owns acknowledgement.
"""
import fcntl,hashlib,json,os,pwd,shutil,subprocess,sys,tempfile,time
from pathlib import Path
UNIT='cots-lamcts-bridge.service'
ROOT=Path('/var/lib/cots-lamcts')
STATE=ROOT/'state'
JID="nice-error-tolerance-plan-b-20261225-v12-adaptive-shard30"
JOB=ROOT/'jobs'/JID
SIDE="et30r1-gpu1.service"
DIAG="nice-et-whisper-diagnostic-20261223-28"
SERIAL={
    JID:"0956fd1fca081d731d3fa2e465e9e6fea9e21e2c",
    JID+"r1":"8c49c3d919b11cace7da8e31f71ea78e5d07f4d3",
    JID[:-2]+"31":"8c49c3d919b11cace7da8e31f71ea78e5d07f4d3",
    **{"nice-error-tolerance-plan-b-20261226-v12-adaptive-shard"+str(i):"76715e052bd761dcdacd0f4af8f75fdd65443f02" for i in (32,33,34)}
}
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
    keys='User,KillMode,MainPID,ExecStart,ExecStop,ExecStopPost,ExecStartPre,ExecStartPost,ActiveState,SubState,Type,DynamicUser,RemoveIPC,RuntimeDirectory,PrivateTmp,ExitType,SendSIGHUP,KillSignal,RootDirectory,RootImage,PartOf,BindsTo'
    return dict(x.split('=',1) for x in ctl('show',UNIT,'--property='+keys).splitlines() if '=' in x)
def proc(pid):
    try:
        p=Path('/proc')/str(int(pid))
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return fields[19],(p/'cmdline').read_bytes().split(b'\0')
    except (ValueError,TypeError,IndexError,OSError):return None
def select_worker():
    global JID,JOB
    running=[]
    for p in (ROOT/'jobs').glob('*/supervisor-status.json'):
        if read(p).get('state')=='running' and not (p.parent/'worker-exit.json').exists():
            running.append(p.parent.name)
    require(len(running)==1 and running[0] in SERIAL,'no unique running pinned ET worker, no service change')
    JID=running[0]
    JOB=ROOT/'jobs'/JID
def side_process():
    pid=int(ctl("show",SIDE,"--property=MainPID","--value").strip() or 0)
    p=proc(pid) if pid>1 else None
    if p:return (pid,p[0])
    for row in read(STATE/"adopted_processes_v06.json").get("processes",[]):
        if row.get("script")=="et30r1_gpu1.py" and proc(row["pid"]):
            raise RuntimeError("unverified GPU1 unit, no service change")
    return None
def worker():
    w=read(JOB/'worker-process.json')
    req=read(JOB/'worker-request.json')
    st=read(JOB/'supervisor-status.json')
    if read(JOB/'worker-exit.json').get('job_id')==JID:
        require(st.get('state') in ('finished','failed','stopped','timed_out'),'wait for terminal publication')
        return None
    require(w.get('job_id')==req.get('job_id')==st.get('job_id')==JID and st.get('state')=='running','unverified ET state')
    require(req.get('request_sha256') and req['request_sha256']==st.get('request_sha256') and
        req['code_commit']==st['code_commit']==SERIAL[JID],'unverified ET request')
    p=proc(w['wrapper_pid'])
    require(p and p[0]==str(w['wrapper_start_ticks']) and os.fsencode(JOB/'worker-request.json') in p[1]
        and any(x.endswith(b'/cots_bridge_worker.py') for x in p[1]),'unverified ET wrapper')
    child=proc(w['pid'])
    require(child and os.getsid(w['pid'])==w['pid'] and os.getsid(w['wrapper_pid'])==w['wrapper_pid'],
        "benchmark process sessions not isolated")
    return (w['wrapper_pid'],p[0],w['pid'],child[0])
def check_other():
    for st in (ROOT/'jobs').glob('*/worker-process.json'):
        if st.parent==JOB or (st.parent/'worker-exit.json').is_file():continue
        w=read(st);p=proc(w.get('wrapper_pid'))
        require(not (p and p[0]==str(w.get('wrapper_start_ticks'))),'another wrapper is active')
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
def safe(d):
    require(d["KillMode"]=="process" and d.get("ExitType","main")=="main"
            and d.get("SendSIGHUP","no")=="no" and d.get("PrivateTmp","no")=="no"
            and d.get("KillSignal","15") in ("15","SIGTERM") and not d.get("RootImage") and not d.get("RootDirectory"),
            "service could affect worker resources, no restart")
    require(SIDE not in d.get("BindsTo","").split() and SIDE not in d.get("PartOf","").split(),"service dependency")
    require(ctl("show",SIDE,"--property=PartOf,BindsTo,Requires","--value").find(UNIT)<0,"GPU1 depends on bridge")
    require(d.get('Type') in ('simple','exec') and d.get('DynamicUser')!='yes' and d.get('RemoveIPC')!='yes','unsupported service lifecycle')
    require(not any(d.get(k) for k in ('ExecStop','ExecStopPost','ExecStartPre','ExecStartPost','RuntimeDirectory')),'custom lifecycle actions require review')
def write_drop(dest):
    DROP.parent.mkdir(exist_ok=True,mode=0o755)
    require(not DROP.parent.is_symlink() and DROP.parent.stat().st_uid==0 and DROP.parent.stat().st_mode & 0o022==0,'unsafe systemd drop-in directory')
    require(not DROP.is_symlink() and not DROP.exists(),'existing override requires review')
    content='[Service]\nExecStart=\nExecStart='+PY+' -B '+str(dest/ENTRY)+'\nWorkingDirectory='+str(dest/'infra')+'\nKillMode=process\nEnvironment=COTS_HANDOFF_JOB='+JID+'\n'
    with tempfile.NamedTemporaryFile(dir=DROP.parent,delete=False,mode='w') as f:
        f.write(content);f.flush();os.fsync(f.fileno())
    os.chmod(f.name,0o644);os.replace(f.name,DROP)
def monitor(start,previous):
    until=time.monotonic()+240
    while time.monotonic()<until:
        d=props()
        j=read(STATE/'daemon_identity_v06.json')
        if d['ActiveState']=='failed':raise RuntimeError('new bridge failed to start')
        if j.get('version')==VERSION and str(j.get('pid'))==d['MainPID'] and d['ActiveState']=='active':
            h=read(STATE/'handoff_v062.json')
            if previous and not (JOB/'worker-exit.json').exists():
                require(worker()==previous,'wrapper identity changed')
                if h.get('state')!='following' or h.get('bridge_pid')!=j['pid'] or h.get('wrapper_pid')!=previous[0]:
                    time.sleep(1);continue
            health=read(STATE/'publisher_health_v06.json')
            if health.get('version')==VERSION and health.get('observed_at',0)>=start:
                print('ACTIVE',VERSION,'PID',j['pid'],'wrapper',previous,'publisher',health,flush=True)
                return
        time.sleep(1)
    raise RuntimeError('handoff not confirmed before deadline')
def main():
    require(os.geteuid()==0,'Run on the workstation as administrator')
    require(sys.argv[1:] in ([],['--check']),'only --check or no flags supported')
    os.environ['PATH']='/usr/sbin:/usr/bin:/sbin:/bin'
    os.umask(0o022)
    lock=open('/run/cots-bridge-v062-activate.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=props();old=identity(d)
    if old['version']==VERSION:
        print('Already active',read(STATE/'publisher_health_v06.json'))
        print('Whisper audit',read(STATE/'terminal-audit-v063'/(DIAG+'.json')).get('verified'))
        return
    require(old['version']=='0.6.3-git-primary' and 'cots_bridge_v063.py' in d['ExecStart'],
            'expected the managed 0.6.3 service')
    select_worker()
    safe(d)
    before=worker()
    check_other()
    side=side_process()
    require(before and str(before[0])!=d['MainPID'] and (not side or str(side[0])!=d['MainPID']),'no isolated active worker')
    print('Preflight',JID,'wrapper/child',before,'GPU1 unit',side,flush=True)
    dest=stage(d['User'])
    if '--check' in sys.argv:
        shutil.rmtree(dest)
        print('CHECK PASS. No service changes.')
        return
    require(identity(props())==old and worker()==before and side_process()==side,'process changed during preflight')
    write_drop(dest)
    restarting=False
    try:
        ctl('daemon-reload')
        ready=props()
        safe(ready)
        check_other()
        require(str(dest/ENTRY) in ready['ExecStart'] and ready['User']==d['User']
            and identity(ready)==old and worker()==before and side_process()==side,'unsafe handoff, no restart')
        start=time.time()
        restarting=True
        ctl('restart',UNIT)
        monitor(start,before)
        if side and not (ROOT/'jobs'/(list(SERIAL)[0]+'r1p')/'worker-exit.json').exists():
            require(side_process()==side,"GPU1 identity changed")
        print("HANDOFF VERIFIED",JID,"wrapper/child",before,"GPU1",side,flush=True)
    except BaseException:
        DROP.unlink()
        ctl('daemon-reload')
        if restarting:
            prior=props()
            safe(prior)
            require('cots_bridge_v063.py' in prior['ExecStart'],'unexpected rollback configuration')
            ctl('restart',UNIT)
            print("Restored 0.6.3 descriptor and requested process-only rollback.",flush=True)
        raise
    # Check only the two known conflicts and the independent diagnostic audit.
    # Live observations may keep updating while this runs.
    out=STATE/'outbox_v06'
    keys=[hashlib.sha256(('remote/artifacts/'+list(SERIAL)[0]+'r1p/'+n+'_admission.json').encode()).hexdigest()+'.json'
          for n in ('modernbert','siglip2')]
    for _ in range(100):
        h=read(STATE/'publisher_health_v06.json')
        proof=read(STATE/'terminal-audit-v063'/(DIAG+'.json'))
        pending=sum((out/k).exists() for k in keys)
        resolved=not pending and proof.get('verified') is True and proof.get('checked_at',0)>=start
        rest=h.get('rest_detail',{})
        if resolved and h.get('startup_pending') is False and rest.get('state')!='startup':break
        time.sleep(3)
    print('ADMISSION_PENDING',pending,'WHISPER_VERIFIED',proof.get('verified'),'WHISPER_ISSUES',list(proof.get('issues',{}))[:5])
    print('PUBLISHER',json.dumps(h,sort_keys=True),flush=True)
    ok=resolved and h.get('startup_pending') is False and rest.get('state') in ('read_verified','acknowledged')
    print('PASS' if ok else 'ACTIVE, verification or REST recovery pending. Retaining unverified records.')
    return 0 if ok else 2

if __name__=='__main__':raise SystemExit(main())
