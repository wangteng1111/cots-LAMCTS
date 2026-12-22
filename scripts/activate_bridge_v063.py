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
JID="nice-error-tolerance-plan-b-20261220-v12-adaptive-shard27"
JOB=ROOT/'jobs'/JID
COMMIT='d326cf93deb258f0a322e5d35f09513bd2b67521'
HASHES={
    "infra/cots_workstation_bridge.py": "1fc31017da875727ffa9af9a74c6eaabcc38848d27a53474bf1453d3d42a8931",
    "infra/cots_workstation_bridge_v04.py": "3d53e368e3ac59e104b966497d7ee1af9a6a1fc9881f0cf8b037f8ff5289cdbf",
    "infra/cots_workstation_bridge_v05.py": "7bd93fb2325f71ad37f24ebcfbd822d862a73595ce11970bbee3157618a0e9ee",
    "infra/cots_workstation_bridge_v06.py": "0bd1e7a462a6592234c44606eac7bfc740b2c7b0105db416b06e70dfdccd0ef5",
    "infra/cots_workstation_bridge_v06_git_primary.py": "44b744ca3dec63a30d7b232cce14d3dd5903fbecab8d09cfa3ceaf96a4e50023",
    "infra/cots_bridge_worker.py": "3356d46db69a2cf31b164c60986c0c0887733b03bd59c91c7df6eee621df123b",
    "infra/cots_bridge_git_policy_v02.py": "3c37cc46a651ff2bf376413ff7dcbb6e885c71bd4b60b18c6a5cb9ddcfe124b6",
    "infra/cots_rest_outbox_git_recovery_v01.py": "e879a89f6a3118833c7ff422cbe97deeeb86dffc09c8ab46f4ce17a72c0dd236",
    "infra/cots_et_git_batch_v01.py": "322445374823e8c248454123cb2cf1305719c4fe01ade18ddb0e99b9519ef03e",
    "infra/qfilm_convergence_status.py": "83ebc632f1b4e7dc4a9112b59da974be12b0183698e1dd274227492469b0d302",
    "scripts/test_bridge_v06.py": "42765e564f343a6a0ca499f1192af4e16faefa59ab36bd3723057212442f4ca5",
    "infra/cots_bridge_v062_handoff.py": "0e0b76745c4849c416b8cd1d67b9e20c8ec2ac9532f5cbabf58008a5685265fa",
    "scripts/test_bridge_v062_handoff.py": "46d22a8c489c35604467f7d92425a4e18bddeff2f96897104661a691c77c20e4",
    "infra/cots_terminal_audit_v063.py": "4fa046482696b2d279776cccc999db0ee1c797456187c6bc4dbafbdbcb3d483b",
    "infra/cots_bridge_v063.py": "c3d8700c49aba5b1e841efc7e38be9d233f441d2bbd493f3e1e0479364d119c7",
    "scripts/test_bridge_v063.py": "595518853e7303f201b024978409f4153451521ee60872c6657c6fe9d673bb72"
}
VERSION="0.6.3-git-primary"
DROP=Path('/etc/systemd/system')/(UNIT+'.d')/'zzzzz-cots-bridge-v063.conf'
ENTRY='infra/cots_bridge_v063.py'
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
    keys='User,KillMode,MainPID,ExecStart,ExecStop,ExecStopPost,ExecStartPre,ExecStartPost,ActiveState,SubState,Type,DynamicUser,RemoveIPC,RuntimeDirectory,PrivateTmp'
    return dict(x.split('=',1) for x in ctl('show',UNIT,'--property='+keys).splitlines() if '=' in x)
def proc(pid):
    try:
        p=Path('/proc')/str(int(pid))
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return fields[19],(p/'cmdline').read_bytes().split(b'\0')
    except (ValueError,TypeError,IndexError,OSError):return None
def worker():
    w=read(JOB/'worker-process.json')
    req=read(JOB/'worker-request.json')
    st=read(JOB/'supervisor-status.json')
    if read(JOB/'worker-exit.json').get('job_id')==JID:
        require(st.get('state') in ('finished','failed','stopped','timed_out'),'wait for terminal publication')
        return None
    require(w.get('job_id')==req.get('job_id')==st.get('job_id')==JID and st.get('state')=='running','unverified Shard27 state')
    require(req.get('request_sha256') and req['request_sha256']==st.get('request_sha256') and
        req['code_commit']==st['code_commit']=='b1f48fb2efe6a6f6f2d3b98367cb6db307b631b3','unverified Shard27 request')
    p=proc(w['wrapper_pid'])
    require(p and p[0]==str(w['wrapper_start_ticks']) and os.fsencode(JOB/'worker-request.json') in p[1]
        and any(x.endswith(b'/cots_bridge_worker.py') for x in p[1]),'unverified Shard27 wrapper')
    return (w['wrapper_pid'],p[0])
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
    dest=Path(tempfile.mkdtemp(prefix='cots-v063-',dir='/opt'))
    try:
        for name,sha in HASHES.items():
            raw=as_user('/usr/bin/git','--no-replace-objects','-C',str(ROOT/'repo'),'cat-file','blob',COMMIT+':'+name)
            require(hashlib.sha256(raw).hexdigest()==sha,'source verification failed '+name)
            p=dest/name;p.parent.mkdir(mode=0o755,exist_ok=True);p.parent.chmod(0o755)
            p.write_bytes(raw);p.chmod(0o644)
        dest.chmod(0o755)
        for test in ('scripts/test_bridge_v06.py','scripts/test_bridge_v062_handoff.py','scripts/test_bridge_v063.py'):
            print(as_user(PY,'-I','-B',str(dest/test),timeout=180).decode(),flush=True)
        return dest
    except BaseException:
        shutil.rmtree(dest);raise
def safe(d):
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
    until=time.monotonic()+150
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
        print('Already active; no installation changes or restart.',read(STATE/'publisher_health_v06.json'))
        print('Shard27 verified:',read(STATE/'terminal-audit-v063'/(JID+'.json')).get('verified',False))
        return
    require(old['version']=='0.6.2-git-primary' and 'cots_bridge_v062_handoff.py' in d['ExecStart']
            and d['KillMode']=='process','expected the managed 0.6.2 service')
    safe(d);before=worker();check_other()
    require(not before,'wait for the active worker to finish')
    print('Preflight',old['version'],'wrapper',before,'outbox',len(list((STATE/'outbox_v06').glob('*.json'))),flush=True)
    dest=stage(d['User'])
    if '--check' in sys.argv:
        shutil.rmtree(dest);print('CHECK PASS. No service changes.');return
    write_drop(dest)
    restarting=False
    try:
        ctl('daemon-reload')
        ready=props();safe(ready);check_other()
        require(ready['KillMode']=='process' and str(dest/ENTRY) in ready['ExecStart'] and ready['User']==d['User']
            and identity(ready)==old and worker()==before,'unsafe handoff, no restart')
        start=time.time();restarting=True
        ctl('restart',UNIT)
        monitor(start,before)
    except BaseException:
        # Roll back only our own descriptor. Never switch to control-group
        # termination with an active worker, and never signal its process group.
        if not restarting or d['KillMode']=='process' or not before:
            DROP.unlink();ctl('daemon-reload')
            if restarting:
                require(not before or props()['KillMode']=='process','unsafe rollback')
                ctl('restart',UNIT)
        else:
            print('Retaining process-only kill mode. Inspect unit before any rollback.',flush=True)
        raise
    print('Checking startup receipt and Shard27 manifest. Fresh status writes may remain queued.',flush=True)
    for _ in range(90):
        h=read(STATE/'publisher_health_v06.json')
        proof=read(STATE/'terminal-audit-v063'/(JID+'.json'))
        if h.get('startup_pending') is False and proof.get('verified') is True and proof.get('checked_at',0)>=start:
            print('VERIFIED Shard27 files',proof.get('file_count'),'manifest',proof.get('manifest'))
            break
        time.sleep(3)
    print('PUBLISHER',json.dumps(h,sort_keys=True))
    print('OUTBOX NOW',len(list((STATE/'outbox_v06').glob('*.json'))))
    if not (h.get('startup_pending') is False and proof.get('verified') is True and proof.get('checked_at',0)>=start):
        print('ACTIVE, verification pending. Unverified data remains queued. Check publisher health.')
        return 2
    print('PASS: service active, startup acknowledged, Shard27 readback verified.')
if __name__=='__main__':raise SystemExit(main())
