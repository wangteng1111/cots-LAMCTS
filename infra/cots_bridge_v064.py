#!/usr/bin/env python3
"""Bridge 0.6.4: distinct admission receipts and nonblocking REST fallback."""
import base64
import socket
import ssl
import threading
import time
import urllib.error

import cots_bridge_v063 as core
from cots_bridge_v063 import bridge,handoff,policy,audit,v3
VERSION="0.6.4-git-primary"
ENQUEUE=bridge.enqueue
PROBE_PATH=policy.DIAGNOSTIC.rsplit("/",1)[0]+"/whisperlarge_diagnostic.json"
PROBE_HASH="df74ae975ac7ca5d0a71ac0ec46d1cb365d3bfc14ebd42d88b6a8408d99c5ecf"

def enqueue(path,data,message):
    return ENQUEUE(policy.destination(path,data),data,message)

def classify(exc):
    """Keep structured transport detail. Never persist headers, URLs or exception text."""
    cause=exc.__cause__ or exc
    if isinstance(cause,urllib.error.HTTPError):
        h=cause.headers or {}
        code=cause.code
        limited=code==429 or (code==403 and (h.get("X-RateLimit-Remaining")=="0" or "Retry-After" in h))
        kind="rate_limit" if limited else "access" if code in (401,403) else "conflict" if code in (409,422) else "http"
        delay=0
        if str(h.get("Retry-After","")).isdigit():
            delay=int(h["Retry-After"])
        if limited and str(h.get("X-RateLimit-Reset","")).isdigit():
            delay=max(delay,int(h["X-RateLimit-Reset"])-int(time.time())+1)
        return dict(kind=kind,http_status=code),max(delay,900 if kind=="access" else 0)
    e=getattr(cause,"reason",cause)
    kind=("dns" if isinstance(e,socket.gaierror) else "tls" if isinstance(e,ssl.SSLError)
          else "timeout" if isinstance(e,TimeoutError) else "connection" if isinstance(e,ConnectionError)
          else "network" if isinstance(cause,urllib.error.URLError) else "readback" if isinstance(e,ValueError)
          else "local")
    return dict(kind=kind,exception=type(e).__name__,errno=getattr(e,"errno",None)),0

def probe():
    item=v3.gh_content(PROBE_PATH)
    if not item or item.get("encoding")!="base64":raise ValueError("probe missing")
    data=base64.b64decode("".join(item["content"].split()),validate=True)
    if not handoff.matches(data,item.get("sha")) or audit.SHA(data)!=PROBE_HASH:
        raise ValueError("probe identity mismatch")

class Fallback:
    """Single flight. HTTP latency must never block Git acknowledgement or the worker."""
    def __init__(self):
        self.thread=None
        self.next_try=0
        self.next_probe=0
        self.failures=0
        self.cursor=0
        self.ack=0
        self.report={"state":"startup"}
    def attempt(self,p):
        op="read_probe" if p is None else "read_compare_write"
        try:
            if p is None:
                probe()
                self.next_probe=time.monotonic()+1800
                state="read_verified"
            elif not p.exists():
                state="superseded"
            else:
                before=p.read_bytes()
                if core.rest_recover(p):
                    self.ack+=1
                    state="acknowledged"
                elif not p.exists() or p.read_bytes()!=before:
                    state="superseded"
                else:
                    state="unconfirmed"
            if state in ("read_verified","acknowledged"):
                self.failures=0
            delay=90 if state=="unconfirmed" else 25
            self.report=dict(state=state,operation=op,observed_at=time.time(),retry_after_sec=delay)
        except FileNotFoundError:
            delay=25
            self.report=dict(state="superseded",operation=op,observed_at=time.time())
        except Exception as exc:
            info,minimum=classify(exc)
            self.failures+=1
            delay=max(minimum,min(1800,30*2**min(self.failures-1,6)))
            self.report=dict(state="error",operation=op,observed_at=time.time(),detail=info,
                             consecutive_failures=self.failures,retry_after_sec=delay)
        self.next_try=time.monotonic()+delay
    def tick(self,files,need):
        now=time.monotonic()
        if self.thread and self.thread.is_alive():return
        if now<self.next_try:return
        p=None
        if need and files and self.next_probe!=0:
            candidates=[]
            for path in files:
                try:
                    if path.is_symlink() or path.stat().st_size>1300000:continue
                    r=handoff.read(path)
                    if not r or not isinstance(r.get("path"),str):continue
                    # Immutable, separately named admissions are reconciled by Git.
                    if r["path"].endswith("_admission.json"):continue
                    candidates.append(path)
                except OSError:continue
            if candidates:
                p=candidates[self.cursor%len(candidates)]
                self.cursor+=1
        if p is None and now<self.next_probe:return
        self.thread=threading.Thread(target=self.attempt,args=(p,),daemon=True)
        self.thread.start()

def seed_marks():
    """Avoid resending inherited campaign ledgers on handoff. Compare Git blob IDs."""
    try:
        v3.run(["git","fetch","--prune","origin"],cwd=v3.MIRROR,timeout=45)
        bridge.LAST_SYNC=time.time()
        tree=handoff.git_tree()
        live=set(bridge.MANAGED)|{v["job_id"] for v in bridge.discover_processes()}
        for jid in live:
            folder=v3.JOBS/jid/"artifacts"
            for p in folder.rglob("*"):
                if p.is_symlink() or not p.is_file() or p.suffix.lower() not in v3.TEXT_ARTIFACT_SUFFIXES:continue
                st=p.stat()
                if st.st_size>v3.MAX_ARTIFACT_BYTES:continue
                path="remote/artifacts/"+jid+"/"+p.relative_to(folder).as_posix()
                if path not in tree and not path.endswith("_admission.json"):continue
                data=p.read_bytes()
                if handoff.matches(data,tree.get(policy.destination(path,data))):
                    bridge.UPLOAD_MARKS[str(p)]=(st.st_mtime_ns,st.st_size)
    except Exception as exc:
        print("Handoff will verify remaining files by replay:",type(exc).__name__,flush=True)

def main():
    core.VERSION=VERSION
    bridge.enqueue=enqueue
    core.main(fallback=Fallback(),initialize=seed_marks)

if __name__=="__main__":main()
