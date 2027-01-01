"""Read pinned public HF data over normal HTTPS with explicit byte counts.
No account, authentication headers, proxy changes or credential persistence.
"""
import hashlib
import json
from pathlib import Path
import ssl
import time
from http.client import IncompleteRead
from urllib.error import HTTPError,URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler,Request,build_opener

import nice_et40_audit as a
from nice_et40_audit import require


def domain(url):
    part=urlsplit(url)
    host=(part.hostname or "").lower()
    require(part.scheme=="https" and part.port in (443,None) and part.username is None
        and any(host==top or host.endswith("."+top) for top in ("huggingface.co","hf.co")),
        "unrecognized storage location")
    return host


class Redirect(HTTPRedirectHandler):
    def __init__(self):
        self.host="huggingface.co"

    def redirect_request(self,req,fp,code,msg,headers,newurl):
        self.host=domain(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def prior(root,jid,rev,repo):
    f=root/jid
    req,k=a.request(f)
    ex=a.read(f/"worker-exit.json")
    data=(f/"artifacts/qwen_report.json").read_bytes()
    doc=json.loads(data)
    require(a.digest(data)=="201e0ab697361d81e7fabdfbf2ae613077dac68122b1c3b8c3d26aece20c08ee"
            and ex["job_id"]==doc["job_id"]==jid and ex["returncode"]==1 and not ex["stopped"]
            and not ex["timed_out"] and doc["request_sha256"]==k and req["code_commit"]==doc["code_commit"]==ex["code_commit"]
            and doc["stages"]["transfer"]["state"]=="network_pending" and doc["revision"]==rev
            and doc["checkpoint"]==repo, "previous transfer drift")
    path=f/"pinned-access"
    file=path/"metadata.json"
    require(file.resolve(strict=True)==file and file.stat().st_size<4<<20,"prior metadata layout")
    return path,file.read_bytes()


def validate_http(res,offset,length):
    if res.status==206:
        require(res.headers.get("Content-Range")=="bytes %d-%d/%d"%(offset,length-1,length),
                "unexpected content range")
    else:
        require(res.status==200 and offset==0,"missing resume range")
    require(res.headers.get("Content-Encoding","identity")=="identity","encoded file")
    if res.headers.get("Content-Length") is not None:
        require(int(res.headers["Content-Length"])==length-offset,"content length changed")



SECOND_CODE = "96d34368d63046608009b0b89762d79d288b7f72"
EXPECTED_INVENTORY = "cd9a9edadadacd9dca574528143bc7d9bd1912a6e064b4e1f27b5205a7ad34a1"
FIRST_CODE = "8586ef46e0ba0994099046cc4e59bfb4c1f05434"


def closed_transfer(root,job,commit,rev,repo):
    f=root/job
    req,key=a.request(f)
    ex=a.read(f/"worker-exit.json")
    report=a.read(f/"artifacts/qwen_report.json")
    inv=(f/"artifacts/qwen_inventory.json").read_bytes()
    require(a.digest(inv)==EXPECTED_INVENTORY and f.resolve(strict=True)==f
            and ex["job_id"]==report["job_id"]==job and ex["returncode"]==1
            and not ex["stopped"] and not ex["timed_out"] and report["passed"] is False
            and req["entrypoint"]=="scripts/cuda_venv_exec.py"
            and req["args"]==["validation/nice_et42_qwen9.py"]
            and report["request_sha256"]==key and req["code_commit"]==ex["code_commit"]==report["code_commit"]==commit
            and report["revision"]==rev and report["checkpoint"]==repo
            and report["formal_rows_added"]==report["new_candidate_rows"]==0,
            "continuation requires an eligible prior exit")
    if commit==FIRST_CODE:
        require(a.digest((f/"artifacts/qwen_report.json").read_bytes())==
                "496f0bc70c71a13356f8ad89d0d5c489ec08cb8349355013843d241fafa96edb","receipt changed")
    if commit==SECOND_CODE:
        require(a.digest((f/"artifacts/qwen_report.json").read_bytes())==
                "94b871490b7227fffb76c650f7f53170aa84320eb4634a0c8ab9188b11d99b27","receipt changed")
    st=report["stages"].get("transfer",{})
    require(st.get("state") in {"network_pending","prepared"} or
            (not st and report.get("error",{}).get("error")=="TimeoutExpired")
            or st.get("error") in ("IncompleteRead","RemoteDisconnected","URLError"),
            "not a recoverable interruption")
    src=f/"pinned-access"/"snapshot"
    require(src.resolve(strict=True)==src and src.is_dir(),"missing prior snapshot")
    return src


def import_prefix(old,dest,total,sha):
    # The prefix is tentative. It cannot be used for scoring until the entire
    # file, including every previously written byte, matches the LFS SHA-256.
    partial=Path(str(dest)+".incomplete")
    digest=hashlib.sha256()
    if old is None or not old.exists():
        return 0,digest
    size=old.stat().st_size
    require(old.is_file() and old.resolve(strict=True)==old and 0<=size<=total,"unsafe old prefix")
    if not size:return 0,digest
    with old.open("rb") as i, partial.open("xb") as o:
        for buf in iter(lambda:i.read(4<<20),b""):
            o.write(buf)
            digest.update(buf)
    require(partial.stat().st_size==old.stat().st_size==size,"prefix changed")
    if size==total:
        require(digest.hexdigest()==sha,"bad full prefix")
        partial.rename(dest)
    return size,digest


def download(b,url,dest,n,h,done,total,old=None):
    require(domain(url)=="huggingface.co" and not dest.exists() and not dest.is_symlink(),"download path")
    partial=Path(str(dest)+".incomplete")
    require(not partial.exists() and not partial.is_symlink(),"partial already exists")
    pos,digest=import_prefix(old,dest,n,h)
    if pos==n:return
    redirect=Redirect()
    opener=build_opener(redirect)
    stalled=0
    for attempt in range(1,33):
        begin=pos
        b.old.check()
        mark=time.monotonic()
        headers={"Accept-Encoding":"identity","User-Agent":"ET-public-validation/1.0"}
        if pos:headers["Range"]="bytes=%d-"%pos
        redirect.host="huggingface.co"
        def emit(status,reason=None):
            b.emit("qwen","progress",dict(job_id=b.JOB.name,phase="transfer",item=dest.name,cache_bytes=done+pos,
               planned_bytes=total,timestamp=time.time(),attempt=attempt,http=status,origin=redirect.host,error=reason))
        emit(None)
        try:
            with opener.open(Request(url,headers=headers),timeout=120) as res:
                validate_http(res,pos,n)
                emit(res.status)
                with partial.open("ab" if pos else "xb") as f:
                    require(f.tell()==pos,"partial size changed")
                    while pos<n:
                        b.old.check()
                        data=res.read(min(2<<20,n-pos))
                        if not data:raise ConnectionError("early eof")
                        f.write(data)
                        pos+=len(data)
                        digest.update(data)
                        if time.monotonic()-mark>=25:
                            f.flush()
                            emit(res.status)
                            mark=time.monotonic()
                require(pos==n and digest.hexdigest()==h,"incorrect file digest")
                partial.rename(dest)
                return
        except (URLError,ConnectionError,TimeoutError,ssl.SSLError,IncompleteRead) as exc:
            code=getattr(exc,"code",None)
            reason=getattr(exc,"reason",exc)
            emit(code,type(reason).__name__)
            if (isinstance(reason,ssl.SSLCertVerificationError) or
                    isinstance(exc,HTTPError) and code not in (408,500,502,503,504)):
                raise ValueError("remote publication unavailable; retain evidence") from None
            stalled=0 if pos-begin>=8*(1<<20) else stalled+1
            if stalled>=6 or attempt==32:
                raise TimeoutError("no sustained transfer") from None
            time.sleep(min(90,10*2**max(stalled-1,0)))
