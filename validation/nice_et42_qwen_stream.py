"""Read pinned public HF data over normal HTTPS with explicit byte counts.
No account, authentication headers, proxy changes or credential persistence.
"""
import hashlib
import json
from pathlib import Path
import ssl
import time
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


def download(b,url,dest,n,h,done,total):
    require(domain(url)=="huggingface.co" and not dest.exists() and not dest.is_symlink(),"download path")
    partial=Path(str(dest)+".incomplete")
    require(not partial.exists() and not partial.is_symlink(),"partial already exists")
    digest=hashlib.sha256()
    redirect=Redirect()
    opener=build_opener(redirect)
    pos=0
    for attempt in (1,2):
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
            with opener.open(Request(url,headers=headers),timeout=80) as res:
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
        except (URLError,ConnectionError,TimeoutError,ssl.SSLError) as exc:
            code=getattr(exc,"code",None)
            reason=getattr(exc,"reason",exc)
            emit(code,type(reason).__name__)
            if (isinstance(reason,ssl.SSLCertVerificationError) or
                    isinstance(exc,HTTPError) and code not in (408,500,502,503,504)):
                raise ValueError("remote publication unavailable; retain evidence") from None
            if attempt==2:raise TimeoutError("public download interrupted") from None
            time.sleep(8)
