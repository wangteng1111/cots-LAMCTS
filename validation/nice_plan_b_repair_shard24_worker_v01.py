#!/usr/bin/env python3
"""Shard24 network-aware preparation; reuse proven numerical workers unchanged."""
import os,sys,time,json,hashlib,re,shutil,traceback,socket,urllib.request,urllib.error
from pathlib import Path
import nice_plan_b_v12 as b
import nice_plan_b_expansion_worker_v01 as expansion
import nice_plan_b_readyfirst_shard19_worker_v01 as bart
import nice_plan_b_shard20_retry_worker_v01 as deberta
import nice_et_campaign_extra_v01 as extra
ROOT=b.JOB.parent.parent
ACTIVE=None
TARGET=set(expansion.VISION)|set(expansion.TASKS)|{"bart","deberta"}
class NetworkUnavailable(RuntimeError):pass
def read(p,default=None):
    try:return b.read(p)
    except (OSError,ValueError):return default
def diag():
    # No credentials or proxy values are emitted. HTTPS validation remains enabled.
    checks={}
    for host in ("huggingface.co","api.github.com"):
        try:checks[host]={"dns":True,"address_count":len(set(x[4][0] for x in socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)))}
        except OSError as e:checks[host]={"dns":False,"error_type":type(e).__name__}
    urls={"hf_api":"https://huggingface.co/api/models/timm/resnet50.a1_in1k",
          "hf_config":"https://huggingface.co/timm/resnet50.a1_in1k/resolve/main/config.json",
          "hf_weight_range":"https://huggingface.co/timm/resnet50.a1_in1k/resolve/main/model.safetensors",
          "github_rest_transport":"https://api.github.com/rate_limit"}
    for tag,url in urls.items():
        start=time.monotonic()
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"ET-Shard24-connection-probe",**({"Range":"bytes=0-1023"} if tag=="hf_weight_range" else {})})
            with urllib.request.urlopen(req,timeout=8) as resp:
                data=resp.read(1024)
                checks[tag]={"reachable":True,"status":resp.status,"read_bytes":len(data),"seconds":round(time.monotonic()-start,2)}
        except urllib.error.HTTPError as e:checks[tag]={"reachable":True,"http_error":e.code,"seconds":round(time.monotonic()-start,2)}
        except (OSError,ValueError) as e:checks[tag]={"reachable":False,"error_type":type(e).__name__,"seconds":round(time.monotonic()-start,2)}
    ok=lambda k:checks.get(k,{}).get("status") in (200,206) and checks[k].get("read_bytes",0)>0
    doc={"timestamp":time.time(),"checks":checks,"hub_api_ready":ok("hf_api") and ok("hf_config"),"weight_probe_ready":ok("hf_weight_range"),
         "note":"REST transport probe is unauthenticated; it cannot confirm authenticated publisher recovery. Weight probe covers one public checkpoint only."}
    b.atom(b.ART/"network_preflight.json",doc)
    return doc
def repo_cache(repo):
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE)/("models--"+repo.replace("/","--"))
def sha1git(p):
    h=hashlib.sha1();h.update(("blob %d\0"%p.stat().st_size).encode())
    with p.open("rb") as f:
        for z in iter(lambda:f.read(8*1024*1024),b""):h.update(z)
    return h.hexdigest()
def wanted(name,bin_ok=False):
    return "/" not in name and (name.endswith((".json",".txt",".model",".tiktoken")) or name=="model.safetensors" or name.startswith("model-") and name.endswith(".safetensors") or bin_ok and name=="pytorch_model.bin")
def check_snapshot(base,revision,repo,bin_ok=False,expected=None):
    if not re.fullmatch(r"[a-f0-9]{40}",revision):raise RuntimeError("invalid immutable revision")
    p=base/"snapshots"/revision
    if not p.is_dir():raise FileNotFoundError("snapshot absent")
    files={f.name:f for f in p.iterdir() if f.is_file() and wanted(f.name,bin_ok)}
    if "config.json" not in files:raise FileNotFoundError("missing config")
    safe="model.safetensors" in files
    shards=[]
    if not safe and "model.safetensors.index.json" in files:
        idx=b.read(files["model.safetensors.index.json"]);shards=sorted(set(idx["weight_map"].values()))
        if not shards or any(x not in files or "/" in x for x in shards):raise FileNotFoundError("missing checkpoint shard")
    if not safe and not shards and not (bin_ok and "pytorch_model.bin" in files):raise FileNotFoundError("weights incomplete")
    if ACTIVE in expansion.TASKS and "preprocessor_config.json" not in files:raise FileNotFoundError("processor missing")
    if ACTIVE=="bart" and not ("tokenizer.json" in files or {"vocab.json","merges.txt"}<=set(files)):raise FileNotFoundError("BART tokenizer incomplete")
    if ACTIVE=="deberta" and not any(x in files for x in ("tokenizer.json","spm.model","sentencepiece.bpe.model","vocab.txt")):raise FileNotFoundError("DeBERTa tokenizer incomplete")
    if expected and any(k not in files or files[k].stat().st_size!=size for k,size in expected.items()):raise FileNotFoundError("remote manifest bytes incomplete")
    hashes={}
    for k,f in sorted(files.items()):
        # HF cache blobs carry either a git-blob SHA1 or an LFS SHA256. Refuse
        # altered, non-HF, or incomplete cache files instead of trusting names.
        blob=f.resolve()
        if not f.is_symlink() or blob.parent!=(base/"blobs").resolve() or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}",blob.name):raise RuntimeError("unverifiable local HF cache blob")
        h=b.sha(f)
        if (h if len(blob.name)==64 else sha1git(f))!=blob.name:raise RuntimeError("cached blob hash mismatch")
        hashes[k]=h
    return {"repo":repo,"revision":revision,"path":str(p),"files":hashes}
def snapshot(repo,fixed=None,bin_ok=False):
    from huggingface_hub import HfApi,snapshot_download
    p=b.md(ACTIVE);pinfile=p/"download_pin.json";pin=read(pinfile,{}) or {}
    if pin and (pin["repo"]!=repo or fixed and pin["revision"]!=fixed):raise RuntimeError("download pin changed")
    base=repo_cache(repo)
    caches=list(dict.fromkeys([base,b.HF_BIG/"hub"/base.name,expansion.ORIGINAL/"hf"/"hub"/base.name]))
    for cached in caches:
        ref=cached/"refs/main"
        revision=fixed or pin.get("revision") or (ref.read_text().strip() if ref.is_file() else None)
        if not revision:continue
        try:
            meta=check_snapshot(cached,revision,repo,bin_ok,pin.get("expected"))
            b.atom(pinfile,{"repo":repo,"revision":revision,"expected":pin.get("expected",{}),"source":"verified_local_hf_cache"})
            b.emit(ACTIVE,"download_provenance",{"mode":"cache_verified","repo":repo,"revision":revision,"file_count":len(meta["files"]),"timestamp":time.time()})
            return meta
        except (OSError,RuntimeError,ValueError,KeyError):pass
    if os.environ.get("ET_CACHE_ONLY")=="1":raise NetworkUnavailable("no verified complete local snapshot")
    # If a previous API response has pinned a revision, never replace that pin.
    # If not, ask the official hub for metadata and persist the pin before fetching.
    info=HfApi().model_info(repo,revision=fixed or pin.get("revision"),files_metadata=True,timeout=60)
    rev=info.sha
    if not rev or not re.fullmatch(r"[a-f0-9]{40}",rev) or fixed and rev!=fixed or pin and rev!=pin["revision"]:raise RuntimeError("remote revision identity mismatch")
    fs={f.rfilename:f.size for f in info.siblings if wanted(f.rfilename,bin_ok) and f.size is not None}
    safe=[n for n in fs if n=="model.safetensors" or n.startswith("model-") and n.endswith(".safetensors")]
    if safe:fs.pop("pytorch_model.bin",None)
    elif not (bin_ok and "pytorch_model.bin" in fs):raise RuntimeError("no supported checkpoint weights")
    base.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(base.parent).free<sum(fs.values())+10*1024**3:raise RuntimeError("disk reserve")
    b.atom(pinfile,{"repo":repo,"revision":rev,"expected":fs,"source":"hub_metadata"})
    snapshot_download(repo,revision=rev,allow_patterns=list(fs),max_workers=1)
    meta=check_snapshot(base,rev,repo,bin_ok,fs)
    b.emit(ACTIVE,"download_provenance",{"mode":"hub_revision_pinned","repo":repo,"revision":rev,"file_count":len(meta["files"]),"timestamp":time.time()})
    return meta
def prep_deberta(n,p):
    import torch
    meta=snapshot(deberta.b.REG[n]["checkpoint"],bin_ok=True)
    safe="model.safetensors" in meta["files"]
    if not safe and "pytorch_model.bin" not in meta["files"]:raise RuntimeError("unsupported DeBERTa weight layout")
    b.atom(p/"sst_checkpoint.json",{"repo":meta["repo"],"revision":meta["revision"],"path":meta["path"],"safetensors":safe,"hashes":meta["files"]})
    m=deberta.sst_model(n,torch.device("cpu"),True)
    b.atom(p/"ready.json",{"checkpoint":meta["repo"],"model_hash":m.pert.model_hash,"manifest_sha256":m.manifest,"revision":meta["revision"],"checkpoint_hash":b.digest(b.read(p/"sst_checkpoint.json"))})
def main():
    global ACTIVE
    if sys.argv[1:]==["--network"]:
        diag();return
    if sys.argv[1:]==["--self-test"]:
        assert len(TARGET)==18
        assert wanted("model-00001-of-00002.safetensors") and not wanted("pytorch_model.bin") and wanted("pytorch_model.bin",True)
        print("RECOVERY_WRAPPER_SELF_TEST_PASS",flush=True);return
    mode,n=sys.argv[1:3];ACTIVE=n
    if n not in TARGET:raise RuntimeError("Shard24 strict allowlist")
    if mode=="prepare":
        if n=="bart":
            bart.snapshot=lambda name:snapshot(bart.CHECKPOINTS[name],bart.FIXED.get(name))
            bart.prepare(n)
        elif n=="deberta":
            deberta.prepare_sst=prep_deberta;deberta.prepare(n)
        else:
            extra.safe_snapshot=lambda repo:snapshot(repo)
            # AST's dataset downloader also must not contact the network in cache-only mode.
            if os.environ.get("ET_CACHE_ONLY")=="1":os.environ["HF_HUB_OFFLINE"]="1"
            expansion.prepare(n)
    elif mode=="compute":
        a=int(sys.argv[4]);gpu=int(sys.argv[3])
        if a not in expansion.BASE:raise RuntimeError("base levels only")
        if n=="bart":bart.compute(n,gpu,a)
        elif n=="deberta":deberta.compute(n,gpu,a)
        else:expansion.compute(n,gpu,a)
    else:raise RuntimeError("invalid worker mode")
if __name__=="__main__":
    try:main()
    except Exception as e:
        if ACTIVE:
            b.emit(ACTIVE,sys.argv[1]+"_error",{"model":ACTIVE,"error_type":type(e).__name__,"traceback_locations":[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name} for x in traceback.extract_tb(e.__traceback__)],"timestamp":time.time()})
        else:b.atom(b.ART/"network_worker_error.json",{"error_type":type(e).__name__,"timestamp":time.time()})
        raise SystemExit(1)
