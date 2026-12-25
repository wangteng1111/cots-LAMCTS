"""Read-only HTTPS diagnostics for the Shard 31 worker. No model or token downloads."""
import json, os, queue, re, socket, ssl, threading, time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

# Same repositories and immutable versions as the Shard 31 adapter. Gemma 3
# 4B/12B do not have a static pin: resolve the version once before probing it.
TARGETS = {
    "llama32_1b": ("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08"),
    "llama32_3b": ("meta-llama/Llama-3.2-3B", "13afe5124825b4f3751f836b40dafda64c1ed062"),
    "llama31_8b": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    "gemma2_2b": ("google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf"),
    "gemma2_9b": ("google/gemma-2-9b", "33c193028431c2fde6c6e51f29e6f17b60cbfac6"),
    "gemma3_4b": ("google/gemma-3-4b-pt", None),
    "gemma3_12b": ("google/gemma-3-12b-pt", None),
}
HOST = "huggingface.co"
ORIGIN = "https://" + HOST
SHA = re.compile("[0-9a-f]{40}")
WEIGHT = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")


def error_kind(exc):
    # Deliberately never serialize exceptions, their URLs, headers or responses.
    kinds = {"SSLError":"tls", "SSLCertVerificationError":"certificate", "ProxyError":"proxy",
             "gaierror":"dns", "NameResolutionError":"dns", "ConnectTimeout":"connect_timeout",
             "ReadTimeout":"read_timeout", "TimeoutError":"timeout", "ConnectionRefusedError":"refused",
             "ConnectionResetError":"reset", "ConnectionError":"connection"}
    seen, stack, result = set(), [exc], "client_error"
    while stack:
        e = stack.pop()
        if not isinstance(e, BaseException) or id(e) in seen:
            continue
        seen.add(id(e))
        result = kinds.get(type(e).__name__, result)
        stack.extend([e.__cause__, e.__context__, getattr(e, "reason", None), *e.args])
    return result


def http(method, path, auth, metadata=False):
    import requests
    # Only official origin. Suppress automatic .netrc lookup, retain normal
    # HTTPS proxy and CA settings. Never follow or log a Location URL.
    def apply(req):
        if auth:
            req.headers["Authorization"] = auth
        return req
    try:
        with requests.request(method, ORIGIN + path, auth=apply, timeout=(4, 6),
                              allow_redirects=False, verify=True, stream=True) as resp:
            code = resp.status_code
            out = {"http":code}
            category = resp.headers.get("X-Error-Code")
            if category in ("GatedRepo", "RepoNotFound", "RevisionNotFound", "EntryNotFound"):
                out["hf_error"] = category
            if 300 <= code < 400:
                target = urlsplit(resp.headers.get("Location",""))
                host = target.hostname or ""
                out["hf_storage_redirect"] = bool(target.scheme=="https" and
                    (host.endswith(".hf.co") or host.endswith(".huggingface.co")) and
                    resp.headers.get("X-Linked-Size","").isdigit())
            rev = resp.headers.get("X-Repo-Commit","")
            if SHA.fullmatch(rev):
                out["commit"] = rev
            if code == 200 and metadata:
                data = resp.json()
                if isinstance(data, dict):
                    return out, data
                out["error"] = "invalid_metadata"
            return out, {}
    except Exception as exc:
        return {"error":error_kind(exc)}, {}


def local(repo, rev):
    """Lightweight inventory only. Do not hash large files or claim admission."""
    root = Path(os.environ.get("COTS_JOB_DIR", ".")).absolute().parent
    hubs = [root/"nice-weight-variation-plan-a3-20261202-v10/benchmark-cache/huggingface/hub",
            root/"nice-weight-variation-plan-a-20261201-v11/benchmark-cache/huggingface/hub",
            root/"nice-et-b-v12-store/hf/hub"]
    if os.getenv("HF_HUB_CACHE"):
        hubs.append(Path(os.environ["HF_HUB_CACHE"]))
    seen = set()
    for hub in hubs:
        p = hub/("models--"+repo.replace("/","--"))/"snapshots"
        for folder in ([p/rev] if rev else p.glob("*")):
            if SHA.fullmatch(folder.name) and any(x.is_file() for x in folder.glob("model*.safetensors")):
                seen.add(folder.name)
    return {"any_weight_file":bool(seen), "same_revision":bool(rev in seen) if rev else None,
            "integrity_checked":False}


def classify(reply, rev):
    code = reply.get("http")
    if code == 401: return "unauthorized_401"
    if code == 403: return "forbidden_403"
    if code == 404: return "not_found_or_hidden_404"
    if code == 429: return "rate_limited"
    if not code: return "unknown_network_or_client"
    if reply.get("commit") != rev: return "unverified_response"
    if code == 200 or (code in (301,302,303,307,308) and reply.get("hf_storage_redirect")):
        return "weight_head_verified"
    return "unverified_response"


def check_repo(key, auth):
    repo, pin = TARGETS[key]
    path = "/api/models/" + repo + ("/revision/" + pin if pin else "")
    meta, data = http("GET", path, auth, True)
    out = {"repo":repo, "pinned_revision":pin, "api":meta, "access":"unknown"}
    rev = data.get("sha", "")
    if meta.get("http") != 200:
        out["access"] = classify(meta, pin)
    elif not SHA.fullmatch(rev) or (pin and rev != pin):
        out["access"] = "revision_unverified"
    else:
        out["revision"] = rev
        weights = sorted(k["rfilename"] for k in data.get("siblings",[])
                         if isinstance(k,dict) and WEIGHT.fullmatch(k.get("rfilename","")))
        if weights:
            path = "/" + repo + "/resolve/" + rev + "/" + weights[0]
            head, _ = http("HEAD", path, auth)
            out.update(file=weights[0], weight_head=head, access=classify(head,rev))
        else:
            out["access"] = "weight_name_unavailable"
    out["cache"] = local(repo, out.get("revision",pin))
    return out


def probe(artifact_dir=None, budget=100):
    """Run in the CPU preparation environment and publish incremental safe fields."""
    folder = Path(artifact_dir or os.environ["COTS_JOB_ARTIFACT_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"hf_access30r1.json"
    report = dict(schema=1, started_at=time.time(), state="running", models={},
                  scope="one exact weight HEAD per model, no CDN download, cache presence only")
    deadline = time.monotonic() + min(110,max(1,budget))
    def save():
        report["timestamp"] = time.time()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
        os.replace(tmp,path)
    save()
    try:
        from huggingface_hub.utils import build_hf_headers
        from huggingface_hub import constants, get_token
        # No manual token search. Respect the same implicit-token policy as model_info.
        auth = next((v for k,v in build_hf_headers().items() if k.lower()=="authorization"),None)
        report.update(token_present=bool(get_token()),effective_auth=bool(auth),
                      official_endpoint=constants.ENDPOINT.rstrip("/")==ORIGIN,
                      offline=bool(constants.HF_HUB_OFFLINE),
                      https_proxy=bool((getproxies().get("https") or getproxies().get("all")) and not proxy_bypass(HOST)))
        if report["offline"] or not report["official_endpoint"]:
            report["state"]="skipped_environment"
            save()
            return report
        def dns():
            return {"addresses_found":len(socket.getaddrinfo(HOST,443,type=socket.SOCK_STREAM))}
        def tls():
            if report["https_proxy"]:
                return {"status":"proxy_in_use_verify_via_https"}
            with socket.create_connection((HOST,443),timeout=5) as sock:
                with ssl.create_default_context().wrap_socket(sock,server_hostname=HOST) as secured:
                    return {"status":"verified", "version":secured.version()}
        checks = {"dns":dns, "tls":tls,
                  "public_api":lambda:http("GET","/api/models/google/flan-t5-base",None)[0]}
        if auth:
            checks["whoami"]=lambda:http("GET","/api/whoami-v2",auth)[0]
        else:
            report["whoami"]={"status":"no_effective_auth"}
        checks.update({n:(lambda key=n:check_repo(key,auth)) for n in TARGETS})
        tasks, done = queue.Queue(), queue.Queue()
        for item in checks.items():tasks.put(item)
        def worker():
            while time.monotonic() < deadline:
                try:key,fn = tasks.get_nowait()
                except queue.Empty:return
                try:value = fn()
                except Exception as exc:value={"error":error_kind(exc)}
                done.put((key,value))
        # Daemon threads bound the main wait even if libc stalls in DNS.
        for _ in range(3):threading.Thread(target=worker,daemon=True).start()
        waiting = set(checks)
        while waiting:
            try:key,val = done.get(timeout=max(0,deadline-time.monotonic()))
            except queue.Empty:break
            waiting.discard(key)
            (report["models"] if key in TARGETS else report)[key]=val
            save()
        report.update(state="timeout" if waiting else "finished",pending=sorted(waiting),
                      verified=[n for n in TARGETS if report["models"].get(n,{}).get("access")=="weight_head_verified"])
    except Exception as exc:
        report.update(state="probe_error",error=error_kind(exc))
    save()
    return report


if __name__=="__main__":
    result = probe()
    print("HF_PROBE",result["state"],len(result.get("verified",[])),flush=True)
    raise SystemExit(0 if result["state"]=="finished" else 1)
