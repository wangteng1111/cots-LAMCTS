"""Read-only Shard 26 checkpoint reuse in isolated Shard 30R1 workers."""
from pathlib import Path
import hashlib, re, time

PINS = Path(__file__).with_name("et_pins26.json")
JOB26 = "nice-error-tolerance-plan-b-20261219-v12-adaptive-shard26"
RESULTS26 = "35b959bbdc202835b02de4266f93661b0cbb265a"
# https://huggingface.co/google/flan-t5-base/blob/main/spiece.model (LFS SHA-256)
SPM = "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"
FLAN = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"


def hubs(w):
    return tuple(dict.fromkeys([w.b.HF_OLD/"hub", w.b.HF_BIG/"hub", w.ex.ORIGINAL/"hf"/"hub"]))


def install(n, w):
    b = w.b
    pins = b.read(PINS)
    if set(pins) != set(w.TARGET[30]) or not w.IS_R1:
        raise RuntimeError("cache reuse scope mismatch")
    pin = pins[n]
    prev = b.JOB.parent/JOB26
    p = w.ex.CANDIDATE/"models"/n
    rev, repo = pin["revision"], pin["repo"]
    if pin["mode"] != "cache_verified" or not re.fullmatch("[a-f0-9]{40}", rev):
        raise RuntimeError("invalid Shard 26 provenance")

    def snapshot(requested, fixed=None, bin_ok=False):
        if requested != repo or (fixed and fixed != rev) or w.cache.ACTIVE != n:
            raise RuntimeError("unexpected Shard 26 checkpoint")
        prior = prev/"candidate-store"/"models"/n/"download_pin.json"
        expected = {}
        if prior.is_file():
            source = b.read(prior)
            if (source["repo"],source["revision"]) != (repo,rev):
                raise RuntimeError("Shard 26 pin drift")
            expected = source.get("expected") or {}
        label = "models--"+repo.replace("/","--")
        failures = []
        for hub in hubs(w):
            try:
                meta = w.cache.check_snapshot(hub/label,rev,repo,bin_ok,expected)
                if len(meta["files"]) < pin["file_count"]:
                    raise RuntimeError("Shard 26 file inventory shrank")
                break
            except (OSError,ValueError,RuntimeError,KeyError) as err:
                failures.append(type(err).__name__)
        else:
            b.emit(n,"cache_miss",dict(repo=repo,revision=rev,errors=failures))
            raise RuntimeError("no intact Shard 26 snapshot, remote checkpoint retrieval disabled")
        b.atom(p/"download_pin.json",dict(repo=repo,revision=rev,source=JOB26,expected=expected,
               files=meta["files"],results_commit=RESULTS26))
        b.emit(n,"download_provenance",dict(mode="cache_verified",repo=repo,revision=rev,
               file_count=len(meta["files"]),source=JOB26,results_commit=RESULTS26,timestamp=time.time()))
        return meta

    w.cache.snapshot = snapshot
    return {"pin_manifest":b.sha(PINS),"resolver":b.sha(__file__)}


def sentencepiece(w, p, meta):
    """Use only the exact FLAN tokenizer bytes. No model download or Hub metadata call."""
    b = w.b
    cfg = b.read(Path(meta["path"])/"config.json")
    if meta["repo"]!="tanganke/flan-t5-base_glue-sst2" or any(cfg.get(k)!=v for k,v in
            dict(model_type="t5",vocab_size=32128,d_model=768,num_layers=12,pad_token_id=0,
                 decoder_start_token_id=0,eos_token_id=1).items()):
        raise RuntimeError("unverified T5 family or special IDs")
    root = p/"verified-flan-tokenizer"
    root.mkdir()
    def record(data, origin):
        if hashlib.sha256(data).hexdigest()!=SPM:
            raise RuntimeError("FLAN tokenizer digest mismatch")
        (root/"spiece.model").write_bytes(data)
        b.atom(p/"tokenizer_source.json",dict(repo="google/flan-t5-base",revision=FLAN,
               path=str(root),files={"spiece.model":SPM},source=origin))
    for hub in hubs(w):
        # A content-addressed blob is valid even when refs or snapshot links are absent.
        for pattern in ("models--*/blobs/"+SPM,"models--*/snapshots/*/spiece.model"):
            for file in sorted(hub.glob(pattern)):
                try:
                    if file.is_file() and file.stat().st_size < 1000000 and b.sha(file)==SPM:
                        return record(file.read_bytes(),"identical_local_blob")
                except OSError:
                    continue
    # The only public file allowed on a cache miss. No credentials or model weights.
    import requests
    failures = []
    for tag,url in (("flan","https://huggingface.co/google/flan-t5-base/resolve/"+FLAN+"/spiece.model"),
                    ("t5","https://storage.googleapis.com/t5-data/vocabs/cc_all.32000/sentencepiece.model")):
        try:
            with requests.get(url,auth=lambda req:req,stream=True,timeout=(5,12)) as reply:
                reply.raise_for_status()
                data = bytearray()
                for chunk in reply.iter_content(65536):
                    data.extend(chunk)
                    if len(data)>1000000:raise RuntimeError("unexpected tokenizer size")
                return record(data,tag)
        except (requests.RequestException,RuntimeError) as exc:
            failures.append(type(exc).__name__)
    raise RuntimeError("FLAN tokenizer unavailable: "+",".join(failures))
