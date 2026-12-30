"""ET repair window. Read existing snapshots first and pin every download.

The inventory may cache public indexes under this job. Only prepare()
may populate the shared weight cache. No remote code is loaded.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

GATED = ("llama32_1b", "llama32_3b", "llama31_8b", "gemma2_2b",
         "gemma2_9b", "gemma3_4b", "gemma3_12b")
QWEN = {"qwen35_4b": 2, "qwen35_9b": 4}
INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
BINARY = "pytorch_model.bin"


def _unique(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError("duplicate index key")
        data[k] = v
    return data


def _shards(content):
    """Return unique names from the actual weight map, never a filename glob."""
    mapping = json.loads(content, object_pairs_hook=_unique)["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("empty weight map")
    files = sorted(set(mapping.values()))
    ids, variants = set(), set()
    for name in files:
        m = re.fullmatch(r"(model(?:\.safetensors)?)-(\d{5})-of-(\d{5})\.safetensors", name)
        if not m or int(m[3]) != len(files):
            raise ValueError("unsupported or incomplete index")
        ids.add(int(m[2]))
        variants.add(m[1])
    if len(variants) != 1 or ids != set(range(1, len(files)+1)):
        raise ValueError("invalid shard sequence")
    return files


def _manifest(n, listing, get_index):
    """Use this one selector for disk space, downloads and final verification."""
    names = {k for k in listing if re.fullmatch(r"[a-zA-Z0-9_.-]+\.(?:json|txt|model|tiktoken)", k)}
    if "config.json" not in names:
        raise FileNotFoundError("config")
    if n in ("sam2", "wavlm") and "preprocessor_config.json" not in names:
        raise FileNotFoundError("preprocessor")
    if n not in ("sam2", "wavlm") and not {"tokenizer.json", "tokenizer.model"}.intersection(names):
        raise FileNotFoundError("tokenizer")
    if INDEX in names:
        if SINGLE in listing:
            raise ValueError("ambiguous checkpoint")
        files = _shards(get_index())
        if n in QWEN and len(files) != QWEN[n]:
            raise ValueError("unexpected number of shards")
        if not set(files).issubset(listing):
            raise FileNotFoundError("missing shard")
        names.update(files)
    elif SINGLE in listing and n not in QWEN:
        names.add(SINGLE)
    elif n == "wavlm" and BINARY in listing:
        names.add(BINARY)
    else:
        raise FileNotFoundError("no complete weights")
    return sorted(names)


def _identity(w, n):
    repo = w.REPOS.get(n) or w.b.REG[n]["checkpoint"]
    pin = w.old.PINS.get(n)
    receipts = []
    for i in range(36, 41):
        r = w.read_optional(w.ROOT/w.jid(i)/"artifacts"/(n+"_access.json"))
        if not r:
            continue
        pin = pin or r["revision"]
        if repo != r["repo"] or pin != r["revision"]:
            raise ValueError("historical identity mismatch")
        receipts.append(r)
    if pin is not None and not re.fullmatch("[0-9a-f]{40}", pin):
        raise ValueError("invalid pin")
    return repo, pin, receipts


def _roots(w, repo):
    base = w.cache.repo_cache(repo)
    return list(dict.fromkeys([base, w.b.HF_OLD/"hub"/base.name,
                               w.b.HF_BIG/"hub"/base.name, w.ex.ORIGINAL/"hf/hub"/base.name]))


def _verify(w, base, path):
    blob = path.resolve(strict=True)
    if not path.is_symlink() or blob.parent != (base/"blobs").resolve():
        raise ValueError("invalid cache symlink")
    digest = w.b.sha(path)
    expected = digest if len(blob.name) == 64 else w.cache.sha1git(path)
    if not re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", blob.name) or expected != blob.name:
        raise ValueError("invalid cache digest")
    return digest


def _local(w, n, base, repo, rev, receipts, expected=None, probe=False):
    folder = base/"snapshots"/rev
    files = {p.name: p for p in folder.iterdir() if p.is_file()}

    def get_index():
        _verify(w, base, files[INDEX])
        return files[INDEX].read_bytes()

    names = _manifest(n, files, get_index)
    if expected and (set(names) != set(expected) or
                     any(files[k].stat().st_size != expected[k] for k in names)):
        raise ValueError("snapshot differs from pin")
    if probe:
        return dict(state="cache_candidate", revision=rev, digest_verified=False,
                    bytes=sum(files[k].stat().st_size for k in names),
                    shards=sum(k.endswith(".safetensors") for k in names))
    hashes = {k: _verify(w, base, files[k]) for k in names}
    for r in receipts:
        if r.get("local") and r["hash"] != w.b.digest(hashes):
            raise ValueError("historical snapshot changed")
        if r.get("config_sha256") and r["config_sha256"] != hashes["config.json"]:
            raise ValueError("configuration changed")
    return dict(repo=repo, revision=rev, files=hashes, path=str(folder))


def _remote(w, n, repo, rev, probe):
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(repo, revision=rev, timeout=12 if probe else 25, files_metadata=True)
    if info.sha != rev:
        raise ValueError("revision mismatch")
    files = {f.rfilename: f for f in info.siblings}
    base = _roots(w, repo)[0]

    def download(k):
        return Path(hf_hub_download(repo, k, revision=rev, etag_timeout=15))

    details = {}

    def get_index():
        f = files[INDEX]
        if not f.size or f.size > 8*1024**2:
            raise ValueError("index size")
        if not probe:
            idx = download(INDEX)
            _verify(w, base, idx)
            return idx.read_bytes()
        # Use the same Hub transport as the verified preparation worker.
        # A separate, job-local cache holds only pinned metadata, never weights.
        if n not in QWEN:
            raise ValueError("not a public probe")
        index_cache = w.JOB/"index-cache"
        path = Path(hf_hub_download(repo, INDEX, revision=rev, cache_dir=str(index_cache),
                                    token=False, etag_timeout=15))
        if path.stat().st_size != f.size or w.cache.sha1git(path) != f.blob_id:
            raise ValueError("index hash mismatch")
        data = path.read_bytes()
        keys = json.loads(data,object_pairs_hook=_unique)["weight_map"]
        details.update(index_sha256=hashlib.sha256(data).hexdigest(), tensor_count=len(keys),
                       recurrence={k:sum(name.endswith("."+k) for name in keys)
                                   for k in ("A_log","dt_bias")},
                       visual_keys=sum("visual." in k or "vision_tower." in k for k in keys))
        return data

    names = _manifest(n, files, get_index)
    sizes = {k: files[k].size for k in names}
    if any(type(s) is not int or s < 0 for s in sizes.values()):
        raise ValueError("unknown file size")
    if probe:
        return dict(state="index_verified", revision=rev, bytes=sum(sizes.values()),
                    shards=sum(k.endswith(".safetensors") for k in names),
                    filenames=sorted(k for k in names if k.endswith(".safetensors")), **details)
    # Resolve exact filenames one by one. hf_hub_download reuses valid local files.
    base.parent.mkdir(exist_ok=True, parents=True)
    missing = sum(v for k, v in sizes.items() if not (base/"snapshots"/rev/k).is_file())
    if shutil.disk_usage(base.parent).free < missing + 10*1024**3:
        raise ValueError("disk reserve")
    w.b.atom(w.directory(n)/"download_pin.json", dict(repo=repo, revision=rev, expected=sizes))
    for k in names:
        download(k)
    return base, sizes


def _failure(exc):
    status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "code", None)
    cls = type(exc).__name__
    denied = status in (401, 403) or cls == "GatedRepoError"
    transient = status in (408, 429, 500, 502, 503, 504) or (
        not status and re.search("ProxyError|Timeout|Connection|Network|LocalEntryNotFound|URLError", cls))
    state = "access_denied" if denied else "network_pending" if transient else "blocked"
    return dict(state=state, error=cls, http=status if type(status) is int else None)


def prepare(n):
    """Only run in an isolated CPU preparation worker."""
    import nice_et36_worker as w
    if n not in ("sam2", "wavlm", "gemma3_1b", *QWEN, *GATED):
        raise ValueError("unsupported target")
    try:
        repo, rev, receipts = _identity(w, n)
        if not rev:
            return dict(state="blocked", reason="immutable revision required")
        meta = None
        for base in _roots(w, repo):
            try:
                meta = _local(w, n, base, repo, rev, receipts)
                break
            except FileNotFoundError:
                pass
        mode = "cache_verified"
        if not meta:
            if n in GATED or n == "gemma3_1b":
                return dict(state="access_denied", reason="no verified local snapshot")
            if os.getenv("ET_CACHE_ONLY") == "1" or os.getenv("HF_HUB_OFFLINE") == "1":
                return dict(state="network_pending", reason="offline")
            mode = "hub_revision_pinned"
            for attempt in range(3):
                try:
                    base, expected = _remote(w, n, repo, rev, False)
                    meta = _local(w, n, base, repo, rev, receipts, expected)
                    break
                except Exception as e:
                    result = _failure(e)
                    result.update(attempts=attempt+1, stage="download")
                    if result["state"] != "network_pending" or attempt == 2:
                        return result
                    time.sleep(5*(attempt+1))
        w.b.atom(w.directory(n)/"snapshot.json", meta)
        w.b.emit(n, "access", dict(repo=repo, revision=rev, local=True, mode=mode,
                                   hash=w.b.digest(meta["files"])))
        return dict(state="prepared", revision=rev, mode=mode)
    except Exception as e:
        return dict(_failure(e), stage="verify")


def _review_access(n, repo, rev):
    """Only after explicit permission-change evidence. No weight transfer."""
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
    if n not in GATED:
        raise ValueError("unknown permission target")
    info = HfApi().model_info(repo, revision=rev, timeout=12)
    if (rev and rev != info.sha) or not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("unexpected permission probe revision")
    weights = sorted(f.rfilename for f in info.siblings if re.fullmatch(
        r"model(?:(?:\.safetensors)?-\d{5}-of-\d{5})?\.safetensors", f.rfilename))
    if not weights:
        raise FileNotFoundError("no weight metadata")
    meta = get_hf_file_metadata(hf_hub_url(repo, weights[0], revision=info.sha), timeout=12)
    if meta.commit_hash != info.sha or not meta.size:
        raise ValueError("missing weight metadata")
    return dict(state="weight_metadata_only", revision=info.sha, remote_attempted=True,
                files_probed=1, download_verified=False)


def inventory(authorized_changes=()):
    """No weight downloads. Check for cached files and public Qwen indexes only."""
    import nice_et36_worker as w
    from huggingface_hub import get_token
    if not set(authorized_changes).issubset(GATED):
        raise ValueError("invalid access change list")
    results = {}
    for n in (*GATED, *QWEN):
        try:
            repo, rev, receipts = _identity(w, n)
            for base in _roots(w, repo):
                if not rev:
                    continue
                try:
                    results[n] = _local(w, n, base, repo, rev, receipts, probe=True)
                    break
                except FileNotFoundError:
                    pass
            if n in results:
                continue
            offline = os.getenv("ET_CACHE_ONLY") == "1" or os.getenv("HF_HUB_OFFLINE") == "1"
            if n in authorized_changes and not offline:
                results[n] = _review_access(n, repo, rev)
            elif n in GATED:
                results[n] = dict(state="access_review", revision=rev, credential_present=bool(get_token()),
                                  remote_attempted=False, reason="no new verified snapshot or authorization")
            elif not rev or offline:
                results[n] = dict(state="blocked", reason="no pin or offline")
            else:
                results[n] = _remote(w, n, repo, rev, True)
        except Exception as e:
            results[n] = _failure(e)
    for n, name in w.VISION.items():
        try:
            import timm
            tags = sorted(t for t in timm.list_models(name+"*", pretrained=True, include_tags=True)
                          if t.split(".")[0] == name)
            verified = []
            for tag in tags:
                cfg = timm.get_pretrained_cfg(tag)
                if cfg and cfg.num_classes == 1000 and (cfg.hf_hub_id or "").startswith("timm/"):
                    verified.append(tag)
            results[n] = dict(state="head_review" if verified else "blocked",
                              version=timm.__version__, candidates=verified, tags=tags)
        except Exception as e:
            results[n] = _failure(e)
    return results
