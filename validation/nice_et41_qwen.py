"""Post-40 Qwen3.5 Base. Download one immutable snapshot, score text offline.

All outputs are diagnostics. This job cannot append to the candidate ledger.
The CPU worker uses the established Hub transport. Only the offline child
imports the new transformers runtime, inside this job's dependency directory.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import nice_et40_audit as audit
import nice_et40_layout as layout
import nice_et40_prepare as prep
import nice_et40_snapshot as snap
from nice_et40_audit import require

PREFIX = "nice-error-tolerance-plan-b-20261231-v12-repair-"
PREV = audit.PREFIX + "layout-r2"
PREV_SHA = "cd26eea01e163410e3bc0d37ce92a63d1765ffbd313565ae0baa8804bd994f04"
TARGETS = {"qwen35_4b": ("qwen4", 1900, 14), "qwen35_9b": ("qwen9", 3400, 24)}
GIB = 1024**3


def identity(n):
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    req, token = audit.request(job)
    require(n in TARGETS and re.fullmatch(PREFIX + TARGETS[n][0] + r"-r[1-9][0-9]*", job.name)
            and job.name == os.environ["COTS_JOB_ID"] and art.resolve() == (job/"artifacts").resolve()
            and req["entrypoint"] == "scripts/cuda_venv_exec.py"
            and req["args"] == ["validation/nice_et41_qwen.py", n]
            and req["code_commit"] == os.environ["COTS_GIT_COMMIT"], "Qwen job identity")
    return job, art, token


def evidence(root, n):
    idx = layout.index_evidence(root)[n]
    prev = prep.completed(root, PREV, "layout_report.json", PREV_SHA)["stages"][n]
    require(prev["state"] == "layout_verified" and idx["state"] == "index_verified"
            and idx["revision"] == prev["revision"] and prev["layout_match"]
            and idx["shards"] == snap.QWEN[n] and prev["config_verified"], "prior evidence mismatch")
    return idx, prev


def check_snapshot(n, meta, idx, prev):
    folder = Path(meta["path"])
    require(meta["repo"] == prev["checkpoint"] and meta["revision"] == idx["revision"]
            and meta["files"][snap.INDEX] == idx["index_sha256"]
            and sum((folder/k).stat().st_size for k in meta["files"]) == idx["bytes"],
            "snapshot provenance mismatch")
    raw = (folder/snap.INDEX).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == idx["index_sha256"]
            and snap._shards(raw) == idx["filenames"]
            and len(idx["filenames"]) == snap.QWEN[n], "shard manifest changed")
    keys = json.loads(raw, object_pairs_hook=snap._unique)["weight_map"]
    text, vision, aux = layout.text_map(keys)
    require((len(text), len(vision), len(aux)) ==
            (prev["text_count"], prev["visual_count"], prev["auxiliary_count"])
            and len(keys) == idx["tensor_count"], "text key count drift")
    return keys, text


def fetch(w, n, repo, rev, idx, base, history):
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi(token=False).model_info(repo, revision=rev, timeout=25, files_metadata=True)
    require(info.sha == rev, "Hub revision mismatch")
    files = {x.rfilename:x for x in info.siblings}
    cached = w.ROOT/layout.INDEX_JOB/"index-cache"/base.name/"snapshots"/rev/snap.INDEX
    require(w.b.sha(cached) == idx["index_sha256"], "pinned index changed")
    names = snap._manifest(n, files, cached.read_bytes)
    sizes = {k:files[k].size for k in names}
    require(all(type(v) is int and v >= 0 for v in sizes.values())
            and sum(sizes.values()) == idx["bytes"]
            and sorted(k for k in names if k.endswith(".safetensors")) == idx["filenames"],
            "unapproved transfer size or shards")
    folder = base/"snapshots"/rev
    base.parent.mkdir(exist_ok=True, parents=True)
    missing = sum(v for k,v in sizes.items() if not (folder/k).is_file())
    require(shutil.disk_usage(base.parent).free >= missing + 10*GIB, "disk reserve")
    for k in sorted(names, key=lambda x:sizes[x]):
        w.b.old.check()
        require(shutil.disk_usage(base.parent).free >= 10*GIB, "disk reserve")
        p = Path(hf_hub_download(repo, k, revision=rev, cache_dir=str(base.parent),
                                 token=False, etag_timeout=25))
        require(p == folder/k and p.stat().st_size == sizes[k], "wrong downloaded file")
        if k in idx["filenames"]:
            lfs = files[k].lfs
            expected = lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)
            require(expected and p.resolve().name == expected, "Hub shard identity mismatch")
    return snap._local(w, n, base, repo, rev, history, sizes)


def transfer(n):
    w = prep.configure()
    b = w.b
    idx, prev = evidence(w.ROOT, n)
    repo, rev, history = snap._identity(w, n)
    require(repo == prev["checkpoint"] and rev == idx["revision"], "history drift")
    base = snap._roots(w, repo)[0]
    mode = "cache_verified"
    try:
        meta = snap._local(w, n, base, repo, rev, history)
    except FileNotFoundError:
        if os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("ET_CACHE_ONLY") == "1":
            return dict(state="network_pending", reason="offline")
        mode = "hub_revision_pinned"
        for attempt in range(1,4):
            try:
                meta = fetch(w, n, repo, rev, idx, base, history)
                break
            except Exception as exc:
                diag = prep.diagnostics(exc)
                diag.update(snap._failure(exc), attempt=attempt)
                b.emit(n, "transfer_attempt_"+str(attempt), diag)
                if diag["state"] != "network_pending" or attempt == 3:
                    return diag
                time.sleep(attempt*5)
    check_snapshot(n, meta, idx, prev)
    snapshot = prep.diagnostic_path(n)/"snapshot.json"
    b.atom(snapshot, meta)
    # Freeze exactly the historical raw-text prefix before switching runtimes.
    b.offline()
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    frozen = b.A31/"benchmark-cache"
    ref = b.read(frozen/"reference_path.json")
    text = "\n\n".join(load_from_disk(str(frozen/"wikitext_frozen"))["text"])
    tokenizer = AutoTokenizer.from_pretrained(ref["path"], local_files_only=True, trust_remote_code=False)
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    require(b.old.digest(tokens["input_ids"][:8192]) == b.large.QWEN_HASH, "frozen reference drift")
    common = text[:tokens["offset_mapping"][8191][1]].encode()
    (snapshot.parent/"prefix.txt").write_bytes(common)
    return dict(state="prepared", mode=mode, revision=rev, bytes=idx["bytes"],
                shards=idx["shards"], files_sha256=b.digest(meta["files"]),
                snapshot_sha256=b.sha(snapshot), text_sha256=hashlib.sha256(common).hexdigest(),
                dataset_fingerprint=ref["dataset_fingerprint"], reference_sha256=b.large.QWEN_HASH)


def verify_assignment(params, text, tied):
    missing = {"lm_head.weight"} if tied else set()
    require(set(params)-set(text) == missing and not set(text)-set(params)
            and ("model.embed_tokens.weight" in text) and not (missing & set(text)),
            "strict text assignment failed")


def load_text(folder, keys, text, prev, dev, dtype):
    """Copy every text tensor exactly once. Retain initialized nonpersistent buffers."""
    import torch
    import transformers as tr
    from safetensors import safe_open
    cfg = tr.AutoConfig.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False).text_config
    require(cfg.model_type == prev["text_type"] and cfg.tie_word_embeddings == prev["tied"],
            "text configuration changed")
    # Initialize at checkpoint precision then perform the same whole-model cast
    # as B1.2. In particular do not leave RoPE buffers on the meta device.
    with torch.device(dev):
        net = tr.AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=False)
        net.tie_weights()
    net.to(device=dev, dtype=dtype).eval()
    net.tie_weights()
    tied = net.get_input_embeddings().weight is net.get_output_embeddings().weight
    require(type(net).__name__ == prev["text_class"] and tied == prev["tied"], "text class or alias drift")
    state = net.state_dict()
    verify_assignment(state, text, tied)
    inverse = {source:target for target,source in text.items()}
    copied = set()
    with torch.no_grad():
        for filename in sorted(set(keys.values())):
            with safe_open(str(folder/filename), framework="pt", device="cpu") as shard:
                require(set(shard.keys()) == {k for k,f in keys.items() if f == filename},
                        "actual shard differs from index")
                for source in shard.keys():
                    if source not in inverse:
                        continue
                    target = inverse[source]
                    tensor = shard.get_tensor(source)
                    require(target not in copied and tensor.shape == state[target].shape
                            and tensor.is_floating_point() and state[target].device == dev,
                            "repeated, invalid or mismatched tensor")
                    state[target].copy_(tensor)
                    copied.add(target)
    require(copied == set(text), "missing text tensors")
    require(all(torch.isfinite(p.detach().abs().amax()).item() for p in net.parameters()),
            "nonfinite loaded parameters")
    return net


def baseline(n, result):
    import nice_plan_b_v12 as b
    import torch
    import nice_et40_gemma as controls
    b.offline()
    deps = b.JOB/"isolated-qwen-runtime"
    sys.path.insert(0, str(deps))
    import transformers as tr, huggingface_hub as hub
    require(tr.__version__ == "5.3.0" and hub.__version__ == "1.5.0"
            and all(deps in Path(x.__file__).resolve().parents for x in (tr,hub)), "runtime mismatch")
    w = prep.configure()
    idx, prev = evidence(w.ROOT, n)
    path = prep.diagnostic_path(n)
    prep_doc = b.read(b.ART/(n+"_transfer.json"))
    require(prep_doc["state"] == "prepared" and b.sha(path/"snapshot.json") == prep_doc["snapshot_sha256"]
            and b.sha(path/"prefix.txt") == prep_doc["text_sha256"], "transfer receipt mismatch")
    meta = b.read(path/"snapshot.json")
    folder = Path(meta["path"])
    keys, text = check_snapshot(n,meta,idx,prev)
    require(all(b.sha(folder/k) == v for k,v in meta["files"].items()), "snapshot hash drift")
    tok = tr.AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    raw = (path/"prefix.txt").read_bytes()
    ids = tok(raw.decode(), add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    require(ids.ndim == 1 and len(ids)>512, "invalid tokenization")
    manifest = dict(token_ids=ids.tolist(), sha256=b.old.digest(ids.tolist()), text_sha256=prep_doc["text_sha256"],
                    window=512, revision=idx["revision"], dataset_fingerprint=prep_doc["dataset_fingerprint"])
    b.emit(n,"manifest",manifest)
    dev = b.old.init_torch(0)
    free, total = torch.cuda.mem_get_info(dev)
    require(free > TARGETS[n][2]*GIB and total-free < 3*GIB, "GPU busy or insufficient memory")
    b.smoke(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    result.update(tokens=len(ids), manifest_sha256=manifest["sha256"], window=512,
                  text_sha256=manifest["text_sha256"], revision=idx["revision"],
                  text_keys=len(text), tied=prev["tied"], torch=str(torch.__version__),
                  transformers=tr.__version__, precision={}, weight_data_loaded=False)
    for mode,dtype in (("fp16",torch.float16),("bf16",torch.bfloat16)):
        b.old.check()
        net = load_text(folder,keys,text,prev,dev,dtype)
        result.update(weight_data_loaded=True, parameters=sum(p.numel() for p in net.parameters()))
        m = SimpleNamespace(dev=dev, model=net, sub=ids, bytes=len(raw))
        m.eval = lambda full=False:b.large.LLM.eval(m,full=full)
        first = controls._baseline(m,b)
        result["precision"][mode] = dict(baseline=first)
        if first["status"] == "ok":
            second = controls._baseline(m,b)
            result["precision"][mode]["repeat"] = second
            require(first == second and first["windows"] == (len(ids)+510)//512
                    and first["metrics"]["scored_tokens"] == len(ids)-(len(ids)+511)//512,
                    "baseline repeat or token count mismatch")
            result["state"] = "baseline_verified" if mode == "fp16" else "bf16_diagnostic_only"
            break
        b.emit(n,mode+"_failure",first)
        result["state"] = "numeric_failure"
        del m,net
        torch.cuda.empty_cache()
    result.update(peak_bytes=torch.cuda.max_memory_allocated(dev))


def cache_bytes(blobs):
    total = 0
    for p in blobs.glob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            pass  # Hub may atomically rename a completed blob while we sample.
    return total


def execute(job,art,n,tmp,phase,limit,report):
    import nice_plan_b_v12_shards36_40 as old
    b = old.b
    cpu = phase == "transfer"
    env = old.environment(n,time.time()+limit-10,tmp,cpu)
    file = art/(n+"_"+phase+".json")
    require(not file.exists(), "repeated stage")
    cmd = [str(old.PY),"-B","-u",str(Path(__file__).resolve()),"--child",n,phase]
    start = time.monotonic()
    with subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as p:
        try:
            while p.poll() is None:
                elapsed = time.monotonic()-start
                if elapsed >= limit:
                    return dict(state="timeout", seconds=elapsed)
                status = dict(report, phase=phase, elapsed=elapsed, timestamp=time.time())
                if cpu:
                    base = b.HF_BIG/"hub"/("models--"+report["checkpoint"].replace("/","--"))
                    status["cache_bytes"] = cache_bytes(base/"blobs")
                b.atom(art/"qwen_status.json",status)
                try:
                    p.wait(timeout=min(20,limit-elapsed))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    if p.returncode or not file.is_file():
        return dict(state="worker_error",returncode=p.returncode)
    return dict(b.read(file),seconds=time.monotonic()-start)


def main():
    import nice_plan_b_v12 as b
    if sys.argv[1:2] == ["--child"]:
        n,phase = sys.argv[2:]
        identity(n)
        result = dict(state="blocked",formal_rows_added=0)
        try:
            if phase == "transfer":
                result.update(transfer(n))
            else:
                require(phase=="stage","bad phase")
                baseline(n,result)
        except Exception as exc:
            result.update(prep.diagnostics(exc))
        b.emit(n,phase,result)
        return
    n, = sys.argv[1:]
    job, art, token = identity(n)
    report = dict(job_id=job.name, request_sha256=token, code_commit=os.environ["COTS_GIT_COMMIT"],
                  model=n, formal_rows_added=0, new_candidate_rows=0, architecture_rows_added=0,
                  protocol="ET38-fixed-recurrence", stages={}, passed=False)
    try:
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory() as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(n in prep.gate(job.parent)["outstanding"], "unplanned target")
            idx,prev = evidence(job.parent,n)
            report.update(revision=idx["revision"], checkpoint=prev["checkpoint"], planned_bytes=idx["bytes"])
            prepare = execute(job,art,n,tmp,"transfer",TARGETS[n][1],report)
            report["stages"]["transfer"] = prepare
            require(prepare["state"]=="prepared", "snapshot unavailable")
            b.atom(art/"qwen_status.json",dict(report, phase="dependencies",timestamp=time.time()))
            layout.prepare_dependencies(job,art)
            report["stages"][n] = execute(job,art,n,tmp,"stage",600,report)
            report["passed"] = report["stages"][n]["state"] == "baseline_verified"
    except Exception as exc:
        report["error"] = prep.diagnostics(exc)
    finally:
        report.update(timestamp=time.time(),phase="finished")
        b.atom(art/"qwen_status.json",report)
        b.atom(art/"qwen_report.json",report)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
