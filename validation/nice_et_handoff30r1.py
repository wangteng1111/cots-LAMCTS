"""Consume only a closed 30R1 GPU-1 ledger. Never write into Shard 30 or import a Whisper trial."""
from pathlib import Path
import fcntl
import os
import time


def require(cond, message):
    if not cond:
        raise ValueError(message)


def request(s):
    if not s.R1 or s.fix.IS_PARALLEL:
        return None
    side = s.JOB.with_name(s.JOB.name+"p")
    if not side.exists():
        return None
    require(side.is_dir() and not side.is_symlink(), "invalid GPU-1 storage")
    if not (side/"worker-exit.json").exists():
        (side/"handoff.request").touch()
    return side


def wait_idle(side):
    # The launcher holds this exclusive lease across exec, through the final seal.
    until = time.monotonic()+420
    with (side/"gpu1.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise RuntimeError("GPU-1 lease still in use; refusing concurrent writers")
                time.sleep(2)


# This producer is already running on GPU 1. Only the serial launch selector
# and this handoff module may differ; every model and data dependency must match.
PARALLEL_PIN = "5594c667f3d93866498df3c6586a6d34d86c0a0d"
SERIAL_NAME = "nice_plan_b_v12_repair_shards30_31.py"
PINNED_SHA = {
    SERIAL_NAME: "451aee862d9ee14bf789fec27726029f8fbd5788a7e893d0aa85a1e105094960",
    "nice_et_handoff30r1.py": "c10e05b39a2ef28a1531e5ae9af6c688d211ee4cb45b1528c61a973cedcb940a",
}
SHARED = (
    "nice_et_parallel30r1", "nice_et_worker3031", "nice_et_hf_probe30r1", "nice_et_adapters30r1",
    "nice_et_cache30r1", "nice_plan_b_v12", "nice_plan_b_expansion_worker_v01",
    "nice_plan_b_shard20_retry_worker_v01", "nice_plan_b_repair_shard24_worker_v01",
    "nice_plan_b_readyfirst_shard19_worker_v01", "nice_et_campaign_extra_v01",
    "nice_et_shard25_datasets_v01", "nice_plan_b_v11_registry", "nice_weight_variation_plan_a2_v10",
    "nice_weight_variation_plan_a31_v10", "nice_weight_variation_plan_a3_v11",
)


def verify_producer(s,side,seal):
    b=s.b
    src=side/"src/validation"
    local=Path(__file__).resolve().parent
    start=b.read(side/"artifacts/parallel_start.json")
    require(start["job_id"]==side.name and start["code_commit"]==PARALLEL_PIN and
            start["predecessor"]==s.PREV.name and start["physical_gpu"]==1 and start["logical_gpu"]==0
            and start["gpu_uuid"]==seal["gpu_uuid"],"wrong producer launch")
    hashes=dict(PINNED_SHA)
    for name in ["et_pins26.json",*(x+".py" for x in SHARED)]:
        hashes[name]=b.sha(local/name)
    for name,digest in hashes.items():
        require(not (src/name).is_symlink() and b.sha(src/name)==digest, "producer source mismatch")
    # No Wav2Vec2 data was admitted by this producer. Never mix versions.
    item=seal["models"]["wav2vec2"]
    require(item["state"]=="blocked_prepare" and not any(item["counts"].values()),
            "unexpected pre-retry Wav2Vec2 data")


def header(s, side):
    import nice_et_parallel30r1 as producer
    b = s.b
    code = os.environ["COTS_GIT_COMMIT"]
    ex = b.read(side/"worker-exit.json")
    seal = b.read(side/"artifacts/parallel_seal.json")
    scheduler_sha=b.sha(s.__file__)
    if ex["code_commit"]!=code:
        require(ex["code_commit"]==PARALLEL_PIN,"unexpected GPU-1 commit")
        verify_producer(s,side,seal)
        code=PARALLEL_PIN
        scheduler_sha=PINNED_SHA[SERIAL_NAME]
    require(ex["job_id"]==side.name and ex["returncode"]==0 and ex["code_commit"]==code
            and not ex.get("timed_out") and not ex.get("stopped"), "unclean parallel exit")
    expected = dict(schema=1, job_id=producer.JOB_ID, code_commit=code, audit="verified",
                    revision="30R1P", campaign_shard=30, physical_gpu=1, logical_gpu=0,
                    formal_rows_added=0, planned_candidate_rows=35000,
                    controller_sha256=b.sha(producer.__file__), scheduler_sha256=scheduler_sha,
                    worker_sha256=b.sha(s.WORKER))
    require(side.name==producer.JOB_ID and all(seal.get(k)==v for k,v in expected.items())
            and producer.UUID.fullmatch(seal["gpu_uuid"]), "unverified parallel identity")
    require(set(seal["models"])==set(s.ORDER)==set(producer.MODELS), "wrong parallel model set")
    rows=0
    for model in seal["models"].values():
        counts=model["counts"]
        require(set(counts)==set(map(str,s.BASE)) and all(type(k) is int and 0<=k<=s.b.TRIALS
                for k in counts.values()), "invalid parallel group counts")
        rows+=sum(counts.values())
    require(rows==seal["new_candidate_rows"], "parallel total mismatch")
    return seal


def copy_verified(s, side, n, record):
    import nice_et_adapters30r1 as adapters
    import nice_et_cache30r1 as cache
    b=s.b
    src=side/"candidate-store/models"/n
    dst=s.rowdir(n)
    require(not dst.exists() and not dst.is_symlink(), "prior model already present")
    require(src.is_dir() and src.resolve()==src and not any(f.is_symlink() for f in src.rglob("*")),
            "unexpected links in parallel store")
    stage=s.JOB/"parallel-import"/n
    hashes=s.incoming(src,stage)
    require(hashes==record["files"], "parallel file hash mismatch")
    runtime=b.read(stage/"repair_runtime.json")
    pin=b.read(stage/"download_pin.json")
    expected=b.read(cache.PINS)[n]
    ready=b.read(stage/"ready.json")
    require(all(pin[k]==expected[k] for k in ("repo","revision")) and ready["revision"]==pin["revision"]
            and (stage/"candidate_identity.json").is_file(), "checkpoint mismatch")
    params={"worker_sha256":b.sha(s.WORKER),"pin_manifest":b.sha(cache.PINS),
            "resolver":b.sha(cache.__file__),"adapters":b.sha(adapters.__file__)}
    for name in ("tokenizer_source.json","token_audit.json","download_pin.json"):
        if (stage/name).is_file():params[name]=hashes[name]
    require(all(runtime[k]==v for k,v in params.items()), "prepared runtime mismatch")
    for rel in hashes:
        if rel.endswith(".jsonl"):
            require(rel in {"s%03d_b%02d.jsonl"%(a,k) for a in s.BASE for k in range(10)},
                    "unexpected parallel raw block")
    dst.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(dst)
    try:
        for a in s.BASE:
            rows=s.raw(n,a)
            require(len(rows)==record["counts"][str(a)] and
                    all(r["job_id"]==side.name and r["gpu"]==0 for r in rows),
                    "unverified raw count or identity")
        s.checked(n)
    except BaseException:
        dst.rename(stage)
        raise
    return sum(record["counts"].values())


def consume(s,side):
    if side is None:return {}
    wait_idle(side)
    copied={}
    report=dict(source=side.name, source_rows=0, imported=copied, quarantined={},
                note="Parallel rows count once in 30R1 new_candidate_rows, never in Shard 30.")
    try:
        seal=header(s,side)
    except (ValueError,KeyError,OSError,TypeError) as e:
        # An incomplete or corrupt producer is never authoritative. Preserve it for review.
        report.update(state="rejected", error_type=type(e).__name__)
    else:
        report.update(state="verified",source_commit=seal["code_commit"],consumer_commit=os.environ["COTS_GIT_COMMIT"],physical_gpu=1,logical_gpu=0,gpu_uuid=seal["gpu_uuid"],
                      source_rows=seal["new_candidate_rows"],seal_sha256=s.b.sha(side/"artifacts/parallel_seal.json"))
        for n,record in seal["models"].items():
            if not sum(record["counts"].values()) and record["state"]!="ready":continue
            try:
                copied[n]=copy_verified(s,side,n,record)
            except (ValueError,KeyError,RuntimeError,TypeError,OSError) as exc:
                if s.rowdir(n).exists():raise
                report["quarantined"][n]=type(exc).__name__
                report["state"]="partial"
    report.update(imported_rows=sum(copied.values()),timestamp=time.time())
    s.b.atom(s.ART/"parallel_import.json",report)
    return copied
