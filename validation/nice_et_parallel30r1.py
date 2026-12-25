"""One isolated GPU-1 producer for the seven Shard 30R1 candidates.

The launcher owns the cross-job lease and verifies Shard 30 has released GPU 1.
Only this job's candidate store and artifacts are written. CUDA ordinal 0 in its
raw rows maps to physical GPU 1 through the UUID recorded in the signed-off ledger.
"""
import math
import os
import re
import runpy
import signal
import subprocess
import sys
import time
from pathlib import Path

JOB_ID = "nice-error-tolerance-plan-b-20261225-v12-adaptive-shard30r1p"
MODELS = ("levit", "ast", "mask2former", "modernbert", "wav2vec2", "t5", "siglip2")
UUID = re.compile(r"GPU-[a-fA-F0-9]{8}-(?:[a-fA-F0-9]{4}-){3}[a-fA-F0-9]{12}")
THIS = Path(__file__).resolve()


def _scope():
    job = Path(os.environ["COTS_JOB_DIR"])
    art = Path(os.environ["COTS_JOB_ARTIFACT_DIR"])
    if (job.name != JOB_ID or not job.is_absolute() or job.is_symlink()
            or os.environ["COTS_JOB_ID"] != JOB_ID or art != job/"artifacts"
            or art.is_symlink() or not re.fullmatch("[a-f0-9]{40}", os.environ["COTS_GIT_COMMIT"])):
        raise RuntimeError("invalid parallel job environment")
    return job


def _check_gpu(uuid):
    if not UUID.fullmatch(uuid):
        raise RuntimeError("expected a full GPU UUID")
    out = subprocess.check_output(["nvidia-smi", "--id=1", "--query-gpu=uuid",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    if out.strip() != uuid:
        raise RuntimeError("GPU 1 UUID changed")


def _child(args):
    """Stop only at safe evaluation boundaries, never between JSON write and fsync."""
    job = _scope()
    requested = False
    parent = int(os.environ.get("ET_PRODUCER_PID", os.getppid()))

    def request(*_):
        nonlocal requested
        requested = True

    signal.signal(signal.SIGTERM, request)
    signal.signal(signal.SIGINT, request)
    if len(args) not in (2, 4) or args[1] not in MODELS:
        raise ValueError("invalid parallel worker arguments")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args[0] == "prepare" and len(args) == 2:
        if visible != "":
            raise RuntimeError("preparation must be CPU-only")
    elif args[0] == "compute" and len(args) == 4 and args[2] == "0" and args[3] in ("10", "20", "30", "40", "50"):
        _check_gpu(visible or "")
    else:
        raise ValueError("invalid parallel worker stage")
    import nice_plan_b_v12 as b
    check = b.old.check

    def guarded():
        if requested or os.getppid() != parent or (job/"handoff.request").exists():
            raise SystemExit(75)
        check()

    b.old.check = guarded
    guarded()
    worker = THIS.with_name("nice_et_worker3031.py")
    sys.argv = [str(worker), *args]
    runpy.run_path(str(worker), run_name="__main__")


def _env(s, deadline):
    tmp = s.JOB/"parallel-tmp"
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               HF_HUB_DISABLE_XET="1", HF_DATASETS_CACHE=str(s.b.HF_OLD/"datasets"),
               NICE_DEADLINE=str(deadline), HF_HOME=str(s.b.HF_OLD),
               HF_HUB_CACHE=str(s.b.HF_OLD/"hub"), TORCH_HOME=str(s.JOB/"runtime-cache/torch"),
               VOC_ROOT="/mnt/data/share/datasets/et-repair-voc2012")
    env["PYTHONPATH"] = os.pathsep.join([str(s.STORE/"python-deps"), env.get("PYTHONPATH", "")])
    return env


def _launch(s, env, name, sigma, uuid, deadline, lease):
    """One CPU prep, one GPU slot and an independent bounded HTTP probe."""
    probe = name == "hf_access"
    cpu = sigma is None
    e = dict(env, ET_PRODUCER_PID=str(os.getpid()))
    now = time.time()
    expiry = min(deadline, now + (125 if probe else 3600 if cpu else 48*3600))
    e["NICE_DEADLINE"] = str(expiry)
    deps = []
    if name in ("ast", "wav2vec2"):
        deps.append(s.JOB.parent/"nice-error-tolerance-plan-b-20261219-v12-adaptive-shard25/isolated-repair-deps/audio")
    if probe or name in ("modernbert", "t5"):
        dep = s.JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01"
        deps.extend([dep/"repair-deps-protobuf-7.36.1", dep/"repair-deps"])
    e["PYTHONPATH"] = os.pathsep.join([str(p) for p in deps] + [env["PYTHONPATH"]])
    flags = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE", "ET_CACHE_ONLY")
    if probe:
        for key in flags:
            e.pop(key, None)
        e.update(HF_HOME=os.environ.get("HF_HOME") or str(s.b.HF_OLD), HF_HUB_CACHE=str(s.b.HF_BIG/"hub"))
        args = [str(s.PY), str(s.WORKER.with_name("nice_et_hf_probe30r1.py"))]
    else:
        e.update(dict.fromkeys(flags, "1"))
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "XDG_CACHE_HOME"):
            path = s.JOB/"runtime-cache"/name/key
            path.mkdir(parents=True, exist_ok=True)
            e[key] = str(path)
        args = [str(s.PY), "-u", str(THIS), "--child"]
        if cpu:
            args.extend(["prepare", name])
        else:
            e["CUDA_VISIBLE_DEVICES"] = uuid
            args.extend(["compute", name, "0", str(sigma)])
    with (s.JOB/(name+"-parallel.log")).open("ab") as log:
        # Keep the same file description locked in every child even if its
        # parent dies. A new scheduler must never race an orphaned writer.
        proc = subprocess.Popen(args, env=e, pass_fds=() if lease is None else (lease,),
                                stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    return dict(proc=proc, model=name, sigma=sigma, started=now, expiry=expiry,
                rows=0, last=time.monotonic(), stopping=None)


def _stop(child, reason):
    proc = child["proc"]
    if proc.poll() is None and child["stopping"] is None:
        child.update(stopping=reason, grace=time.monotonic()+35)
        proc.terminate()


def _valid_prep(s, name, worker_sha):
    p = s.rowdir(name)
    runtime = s.read(p/"repair_runtime.json", {}) or {}
    pin = s.read(p/"download_pin.json", {}) or {}
    ready = s.read(p/"ready.json", {}) or {}
    if not pin or not ready or not (p/"candidate_identity.json").is_file():
        return False
    return (runtime.get("worker_sha256") == worker_sha and
            runtime.get("download_pin.json") == s.b.sha(p/"download_pin.json") and
            ready.get("revision") == pin["revision"])


def _snapshot(s, ident, tasks, children, phase, reason=None):
    counts = {n: {str(a): {"n": s.count(n, a)} for a in s.BASE} for n in MODELS}
    total = sum(x["n"] for model in counts.values() for x in model.values())
    gpu = {}
    if "gpu" in children:
        child = children["gpu"]
        gpu["1"] = {k: child[k] for k in ("model", "sigma", "started")}
        gpu["1"].update(task_kind="compute", rows=counts[child["model"]][str(child["sigma"])]["n"])
    s.b.atom(s.ART/"parallel_status.json", dict(ident, timestamp=time.time(), phase=phase,
             reason=reason, tasks=tasks, gpu=gpu, candidate_levels=counts, new_candidate_rows=total,
             remaining_candidate_rows=35000-total, cpu_prepare=children.get("cpu", {}).get("model")))


def _finish(s, ident, tasks, kind, child):
    name, sigma, code = child["model"], child["sigma"], child["proc"].returncode
    stopping = child["stopping"]
    if kind == "probe":
        s.b.atom(s.ART/"hf_probe_exit.json", dict(timestamp=time.time(), returncode=code, reason=stopping))
        return
    stage = "prepare" if kind == "cpu" else "compute"
    err = s.read(s.ART/(name+"_"+stage+"_error.json"), {}) or {}
    paused = stopping == "handoff" or code == 75
    if kind == "cpu":
        ok = code == 0 and _valid_prep(s, name, ident["worker_sha256"])
        state = "ready" if ok else "pending_prepare" if paused else "blocked_prepare"
    else:
        ok = code == 0 and s.count(name, sigma) == s.b.TRIALS
        state = "ready" if ok or paused else "blocked_compute"
    tasks[name].update(state=state, returncode=code, error_type=None if ok or paused else
                       stopping or err.get("error_type", "IncompleteWorker"))
    if ok or kind == "gpu":
        s.export(name)


def _seal(s, ident, tasks, reason, original, formal):
    models = {}
    total = 0
    for n in MODELS:
        p = s.rowdir(n)
        counts = {str(a): s.count(n, a) for a in s.BASE}
        state = tasks[n]["state"]
        if sum(counts.values()) or state == "ready" or state == "completed_candidate_base":
            if not _valid_prep(s, n, ident["worker_sha256"]):
                raise RuntimeError("unverified parallel model "+n)
            s.checked(n)
            for a in s.LEVELS:
                rows = s.raw(n, a)
                if (rows and a not in s.BASE) or any(r["job_id"] != JOB_ID or r["gpu"] != 0 for r in rows):
                    raise RuntimeError("unexpected source, level or logical GPU")
            s.export(n)
        if all(v == s.b.TRIALS for v in counts.values()):
            state = tasks[n]["state"] = "completed_candidate_base"
        if p.is_symlink() or any(f.is_symlink() for f in p.rglob("*")):
            raise RuntimeError("candidate model links not permitted")
        hashes = {str(f.relative_to(p)): s.b.sha(f) for f in p.rglob("*") if f.is_file()}
        models[n] = dict(state=state, counts=counts, files=hashes)
        total += sum(counts.values())
    if s.w.identity() != original or s.formal_levels() != formal:
        raise RuntimeError("formal ledger changed")
    _snapshot(s, ident, tasks, {}, "finished", reason)
    s.b.atom(s.ART/"parallel_seal.json", dict(ident, timestamp=time.time(), audit="verified",
             reason=reason, models=models, new_candidate_rows=total))


def run(gpu_uuid, deadline, lease=None):
    """Called once by the launcher while it holds the producer lease."""
    job = _scope()
    if lease is not None and not os.path.samestat(os.fstat(lease), (job/"gpu1.lock").stat()):
        raise RuntimeError("parallel lease does not match job")
    _check_gpu(gpu_uuid)
    if not math.isfinite(deadline) or deadline <= time.time():
        raise RuntimeError("invalid parallel deadline")
    import nice_plan_b_v12_repair_shards30_31 as s
    if (s.JOB != job or not s.R1 or tuple(s.ORDER) != MODELS or not s.PY.is_file()
            or s.CAND.exists() or s.CAND.is_symlink() or (s.ART/"parallel_seal.json").exists()):
        raise RuntimeError("parallel scope or fresh-store check failed")
    original, formal = s.w.identity(), s.formal_levels()
    if sum(l["n"] for v in formal.values() for l in v.values()) != 293117:
        raise RuntimeError("unexpected formal row count")
    s.CAND.mkdir()
    ident = dict(schema=1, job_id=JOB_ID, campaign_shard=30, revision="30R1P", started=time.time(),
                 deadline=deadline, code_commit=os.environ["COTS_GIT_COMMIT"], physical_gpu=1,
                 logical_gpu=0, gpu_uuid=gpu_uuid, controller_sha256=s.b.sha(THIS),
                 scheduler_sha256=s.b.sha(s.__file__), worker_sha256=s.b.sha(s.WORKER),
                 planned_candidate_rows=35000, formal_rows_added=0)
    env = _env(s, deadline)
    tasks = {n: {"state":"pending_prepare"} for n in MODELS}
    children, tried, pending = {}, set(), list(MODELS)
    next_report = 0
    reason = None
    probe_pending = True
    _snapshot(s, ident, tasks, {}, "starting")
    try:
        while True:
            now = time.time()
            if not reason and ((job/"handoff.request").exists() or now >= deadline-60):
                reason = "handoff" if (job/"handoff.request").exists() else "deadline"
                next_report = 0
            for kind, child in list(children.items()):
                proc = child["proc"]
                if proc.poll() is None:
                    if reason:
                        _stop(child, "handoff")
                    elif now >= child["expiry"]:
                        _stop(child, "timeout")
                    elif kind == "gpu":
                        rows = s.count(child["model"], child["sigma"])
                        if rows < child["rows"]:
                            raise RuntimeError("parallel ledger regressed")
                        if rows > child["rows"]:
                            child.update(rows=rows, last=time.monotonic())
                        if time.monotonic()-child["last"] > 1200:
                            _stop(child, "no_progress")
                    if child["stopping"] and time.monotonic() >= child["grace"]:
                        proc.kill()
                if proc.poll() is not None:
                    _finish(s, ident, tasks, kind, child)
                    del children[kind]
                    next_report = 0
            if not reason:
                if probe_pending:
                    children["probe"] = _launch(s, env, "hf_access", None, gpu_uuid, deadline, lease)
                    probe_pending = False
                if "cpu" not in children and pending:
                    n = pending.pop(0)
                    children["cpu"] = _launch(s, env, n, None, gpu_uuid, deadline, lease)
                    tasks[n].update(state="preparing")
                if "gpu" not in children:
                    choice = s.choose(tasks, set(), tried, s.count)
                    if choice:
                        n, a = choice
                        children["gpu"] = _launch(s, env, n, a, gpu_uuid, deadline, lease)
                        tasks[n].update(state="running", sigma=a, gpu=1)
                        tried.add((n, a))
            if not children:
                break
            if time.monotonic() >= next_report:
                _snapshot(s, ident, tasks, children, "draining" if reason else "running", reason)
                next_report = time.monotonic()+20
            time.sleep(2)
    finally:
        # Direct handles only. Never signal a process by GPU index, job list or name.
        for child in children.values():
            _stop(child, "controller_exit")
        for child in children.values():
            p = child["proc"]
            try:
                p.wait(timeout=max(0, child.get("grace", 0)-time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    _seal(s, ident, tasks, reason or "queue_exhausted", original, formal)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--child"]:
        raise SystemExit("Use the GPU-1 gate and lease launcher.")
    _child(sys.argv[2:])
