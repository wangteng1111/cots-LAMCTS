"""ET 35: independent paired-precision diagnostics. No promotion into Plan B."""
import collections
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import nice_plan_b_v12 as b

JOB, ART = b.JOB, b.ART
ID = "nice-error-tolerance-plan-b-20261227-v12-adaptive-shard35"
SOURCE = JOB.parent / "nice-error-tolerance-plan-b-20261226-v12-adaptive-shard33"
PREV = JOB.parent / "nice-error-tolerance-plan-b-20261226-v12-adaptive-shard34"
PIN = "76715e052bd761dcdacd0f4af8f75fdd65443f02"
PY = b.A1 / "nice-venv/bin/python"
DATA = JOB / "precision-pairs"
PINS = {
    "efficientformerv2": {
        "checkpoint": "efficientformerv2_s2.snap_dist_in1k",
        "model_state_sha256": "1d5979ccf3e69af64e64ab1ff29b7b919dcf5cad5933362d734b263b0bcc0f6a",
        "mask_sha256": "f092943ac313a366e14e186dfd6ce72d6ea66eca6120c7631354a6a2c81b16d7",
        "manifest_sha256": "5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898",
        "subset": 0.8282,
        "torch": "2.14.0+cu130",
        "spec_hash": "4b29d2da109a009533a7d338f801c411ce9face0df02d5e5e2d71bbc0a17edbf",
        "failures": [
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000
        ]
    },
    "repvit": {
        "checkpoint": "repvit_m1_5.dist_450e_in1k",
        "model_state_sha256": "40529c52f976a91f09a63391a83a64f6e07df3aab981a8aaec61be72d184cd57",
        "mask_sha256": "204a26f2e688159dbd08bba097e5519e3decfbe50462518cce0fa79f68e6cf94",
        "manifest_sha256": "5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898",
        "subset": 0.8376,
        "torch": "2.14.0+cu130",
        "spec_hash": "4b29d2da109a009533a7d338f801c411ce9face0df02d5e5e2d71bbc0a17edbf",
        "failures": [
            730,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000
        ]
    },
    "deeplab": {
        "checkpoint": "deeplabv3_mobilenet_v3_large",
        "model_state_sha256": "b563e47619532e565c5d85b937ad44ccec194f0c3c58d767a7e3504c65b36558",
        "mask_sha256": "6a9b3e6f140269aa4c6fecaebfa8a46b7aa81c1537aad1ee82bc3dc2bdd2d436",
        "manifest_sha256": "296a0b31849a23e662f2410633fdca955c734cbd6fbe3dc61544ce3a753df683",
        "subset": 0.6896401643753052,
        "torch": "2.14.0+cu130",
        "spec_hash": "4b29d2da109a009533a7d338f801c411ce9face0df02d5e5e2d71bbc0a17edbf",
        "failures": [
            0,
            2,
            23,
            167,
            681,
            990,
            1000,
            1000,
            1000,
            1000
        ]
    },
    "levit": {
        "checkpoint": "levit_128.fb_dist_in1k",
        "model_state_sha256": "896186c3d576589318553e5fd226a4604eaaaa208e616473f8ec6e4f17e1753f",
        "mask_sha256": "de456b7ac82577bd3bf33a89bf41492aeda435a968e8a5491079a5f23d8b64a4",
        "manifest_sha256": "5e19981caaf488ecf608da068116b60ca1b8deeef10ea68606b4ac539c0c1898",
        "subset": 0.7902,
        "torch": "2.14.0+cu130",
        "spec_hash": "4b29d2da109a009533a7d338f801c411ce9face0df02d5e5e2d71bbc0a17edbf",
        "failures": [
            0,
            85,
            521,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000,
            1000
        ]
    }
}
FROZEN = {
    "efficientformerv2": [
        "56145395102a6bfcad40f264c5844addbbadffc79df67356c8637ca08d74bb9a",
        "ab4ee70ba7c9741abcbc140014377e89915ab6b8a6e3a8a655f62e77f284dc38"
    ],
    "repvit": [
        "f270763392b026524fbdda27dd0106b9f3e45789d1e578ff8f6481ec5ce7bc7a",
        "3dd6b14079ac2f8c0a74e4a8068b8976900634e4d7407a54247023a76b303e8e"
    ],
    "deeplab": [
        "2c585a40fdc6c22509da5dcfcc9121230aa9ffe4926e71b7a22c1cbebda9e172",
        "72b15c3a0fe627e18caa6bc7cedd43aa09bee93de1b83c4cba6e87987ca881e3"
    ],
    "levit": [
        "f7f4bfe306682e15b3b4b7ef3c31680cf2df4e7f2922a906ac1e1c366d0bd07a",
        "e07801ce2878479da9c00115aea317c133a413082d9e68b02b402f59d75dce77"
    ]
}
MODES = ("fp16", "fp32", "bf16")
KEYS = ("model_state_sha256", "mask_sha256", "manifest_sha256")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def gate():
    require(JOB.name == ID and ART.resolve() == (JOB/"artifacts").resolve(), "job identity")
    for path in (SOURCE, PREV):
        ex = b.read(path/"worker-exit.json")
        require(ex.get("job_id") == path.name and ex.get("code_commit") == PIN
                and ex.get("stopped") is False and ex.get("timed_out") is False
                and type(ex.get("returncode")) is int
                and ex["returncode"] in ((0,) if path == SOURCE else (0, 1)), "predecessor exit")
    report = b.read(SOURCE/"artifacts/shard_completion.json")
    require(report["audit"] == "verified" and report["candidate_rows"] == 355000, "snapshot")


def check_row(n, a, k, r, base):
    require(r["experiment"] == "B1.2" and r["model"] == n and r["sigma_pct"] == a
            and r["trial_id"] == k and r["seed_weight"] == b.seed(n,a,k,"w")
            and r["seed_bias"] == b.seed(n,a,k,"b")
            and r["baseline_score"] == base["subset"] and all(r[t] == base[t] for t in KEYS)
            and r["sigma_weight"] == r["sigma_bias"] == a/100
            and r["floor_pct_lsb"] == 10 and r["floor_distribution"] == "uniform"
            and r["reference_bits"] == 10 and math.isfinite(r["score"])
            and (r["status"] == "ok" or (r["status"] == "numeric_failure"
                 and r["reason"] == "nonfinite model output" and r["score"] == 0)), "source trial")


def source(n):
    p = SOURCE/"candidate-store/models"/n
    base = b.read(p/"baseline.json")
    require(base["model"] == n and base["spec_hash"] == b.digest(b.SPEC)
            and all(base[t] == v for t,v in PINS[n].items() if t != "failures")
            and b.digest(base["mask"]) == base["mask_sha256"], "baseline identity")
    files = sorted(p.glob("s*_b*.jsonl"))
    require(len(files) == 100, "source blocks")
    rows, hashes = {}, {}
    for f in files:
        block = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        require(len(block) == b.BLOCK, "source length")
        hashes[f.name] = b.sha(f)
        for r in block:
            a,k = r["sigma_pct"],r["trial_id"]
            require(a in b.LEVELS and 0 <= k < b.TRIALS and (a,k) not in rows
                    and f.name == "s%03d_b%02d.jsonl" % (a,k//b.BLOCK), "source key")
            check_row(n,a,k,r,base)
            rows[a,k] = r
    require([sum(rows[a,k]["status"] == "numeric_failure" for k in range(1000))
             for a in b.LEVELS] == PINS[n]["failures"], "historical failure counts")
    require([b.digest(hashes),b.sha(p/"baseline.json")] == FROZEN[n], "Shard 33 file hashes")
    return p, base, rows, b.digest(hashes)


def pilots(rows):
    first = {}
    for key in sorted(rows):
        first.setdefault((key[0],rows[key]["status"]), key)
    return list(first.values())


def load_model(n, gpu, p, base):
    import torch
    import nice_plan_b_expansion_worker_v01 as ex
    dev = b.old.init_torch(gpu)
    require(torch.cuda.is_bf16_supported(including_emulation=False), "native BF16 unavailable")
    require(str(torch.__version__) == base["torch"] and torch.version.cuda == base["cuda"]
            and torch.cuda.get_device_name(gpu) == base["gpu_model"], "runtime changed")
    b.offline()
    # Only restore the fixed auxiliary tensors of these exact, frozen masks.
    allow = {e["name"]:e for e in base["excluded"] if e["reason"] in
             ("fixed_auxiliary_levit", "shard11_explicit_auxiliary_exclusion")}
    original = b.masks

    def audited(model):
        entries, aliases, excluded, unknown = original(model)
        for key in unknown:
            require(key.endswith(".attention_biases") and key in allow
                    and n in ("efficientformerv2","levit")
                    and list(model.get_parameter(key).shape) == allow[key]["shape"], "unmapped tensor")
        for item in excluded:
            if item["name"] in allow:
                item["reason"] = allow[item["name"]]["reason"]
        return entries, aliases, excluded, []

    class Capture(b.Probe):
        def __init__(self, model):
            super().__init__(model)
            # Vision/Seg call .half() immediately after this constructor.
            self.native = copy.deepcopy(model)

    b.masks, b.Probe = audited, Capture
    b.REG[n] = dict(adapter="legacy_seg" if n=="deeplab" else "legacy_vision",
                    checkpoint=base["checkpoint"], cohort="VOC2012 val" if n=="deeplab" else "ImageNet-1K val",
                    metric="mIoU" if n=="deeplab" else "top1")
    m = ex.vision(n,p,dev,True) if n=="levit" else b.setup_legacy(n,dev,True)
    native = m.pert.native
    require(all(x.dtype == torch.float32 and x.device == dev for x in native.parameters()), "not pristine")
    pt = b.Noise(native,dev)
    require(pt.model_hash == m.pert.model_hash == base["model_state_sha256"]
            and pt.mask_hash == base["mask_sha256"] and m.manifest == base["manifest_sha256"]
            and pt.excluded == base["excluded"], "loaded identity")
    nets = dict(fp16=m.model, fp32=native, bf16=copy.deepcopy(native).bfloat16())
    for net in nets.values():
        net.eval().requires_grad_(False)
    return m, pt, nets


def cohort(n, m, base):
    import torch
    from torch.utils.data import DataLoader, Subset
    if n == "deeplab":
        import numpy as np
        for i in m.idx:
            im,mask = m.ds[i]
            yield m.tf(im).unsqueeze(0).to(m.dev,torch.float32), torch.tensor(
                np.array(mask),device=m.dev,dtype=torch.long)
    else:
        for x,y in DataLoader(Subset(m.ds,m.idx), batch_size=base["batch"], shuffle=False, num_workers=0):
            yield x.to(m.dev,torch.float32),y.to(m.dev)


def evaluate(net, batches, seg, clean=None):
    import torch
    dtype = next(net.parameters()).dtype
    total = correct = 0
    hist = torch.zeros(441, device=batches[0][0].device, dtype=torch.int64)
    for i,(x,y) in enumerate(batches):
        b.old.check()
        out = net(x.to(dtype))
        try:
            b.finite_hook(net, (), out)
        except b.NumericFailure:
            return dict(status="numeric_failure", batch=i, score=None, retention=None)
        if seg:
            logits = torch.nn.functional.interpolate(out["out"].float(),size=y.shape,mode="bilinear",align_corners=False)
            pred = logits.argmax(1)[0]
            valid = y < 21
            hist += torch.bincount(21*y[valid]+pred[valid],minlength=441)
        else:
            correct += (out.argmax(1)==y).sum()
            total += y.numel()
    if seg:
        h = hist.reshape(21,21).float()
        u = h.sum(0)+h.sum(1)-h.diag()
        score = float((h.diag()[u>0]/u[u>0]).mean())
    else:
        score = int(correct)/total
    require(math.isfinite(score), "invalid metric")
    return dict(status="ok", score=score, retention=score/clean if clean else None)


def perturb(pt, dest, r, replay):
    pt.apply(r["sigma_pct"]/100, r["seed_weight"], r["seed_bias"])
    for name, param, *_ in pt.items:
        dest["bf16"][name].copy_(param)
        if replay:
            dest["fp16"][name].copy_(param)


def tensors(x):
    import torch
    if isinstance(x,torch.Tensor):
        if x.is_floating_point() and x.numel():
            yield x
    elif isinstance(x,(tuple,list,dict)):
        for v in (x.values() if isinstance(x,dict) else x):
            yield from tensors(v)


def stats(x):
    import torch
    values = []
    for t in tensors(x):
        a = t.detach().float()
        peak = float(a.abs().amax())
        nan = pos = neg = 0
        if not math.isfinite(peak):
            nan,pos,neg = int(a.isnan().sum()),int(a.isposinf().sum()),int(a.isneginf().sum())
            peak = float(torch.where(a.isfinite(),a.abs(),0.).amax()) if nan+pos+neg < a.numel() else None
        values.append(dict(dtype=str(t.dtype), shape=list(t.shape), finite_absmax=peak,
                           nan=nan, posinf=pos, neginf=neg))
    return values


def bad(values):
    return any(t["nan"] or t["posinf"] or t["neginf"] for t in values)


def layers(net, x):
    log, handles = [], []
    def hook(name,side):
        def observe(mod, args, *result):
            values = stats(args if side=="in" else result[0])
            if values:
                log.append(dict(path=name, module=type(mod).__name__,side=side,
                                index=len(log), tensors=values))
        return observe
    try:
        for name,m in net.named_modules():
            handles.append(m.register_forward_pre_hook(hook(name,"in")))
            handles.append(m.register_forward_hook(hook(name,"out")))
        net(x)
    finally:
        for h in handles:
            h.remove()
    return dict(events=log, first_bad=next((e for e in log if bad(e["tensors"])),None),
                first_above_half_range=next((e for e in log if any(
                    (t["finite_absmax"] or 0)>65504 for t in e["tensors"])),None),
                output_nonfinite=bad(log[-1]["tensors"]))


def operator_probe(net, x):
    # Separate pass. Never count allocator contents as a numerical event.
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    stack, handles, findings = [], [], {}
    def upcast(v):
        if isinstance(v,torch.Tensor):
            return v.float() if v.is_floating_point() else v
        if isinstance(v,(list,tuple)):
            return type(v)(upcast(t) for t in v)
        if isinstance(v,dict):
            return {k:upcast(t) for k,t in v.items()}
        return v

    def enter(name):
        def save(mod,args):
            stack.append(name)
        return save
    def leave(mod,args,out):
        stack.pop()

    class Inspect(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            tag = str(func)
            watch = ("first_nonfinite" not in findings and
                     not any(t in tag for t in ("empty","resize_","as_strided","set_")))
            # Save pre-operation inputs before an in-place arithmetic write.
            before = stats((args,kw)) if watch and tag.split(".")[1].endswith("_") else None
            out = func(*args,**kw)
            if watch:
                for y in tensors(out):
                    peak = float(y.abs().amax())
                    key = ("first_nonfinite" if not math.isfinite(peak) else
                           "first_above_half_range" if peak > 65504 else None)
                    if key and key not in findings:
                        ins = before if before is not None else stats((args,kw))
                        findings[key] = dict(op=tag, path=stack[-1] if stack else None,
                                             inputs=ins, inputs_finite=not bad(ins), outputs=stats(out))
                        # Repeat only pure operators, on the SAME rounded operands.
                        # This is a local counterfactual, separate from end-to-end FP32.
                        if (key=="first_nonfinite" and ins and not bad(ins)
                                and x.dtype!=torch.float32 and not func._schema.is_mutable
                                and "dtype" not in kw and "out" not in kw):
                            try:
                                widened = stats(func(*upcast(args),**upcast(kw)))
                                findings[key]["same_inputs_fp32"] = widened
                                findings[key]["exceeds_fp16_range"] = any(
                                    (t["finite_absmax"] or 0)>65504 for t in widened)
                            except (TypeError,RuntimeError,ValueError) as e:
                                findings[key]["recheck_error"] = type(e).__name__
            return out
    try:
        for name,m in net.named_modules():
            handles.append(m.register_forward_pre_hook(enter(name)))
            handles.append(m.register_forward_hook(leave))
        with Inspect():
            result = net(x)
        findings["output_nonfinite"] = bad(stats(result))
    finally:
        for h in handles:
            h.remove()
    return findings


def trace(n,nets,batches,index,label):
    traces, brief = {}, {}
    x = batches[index][0]
    for mode,net in nets.items():
        b.old.check()
        sample = x.to(next(net.parameters()).dtype)
        rep = layers(net, sample)
        try:
            rep["ops"] = operator_probe(net,sample)
        except (RuntimeError,AttributeError,TypeError,ImportError,IndexError) as e:
            rep["ops"] = dict(instrument_error=type(e).__name__)
        traces[mode] = rep
        brief[mode] = {k:v for k,v in rep.items() if k != "events"}
    file = ART/f"{n}_trace_{label}_i{index:03}.json"
    b.atom(file,dict(model=n,batch=index,label=label,traces=traces))
    return dict(batch=index,file=file.name,sha256=b.sha(file),summary=brief)


def outcome(row):
    flags = [row[m]["status"] == "numeric_failure" for m in MODES[1:]]
    if any(flags):
        return ("both_nonfinite" if all(flags) else "fp32_nonfinite" if flags[0] else "bf16_nonfinite")
    return "both_finite_after_fp16_failure" if row["fp16"]["status"]=="numeric_failure" else "all_finite"


def report(n, data, stage, last=None):
    counts, probes, mismatch, unverifiable = {}, [], [], []
    for r in data.values():
        level = counts.setdefault(str(r["sigma_pct"]),collections.Counter())
        level[outcome(r)] += 1
        if "replay" in r:
            probes.append(r)
            if not r["matches_fp16"]:
                mismatch.append([r["sigma_pct"],r["trial_id"]])
            for item in r["trace"]:
                for mode,rep in item["summary"].items():
                    measured = r["replay"] if mode=="fp16" else r[mode]
                    failure = measured.get("batch")
                    if (rep["ops"].get("output_nonfinite") != rep["output_nonfinite"]
                        or ((failure is None or failure >= item["batch"]) and
                            rep["output_nonfinite"] != (failure == item["batch"]))):
                        unverifiable.append([r["sigma_pct"],r["trial_id"],item["batch"],mode])
    b.emit(n,"precision_summary",dict(timestamp=time.time(),model=n,phase=stage,
           rows=len(data),levels=counts,probe_count=len(probes),fp16_disagreement=mismatch,
           trace_disagreement=unverifiable,sigma=last))
    if stage in ("probe","done") and probes:
        # Small review index for first module/operation by matched trial.
        index = []
        for r in probes:
            for item in r["trace"]:
                group = {k:r[k] for k in ("sigma_pct","trial_id","matches_fp16","fp16","fp32","bf16")}
                group.update(batch=item["batch"],file=item["file"],sha256=item["sha256"])
                for mode,rep in item["summary"].items():
                    op = rep["ops"].get("first_nonfinite") or {}
                    group[mode+"_onset"] = dict(boundary=(rep["first_bad"] or {}).get("path"),
                        side=(rep["first_bad"] or {}).get("side"),op=op.get("op"),scope=op.get("path"),
                        inputs_finite=op.get("inputs_finite"),local_fp32_over_half=op.get("exceeds_fp16_range"),
                        over_half_range=(
                            rep["ops"].get("first_above_half_range") or {}).get("op"))
                index.append(group)
        b.emit(n,"fp32_diagnostic",dict(timestamp=time.time(),model=n,probes=index))


def read_pairs(n, rows, digest):
    done = {}
    for f in sorted(DATA.glob(n+"_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            key = (r["sigma_pct"],r["trial_id"])
            require(key not in done and r["source_digest"] == digest
                    and all(r[k] == rows[key][k] for k in ("model","seed_weight","seed_bias"))
                    and all(r[t]["status"] in ("ok","numeric_failure") for t in MODES), "pair provenance")
            for tr in r.get("trace",[]):
                require(b.sha(ART/tr["file"]) == tr["sha256"], "changed trace")
            done[key] = r
    return done


def run(n,gpu,limit):
    import torch
    gate()
    require(n in PINS and gpu in (0,1) and limit in LIMITS, "scope")
    p, base, rows, digest = source(n)
    done = read_pairs(n,rows,digest)
    probe_keys = pilots(rows)
    todo = probe_keys if limit==0 else [(a,k) for k in range(limit) for a in b.LEVELS]
    if limit:
        require(all(k in done and "replay" in done[k] for k in probe_keys), "missing diagnostics")
    m,pt,nets = load_model(n,gpu,p,base)
    dest = {name:dict(net.named_parameters()) for name,net in nets.items()}
    seg = n=="deeplab"
    stage = "probe" if not limit else "sweep"
    with torch.inference_mode():
        batches = list(cohort(n,m,base))
        require(sum(x.size(0) for x,y in batches) == (100 if seg else 5000), "cohort count")
        scores = {mode:evaluate(net,batches,seg)["score"] for mode,net in nets.items()}
        require(all(v and v>0 for v in scores.values()) and
                abs(scores["fp16"]/base["subset"]-1)<=.005, "baseline replay")
        identity = dict(model=n,clean=scores,source_digest=digest,source_job=SOURCE.name,
                        frozen=PINS[n],tf32=False,metric="mIoU" if seg else "top1",traced_pairs=len(probe_keys))
        bf = ART/f"{n}_precision_baseline.json"
        if bf.exists():
            require(b.read(bf)==identity, "clean score drift")
        else:
            b.atom(bf,identity)
        if not limit:
            trace(n,nets,batches,0,"clean")
        report(n,done,stage)
        for a,k in todo:
            if (a,k) in done:
                continue
            b.old.check()
            r = rows[a,k]
            tp = time.time()
            perturb(pt,dest,r,not limit)
            pair = {key:r[key] for key in ("model","sigma_pct","trial_id","seed_weight","seed_bias")}
            pair.update(source_digest=digest,gpu=gpu,job_id=ID,experiment="ET35",
                        fp16={key:r[key] for key in ("status","score","retention","reason")})
            for mode in ("fp32","bf16"):
                pair[mode] = evaluate(nets[mode],batches,seg,scores[mode])
            if not limit:
                replay = evaluate(nets["fp16"],batches,seg,scores["fp16"])
                pair["replay"] = replay
                pair["matches_fp16"] = (replay["status"] == r["status"] and
                    (replay["score"] is None or abs(replay["score"]-r["score"]) < 1e-6))
                idx = {d["batch"] for d in (replay,pair["fp32"],pair["bf16"]) if "batch" in d}
                pair["trace"] = [trace(n,nets,batches,i,f"s{a:03}_k{k:04}") for i in sorted(idx or {0})]
            pair.update(seconds=time.time()-tp,classification=outcome(pair))
            f = DATA/("%s_%03d.jsonl"%(n,len(done)//250))
            with f.open("a") as h:
                h.write(json.dumps(pair,separators=(",",":"),allow_nan=False)+"\n")
                h.flush()
                os.fsync(h.fileno())
            done[a,k] = pair
            if not limit or len(done)%25==0:
                b.syncfile(f,ART/f.name)
                report(n,done,stage,a)
        pt.restore()
        require(b.model_digest(nets["fp32"])==pt.model_hash, "native restoration")
        require(all(k in done for k in todo), "missing pairs")
        if limit == 1000:
            audit = read_pairs(n,rows,digest)
            require(audit == done and len(audit) == 10000, "disk readback")
        report(n,done,"done" if limit==1000 else stage)


# Barrier across models after each tier so the longest benchmark cannot starve another.
LIMITS = (0,100,400,1000)


def launch(n,gpu,limit,deadline,tmp):
    env = os.environ.copy()
    th = b.TH if n!="repvit" else JOB.parent/"nice-error-tolerance-plan-b-20261212-repair-shard01/repair-store/torch"
    env.update(NICE_DEADLINE=str(deadline),TMPDIR=tmp,TMP=tmp,TEMP=tmp,TORCH_HOME=str(th),
               PYTHONPATH=os.pathsep.join([str(b.STORE/"python-deps"),env.get("PYTHONPATH","")]),
               PYTHONDONTWRITEBYTECODE="1",HF_HOME=str(b.HF_OLD),HF_HUB_CACHE=str(b.HF_OLD/"hub"),
               HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_XET="1",TOKENIZERS_PARALLELISM="false",
               VOC_ROOT="/mnt/data/share/datasets/et-repair-voc2012")
    for key,leaf in (("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor"),
                     ("CUDA_CACHE_PATH","cuda"),("XDG_CACHE_HOME","xdg")):
        path = JOB/"runtime-cache"/n/leaf
        path.mkdir(parents=True,exist_ok=True)
        env[key] = str(path)
    return subprocess.Popen([str(PY),"-u",str(Path(__file__).resolve()),n,str(gpu),str(limit)],env=env)


def status(live,failed,limit,deadline,final=False):
    summaries = {}
    for n in PINS:
        f = ART/f"{n}_precision_summary.json"
        if f.exists():
            summaries[n] = b.read(f)
    total = sum(d["rows"] for d in summaries.values())
    now = time.time()
    devices = {}
    for gpu,(proc,n,started) in live.items():
        s = summaries.get(n,{})
        devices[str(gpu)] = dict(model=n,started=started,task_kind="probe" if not limit else "paired",
                                 sigma=s.get("sigma"),rows=s.get("rows",0))
    review = [n for n,d in summaries.items() if d["fp16_disagreement"] or d["trace_disagreement"]]
    completed = [n for n,d in summaries.items() if d["phase"]=="done" and d["rows"]==10000 and n not in failed]
    complete = len(completed) == len(PINS)
    doc = dict(campaign_shard=35,job_id=ID,code_commit=os.environ.get("COTS_GIT_COMMIT"),
               timestamp=now,deadline=deadline,revision="35",source=SOURCE.name,
               phase=("complete" if complete else "partial") if final else ("probe" if not limit else "sweep"),
               target_pairs=40000,paired_rows=total,precision_evaluations=total*2,
               formal_rows_added=0,tier=limit,completed=completed,errors=failed,
               review=review,models=summaries,audit="verified" if complete and not review else "pending")
    b.atom(ART/"scheduler_status.json",dict(timestamp=now,deadline=deadline,gpu=devices,
           validation=doc,formal_ledger_read_only=True))
    b.atom(ART/"shard35_validation_status.json",doc)
    if final:
        b.atom(ART/"shard_completion.json",doc)
    return complete and not review


def schedule(tmp):
    gate()
    deadline = time.time()+47.5*3600
    DATA.mkdir(exist_ok=True)
    b.atom(ART/"experiment_plan.json",dict(job_id=ID,predecessor=PREV.name,source=SOURCE.name,
        models=PINS,levels=b.LEVELS,tiers=LIMITS,deadline=deadline,paired_rows=40000,
        profiles="first historical failure and first finite trial where available at every level",
        design="one B1.2 draw in FP32, copy to BF16 and replay subset in FP16, TF32 disabled",
        score="clean denominator per dtype, null for nonfinite, original FP16 zeros preserved",
        formal_ledger_read_only=True))
    live,failed = {},{}
    try:
        for limit in LIMITS:
            wait = [n for n in PINS if n not in failed]
            while wait or live:
                now = time.time()
                for gpu,(proc,n,started) in list(live.items()):
                    rc = proc.poll()
                    if rc is not None:
                        del live[gpu]
                        if rc:
                            failed[n] = dict(tier=limit,returncode=rc)
                        continue
                    f = ART/f"{n}_precision_summary.json"
                    last = max(started,f.stat().st_mtime if f.exists() else 0)
                    if now > deadline+10 or now-last>1800:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        failed[n] = dict(tier=limit,reason="deadline" if now>deadline else "no progress")
                        del live[gpu]
                if now>=deadline:
                    wait.clear()
                for gpu in (0,1):
                    if wait and gpu not in live:
                        n = wait.pop(0)
                        live[gpu] = launch(n,gpu,limit,deadline,tmp),n,time.time()
                status(live,failed,limit,deadline)
                if live:
                    time.sleep(10)
            if time.time() >= deadline:
                break
    finally:
        for proc,_,_ in live.values():
            if proc.poll() is None:
                proc.terminate()
        for f in DATA.glob("*.jsonl"):
            g = ART/f.name
            if not g.exists() or b.sha(g)!=b.sha(f):
                b.syncfile(f,g)
    return 0 if status({},failed,limit,deadline,True) else 1


if __name__=="__main__":
    if len(sys.argv)==4:
        run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        gate()
        with (b.STORE/"adaptive_scheduler.lock").open("a") as lock, tempfile.TemporaryDirectory(
                prefix="et35-",dir="/tmp") as tmp:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise SystemExit(schedule(tmp))

