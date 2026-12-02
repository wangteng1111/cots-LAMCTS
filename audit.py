#!/usr/bin/env python3
"""Recompute the frozen NICE export without GPU, dependencies, or network."""
import csv, json, hashlib, math, statistics as st
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"derived"
OUT.mkdir(exist_ok=True)
sel=json.loads((ROOT/"selection.json").read_text())
def load(p):return json.loads(p.read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def write(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
trials=[];bases=[];masks=[];levels=[];checks=[];total=0
source_issues=[]
for f in load(ROOT/"source_index.json"):
    p=ROOT/f["path"]
    if not p.exists():
        source_issues.append({"path":f["path"],"error":"missing"});continue
    raw=p.read_bytes()
    sha=hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()
    if sha!=f["sha"]:source_issues.append({"path":f["path"],"error":"Git blob hash mismatch"})
for run in sel["runs"]:
    directory=ROOT/"remote"/"artifacts"/run["id"]
    for p in sorted(directory.glob("*_raw.jsonl")):
        model=p.name.removesuffix("_raw.jsonl")
        rows=[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
        total+=len(rows)
        accepted=model in run["models"]
        b=load(directory/(model+"_baseline.json"));m=load(directory/(model+"_manifest.json"))
        meta={"plan":run["plan"],"run_id":run["id"],"model":model,"included":accepted,"code_commit":run["code"],"checkpoint":b["checkpoint"],"dataset":b["dataset"],"metric":b["metric"],"baseline_subset":b["subset"],"baseline_full":b["full"],"subset_size":b["subset_size"],"perturbed_parameters":b["perturbed_parameters"],"manifest_sha256":b["manifest_sha256"]}
        bases.append(meta)
        for t in b["parameters"]:
            masks.append({**meta,"parameter":t["name"],"shape":json.dumps(t["shape"]),"numel":math.prod(t["shape"])})
        keys=Counter((r["sigma_pct"],r["trial"]) for r in rows)
        expected={(s,k) for s in range(10,101,10) for k in range(100)}
        duplicate=sum(n-1 for n in keys.values())
        bad=sum(r["model"]!=model or not math.isfinite(r["score"]) or r["manifest_sha256"]!=b["manifest_sha256"] or r["seed"]!=int(digest([model,r["sigma_pct"],r["trial"],20261201])[:15],16) for r in rows)
        payload=next((m[k] for k in ("samples","image_ids","token_ids") if k in m),None)
        manifest_ok=payload is not None and digest(payload)==m["sha256"]==b["manifest_sha256"]
        mask_ok=sum(math.prod(t["shape"]) for t in b["parameters"])==b["perturbed_parameters"]
        chk={"plan":run["plan"],"run_id":run["id"],"model":model,"included":accepted,"rows":len(rows),"duplicates":duplicate,"missing":len(expected-set(keys)),"unexpected":len(set(keys)-expected),"bad_rows":bad,"unique_seeds":len({r["seed"] for r in rows}),"manifest_ok":manifest_ok,"mask_count_ok":mask_ok}
        checks.append(chk)
        if accepted and not(len(rows)==1000 and not duplicate and not chk["missing"] and not chk["unexpected"] and not bad and chk["unique_seeds"]==1000 and manifest_ok and mask_ok):
            raise ValueError(chk)
        for r in rows:
            if not accepted:continue
            score=r["score"];q={**meta,**r,"retention":score/b["subset"]}
            if b["metric"] in ("accuracy","top1","zero-shot top1"):
                n=b["subset_size"];c=round(score*n)
                if not math.isclose(score,c/n,rel_tol=0,abs_tol=1e-12):raise ValueError(("noninteger accuracy",q))
                q.update(correct_derived=c,total_derived=n)
            elif b["metric"]=="inverse perplexity":
                q.update(perplexity_derived=1/score if score>0 else None,mean_nll_derived=-math.log(score) if score>0 else None,scored_tokens_derived=b["subset_size"]-math.ceil(b["subset_size"]/512))
            trials.append(q)
        if accepted:
            for s in range(10,101,10):
                v=[r["score"] for r in rows if r["sigma_pct"]==s]
                norm=[x/b["subset"] for x in v]
                levels.append({**meta,"sigma_pct":s,"n":len(v),"min_score":min(v),"max_score":max(v),"mean_score":st.mean(v),"median_score":st.median(v),"sd_score":st.stdev(v),"min_retention":min(norm),"mean_retention":st.mean(norm),**{f"yield_{t}":sum(x>=b["subset"]*t/100 for x in v)/len(v) for t in (70,80,90,95,99)}})
assert total==sel["raw_records_expected"],total
assert len(trials)==sel["selected_records_expected"],len(trials)
assert len({(r["model"],r["sigma_pct"],r["trial"]) for r in trials})==len(trials)
cohorts={"all_28":[r["model"] for r in bases if r["included"]],"imagenet_19":sel["cohorts"]["imagenet_supervised"],"imagenet_20":sel["cohorts"]["imagenet_supervised"]+sel["cohorts"]["imagenet_zero_shot"],"sst2":sel["cohorts"]["sst2"],"coco":sel["cohorts"]["coco"],"wikitext":sel["cohorts"]["wikitext"]}
group=[]
for name,models in cohorts.items():
    for s in (10,20,30):
        v=[r["min_retention"] for r in levels if r["model"] in models and r["sigma_pct"]==s]
        assert len(v)==len(models)
        group.append({"cohort":name,"sigma_pct":s,"n_models":len(v),"mean_min_retention":st.mean(v),**{f"models_at_least_{t}":sum(x>=t/100 for x in v) for t in (50,70,80,90,95,99)}})
write("trials_selected.csv",trials);write("baselines_all.csv",bases);write("parameter_masks_all.csv",masks);write("level_statistics_selected.csv",levels);write("cohort_10_20_30.csv",group);write("integrity_all_runs.csv",checks)
report={"raw_records":total,"selected_records":len(trials),"selected_models":len({r["model"] for r in trials}),"source_hash_issues":source_issues,"excluded":sel["excluded"],"cohorts":group}
(OUT/"audit_report.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
if source_issues:raise SystemExit("Original blob hashes failed; inspect derived/audit_report.json")
