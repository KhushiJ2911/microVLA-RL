"""One-time recovery for 157 (interrupted) and 199 (unsent). Preserve the first attempt."""
import json,os,runpy,time
from pathlib import Path
from hashlib import sha256
from uuid import uuid4

ORIGINAL=Path(__file__).with_name("probe_transfer.py")
CODE="2e07bc20ead656578fc8a99f59c618960905e3587229e1cd681116b3963c6979"
PARENT="microvla-transfer-faea3589490f"
MISSING=(157,199)
SOURCE = "a8d2f96ff8305c029d7695a8aae89ed8b0b9429ba409e8f4d060fc6b943c475d"
LOCK = "c132de0141c1d54a8c1547a71263409304d7868b26cbb39b3c966e241656d797"
SUMMARY = "5b52faf6655460d864bcc689eaf32bec4bd194f83f84d5122719e298ba36a9f6"
METHODS = ("v1","grpo","ppo","ppo-dense")
SAMPLERS = ("euler","flow-sde")
ARMS = tuple(m+"/"+s for m in METHODS for s in SAMPLERS)
ROOT = Path("/opt/probe-transfer")
OUT = Path("runs/probe-transfer-1213")
TIMEOUT = 650
NWORKERS = 64


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sealed(path, expected=None):
    raw = path.read_bytes()
    doc = json.loads(raw)
    digest = doc.pop("sha256")
    content = (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    require(sha256(content).hexdigest()==digest and (expected is None or expected==digest),str(path))
    return doc


def save(path, data):
    from core.common import atomic_write
    with atomic_write(path,"w",overwrite=False) as stream:
        json.dump(data,stream,sort_keys=True,indent=2,allow_nan=False)


def verify_entry(files,rid,key,code):
    from infra.modal_app import pin_stage2_cpu_env, claim_stage2_entry
    pin_stage2_cpu_env()
    require(claim_stage2_entry(("probe-transfer",rid,key))==1,"duplicate delivery")
    from core.stage_test_evidence import verify_worker_source
    require(verify_worker_source(files)==SOURCE,"worker mismatch")
    require(sha256((ROOT/"harness.txt").read_bytes()).hexdigest()==code,"diagnostic mismatch")


def analyze(files,rid,code,returns):
    started=time.monotonic()
    verify_entry(files,rid,"analysis",code)
    import numpy as np
    from core.stage2_evaluate import pairing_reasons
    from core import protocols as p
    jobs=sealed(ROOT/"practice.json",LOCK)["jobs"]
    void={}
    valid=[]
    for index,(item,job) in enumerate(zip(returns,jobs,strict=True)):
        rows=item["rows"]
        require(item["index"]==index and item["run_id"]==(rid if index in MISSING else PARENT) and item["harness"]==code
                and item["source"]==SOURCE and item["practice"]==LOCK and len(rows)==8
                and set(r["arm"] for r in rows)==set(ARMS) and item["void"]==pairing_reasons(rows,job),"lineage")
        if item["void"]:
            void[str(index)]=item["void"]
        else:
            valid.append((job["task_id"],{r["arm"]:r for r in rows}))
    tasks=np.array([t for t,_ in valid])
    report=dict(run_id=rid,parent=PARENT,recovered_indices=MISSING,recovery_code=sha256((ROOT/"recovery.txt").read_bytes()).hexdigest(),source=SOURCE,harness=code,practice=LOCK,valid=len(valid),void=void,
                bootstrap_seed=12132026,replicates=10000)
    require(len(jobs)==200 and set(tasks)==set(range(10)),"coverage")
    rng=np.random.default_rng(report["bootstrap_seed"])
    strata=[np.flatnonzero(tasks==t) for t in range(10)]
    draws=np.concatenate([rng.choice(ix,size=(10000,len(ix))) for ix in strata],axis=1)
    def effect(d):
        samples=d[draws].mean(axis=1)*100
        return dict(pp=float(d.mean()*100),ci95_pp=np.quantile(samples,[.025,.975]).tolist(),
                    task_net=[int(d[ix].sum()) for ix in strata])
    def comparison(a,b):
        d=a-b
        return dict(effect(d),both=int((a*b).sum()),neither=int(((a+b)==0).sum()),
                    gained=int((d==1).sum()),lost=int((d==-1).sum()))
    for metric in ("success","strict_success","persistent_success"):
        y={arm:np.array([int(rows[arm][metric]) for _,rows in valid]) for arm in ARMS}
        result=dict(counts={a:int(x.sum()) for a,x in y.items()},comparisons={})
        for m,b in [("grpo","v1"),("ppo","v1"),("ppo-dense","v1"),("ppo-dense","ppo")]:
            stats={}
            diffs=[]
            for sampler in SAMPLERS:
                x,z=y[m+"/"+sampler],y[b+"/"+sampler]
                stats[sampler]=comparison(x,z)
                diffs.append(x-z)
            stats["interaction"]=effect(diffs[1]-diffs[0])
            result["comparisons"][m+" vs "+b]=stats
        result["within_checkpoint"]={m:comparison(y[m+"/flow-sde"],y[m+"/euler"]) for m in METHODS}
        report[metric]=result
    report["per_task"]=[dict(task=t,n=len(ix),successes={arm:sum(int(valid[i][1][arm]["success"]) for i in ix)
                       for arm in ARMS}) for t,ix in enumerate(strata)]
    report["seconds"]=time.monotonic()-started
    return p.seal_manifest(**report)


def main():
    from infra.modal_app import modal, image_for, RolloutConfig, rollout_reservation, rollout_charge
    from infra.spend import reserve,metered_cost
    from core.common import microvla_root
    from core.stage_test_evidence import verify_worker_source
    from infra.modal_wandb import upload_online
    from infra.modal_sft import wandb_secrets
    wandb_secrets("online")
    run=Path("runs/stage2")
    files=json.loads((run/".stage2-runner/inputs.json").read_text())["source_files"]
    require(verify_worker_source(files)==SOURCE,"historical package mismatch")
    practice=run/"practice-smoke"
    lock=sealed(practice/"lock.json",LOCK)
    require(lock["protocol"]=="stage2-practice-v1" and len(lock["jobs"])==200 and
            all(sum(j["task_id"]==i for j in lock["jobs"])==20 for i in range(10)),"practice inventory")
    smoke=sealed(practice/"summary.json",SUMMARY)
    require(smoke["lock_sha256"]==LOCK and smoke["worker_source_sha256"]==SOURCE,"smoke")
    require(sha256(ORIGINAL.read_bytes()).hexdigest()==CODE,"original harness changed")
    code=CODE
    run_start=runpy.run_path(str(ORIGINAL))["run_start"]
    targets={"practice.json":practice/"lock.json","smoke.json":practice/"summary.json","harness.txt":ORIGINAL,"recovery.txt":Path(__file__)}
    for method,entry in zip(METHODS,smoke["checkpoints"][:4],strict=True):
        path=Path(entry["spec"].removeprefix("tiny:"))
        if method!="v1":
            require(entry["arm"]==method+"-100-1e-06" and entry["method"]==method,"smoke method")
            folder=run/"fits"/entry["arm"]/"round-2"
            fit=sealed(folder/"training.json")
            require(fit["checkpoint_sha256"]==entry["sha256"] and fit["status"]=="admitted" and
                    fit["inputs"]["source_sha256"]==SOURCE and path==(folder/"latest.pt").resolve(),"training")
        else:
            require(path==(microvla_root()/".worktrees/infer/runs/libero_tiny/latest.pt").resolve(),"v1")
        require(path.is_file(),"missing export")
        targets[method+".pt"]=path
    from infra.spend import active_apps
    parent=OUT/"plan.json"
    require(sha256(parent.read_bytes()).hexdigest()=="a49e09d62c4584b661c5d269c0f69aed28d4294962d6e423c5498628ed4e3f92","parent plan")
    old=json.loads(parent.read_text())
    require(old["harness"]==CODE and old["rid"]==PARENT and old["practice"]==LOCK and old["source"]==SOURCE,"parent")
    require(all(app_id!=old["app_id"] and name!=PARENT for name,app_id in active_apps()),"parent not stopped")
    errors=json.loads((OUT/"errors.json").read_text())
    require(len(errors)==1 and errors[0]["index"]==157 and "re-entry" in errors[0]["error"],"unrecognized failure")
    require({int(x.stem) for x in (OUT/"submitted").glob("*.json")}==set(range(199)),"submission journal")
    require({int(x.stem) for x in (OUT/"returns").glob("*.json")}==set(range(200))-set(MISSING),"return journal")
    rows=[None]*200
    fingerprints={}
    for i in range(200):
        if i in MISSING:
            continue
        raw=(OUT/"returns"/f"{i:03d}.json").read_bytes()
        fingerprints[str(i)]=sha256(raw).hexdigest()
        item=rows[i]=json.loads(raw)
        require(item["run_id"]==PARENT and item["index"]==i and item["harness"]==CODE
                and item["practice"]==LOCK and item["source"]==SOURCE and len(item["rows"])==8,"return")
    cfg=RolloutConfig(cpu=2,memory=6144)
    previous=[x["seconds"] for x in rows if x]
    spent=rollout_charge(cfg,previous,8*len(previous))
    unmeasured=rollout_reservation(cfg,3,TIMEOUT)
    amount=rollout_reservation(cfg,2,TIMEOUT)+rollout_reservation(cfg,1,180)
    total,by_app=metered_cost(per_app=True)
    prior=max(float(by_app.get(old["app_id"],0)),spent+unmeasured)
    require(prior+amount+.01<=3,"tranche exhausted")
    print("prior estimate with failures",prior,"recovery reservation",amount,"prior complete hours",total,flush=True)
    rid="microvla-transfer-recovery-"+uuid4().hex[:10]
    image=image_for(microvla_root(),None,cfg,files=[(path.resolve(),str(ROOT/name)) for name,path in targets.items()],
                    source_files=files)
    app=modal.App(rid)
    def remote(fn,limit,parallel):
        return app.function(image=image,cpu=2,memory=6144,timeout=limit,max_containers=parallel,
                            single_use_containers=True,serialized=True,retries=0)(fn)
    worker=remote(run_start,TIMEOUT,2)
    finish=remote(analyze,180,1)
    one=rollout_reservation(cfg,1,TIMEOUT)
    analysis=rollout_reservation(cfg,1,180)
    folder=OUT/"recovery"
    folder.mkdir(exist_ok=False)
    with reserve(240,amount,app_name=rid) as receipt:
        with modal.enable_output(),receipt.run(app):
            save(folder/"plan.json",dict(run=rid,app_id=app.app_id,parent=PARENT,code=CODE,
                recovery_code=sha256(Path(__file__).read_bytes()).hexdigest(),indices=MISSING,prior=prior,
                guarded_delivered=spent,failed_allowance=unmeasured,reserved=amount,return_hashes=fingerprints))
            print("recovery",app.app_id,flush=True)
            for item in worker.starmap([(files,rid,i,code) for i in MISSING],order_outputs=False):
                i=item["index"]
                require(i in MISSING and rows[i] is None and item["run_id"]==rid and item["harness"]==CODE,"recovery index")
                save(folder/f"{i:03d}.json",item)
                rows[i]=item
                print("recovered",i,flush=True)
            require(all(rows),"incomplete recovery")
            summary=finish.remote(files,rid,code,rows)
            save(OUT/"summary.json",summary)
            sealed(OUT/"summary.json",summary["sha256"])
            cost=(sum(rows[i]["seconds"] for i in MISSING)+summary["seconds"])*cfg.hourly_cost/3600
            save(OUT/"cost.json",dict(recovery_estimate=cost,prior_returned_estimate=sum(previous)*cfg.hourly_cost/3600,
                 failed_allowance=unmeasured,guarded_total=prior+amount+.01,app_id=app.app_id))
        receipt.succeeded(cost)
    event={"valid_starts":summary["valid"],"voids":len(summary["void"])}
    for metric in ("success","strict_success","persistent_success"):
        for arm,value in summary[metric]["counts"].items():
            event[metric+"/"+arm]=value
        for contrast,values in summary[metric]["comparisons"].items():
            for key,d in values.items():
                event[metric+"/"+contrast+"/"+key+"_pp"]=d["pp"]
    payload=dict(identity=dict(name=rid,id=rid,group="probe-transfer"),config=dict(stage=2,
                 diagnostic=True,practice=LOCK,source=SOURCE,harness=code,summary=summary["sha256"]),events=[event],axes={})
    save(OUT/"telemetry.json",payload)
    os.environ["MICROVLA_STAGE2_STEP"]=rid
    upload_online(payload,240)
    save(OUT/"online.json",dict(id=rid))
    total,apps=metered_cost(per_app=True)
    print("complete hours project",total,"original",apps.get(old["app_id"],"pending"),"evaluation",apps.get(json.loads((OUT/"cost.json").read_text())["app_id"],"pending"),flush=True)


if __name__=="__main__":
    main()
