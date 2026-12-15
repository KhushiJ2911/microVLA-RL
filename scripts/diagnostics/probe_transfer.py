"""Practice-only paired transfer diagnostic. Standalone, original smoke worker sources."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from hashlib import sha256
from pathlib import Path
import json
import os
import time
from uuid import uuid4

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


def run_start(files,rid,index,code):
    started=time.monotonic()
    verify_entry(files,rid,index,code)
    import tempfile
    import torch
    from infra.modal_app import RolloutConfig, _rollout_runtime, stage2_cpu_runtime, render_metadata
    from core import protocols as p, stage2_protocol as s
    from core.rollout import evaluation_runner,chunk_seed
    from core.policies import TinyVLA,sde_indices
    from core.stage2_evaluate import pairing_reasons
    jobs=sealed(ROOT/"practice.json",LOCK)["jobs"]
    job=jobs[index]
    require(job["verify_reset"] and job["max_steps"]==220 and not job.get("_progress"),"practice contract")
    checkpoints=sealed(ROOT/"smoke.json",SUMMARY)["checkpoints"][:4]
    policies={}
    for method,record in zip(METHODS,checkpoints,strict=True):
        require(record.get("method",record["arm"])==method,"method")
        path=ROOT/(method+".pt")
        digest=record["sha256"]
        require(s.digest(path)==digest,"checkpoint")
        policies[method]=("tiny:"+str(path),digest,digest)
    cfg=RolloutConfig(cpu=2,memory=6144)
    settings=p.stage_sde_settings()
    inject=sde_indices(**settings,steps=10)
    # Rotate order by start. Each policy is reloaded for each sampler.
    order=ARMS[index%8:]+ARMS[:index%8]
    if (index//8)%2:
        order=order[::-1]
    bundle=[]
    for arm in order:
        method,sampler=arm.split("/")
        bundle.append((method,dict(job,_eval=True,_stage_eval=True,_verify_noise=True,_strict_success=True,
                       video=False,_deployment_metrics=True,_arm=arm,_method=method,
                       sde=settings if sampler=="flow-sde" else None)))
    # Observe inputs without modifying sampler tensors or consuming the policy RNG.
    calls=[]
    original=TinyVLA._denoise_sde
    def observe(self,x,eps,t_index,s2,prefix):
        calls.append((int(t_index.item()),sha256(eps.cpu().numpy().tobytes()).hexdigest(),
                      sha256(x.cpu().numpy().tobytes()).hexdigest()))
        return original(self,x,eps,t_index,s2,prefix)
    expected=[]
    for i in range(44):
        g=torch.Generator().manual_seed(chunk_seed(job,i))
        base=torch.randn(1,16,7,generator=g)
        k=inject[torch.randint(len(inject),(),generator=g).item()]
        eps=torch.randn(1,16,7,generator=g)
        expected.append((k,sha256(eps.numpy().tobytes()).hexdigest(),sha256(base.numpy().tobytes()).hexdigest()))
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        device,env,renderer=_rollout_runtime(cfg,tmp)
        cpu=stage2_cpu_runtime()
        require(device=="cpu" and env is None and cpu["threads"]==2,"CPU pins")
        TinyVLA._denoise_sde=observe
        try:
            with evaluation_runner(policies,device,1,True,env,sequential=True) as run:
                for row,trajectory,video in run([bundle]):
                    arm=order[len(rows)]
                    method,sampler=arm.split("/")
                    n=row["policy_calls"]
                    require(row["arm"]==arm and row["method"]==method and row["init"]==job["init"]
                        and row["task_id"]==job["task_id"] and row["noise_seed"]==job["noise_seed"]
                        and row["mounted_checkpoint_sha256"]==row["checkpoint_sha256"]==policies[method][1]
                        and row["max_episode_steps"]==220 and 0<row["episode_length"]<=220
                        and n==(row["episode_length"]+4)//5 and row["steps"]==10 and row["n_action_steps"]==5
                        and row["chunk_size"]==16 and row["device"]=="cpu" and type(row["success"]) is bool
                        and type(row["strict_success"]) is bool and (not row["strict_success"] or row["persistent_success"])
                        and trajectory is None and video is None,"episode contract")
                    require(row["noise_sha256"]==[a[2] for a in expected[:n]],"base noise")
                    require(calls==(expected[:n] if sampler=="flow-sde" else []),"SDE injection")
                    row.update(sampler=sampler,injections=[a[:2] for a in calls],worker_source_sha256=SOURCE,
                               cpu_inference=cpu,modal_renderer=renderer,**render_metadata())
                    calls.clear()
                    rows.append(row)
        finally:
            TinyVLA._denoise_sde=original
    require(len(rows)==8,"missing arms")
    reasons=pairing_reasons(rows,job)
    return dict(index=index,run_id=rid,seconds=time.monotonic()-started,rows=rows,void=reasons,
                harness=code,source=SOURCE,practice=LOCK)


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
        require(item["index"]==index and item["run_id"]==rid and item["harness"]==code
                and item["source"]==SOURCE and item["practice"]==LOCK and len(rows)==8
                and set(r["arm"] for r in rows)==set(ARMS) and item["void"]==pairing_reasons(rows,job),"lineage")
        if item["void"]:
            void[str(index)]=item["void"]
        else:
            valid.append((job["task_id"],{r["arm"]:r for r in rows}))
    tasks=np.array([t for t,_ in valid])
    report=dict(run_id=rid,source=SOURCE,harness=code,practice=LOCK,valid=len(valid),void=void,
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
    code=sha256(Path(__file__).read_bytes()).hexdigest()
    targets={"practice.json":practice/"lock.json","smoke.json":practice/"summary.json","harness.txt":Path(__file__)}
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
    rid="microvla-transfer-"+uuid4().hex[:12]
    cfg=RolloutConfig(cpu=2,memory=6144)
    image=image_for(microvla_root(),None,cfg,files=[(path.resolve(),str(ROOT/name)) for name,path in targets.items()],
                    source_files=files)
    app=modal.App(rid)
    def remote(fn,limit,parallel):
        return app.function(image=image,cpu=2,memory=6144,timeout=limit,max_containers=parallel,
                            single_use_containers=True,serialized=True,retries=0)(fn)
    worker=remote(run_start,TIMEOUT,NWORKERS)
    finish=remote(analyze,180,1)
    amount=2.99
    one=rollout_reservation(cfg,1,TIMEOUT)
    analysis=rollout_reservation(cfg,1,180)
    # Journal each submission exactly once. No result is used to reorder or stop dispatch.
    order=[20*t+j for j in range(20) for t in range(10)]
    OUT.mkdir(exist_ok=False)
    (OUT/"returns").mkdir()
    (OUT/"submitted").mkdir()
    print("prior project complete hours",metered_cost(),"run",rid,flush=True)
    durations=[]
    def receive(index,data):
        require(data["run_id"]==rid and data["index"]==index and data["harness"]==code
                and len(data["rows"])==8 and 0<data["seconds"]<=TIMEOUT,"incomplete delivery")
        save(OUT/"returns"/f"{index:03d}.json",data)
        durations.append(data["seconds"])
    def claim(index):
        save(OUT/"submitted"/f"{index:03d}.json",dict(run=rid,index=index,timeout=TIMEOUT))
    with reserve(240,amount,app_name=rid) as receipt:
        with modal.enable_output(),receipt.run(app):
            save(OUT/"plan.json",dict(rid=rid,app_id=app.app_id,source=SOURCE,practice=LOCK,smoke=SUMMARY,
                harness=code,arms=ARMS,order=order,timeout=TIMEOUT,reserved=amount,telemetry_allowance=.01,
                per_start_max=one,analysis_max=analysis,parallel=NWORKERS,margin=1.4,replicates=10000,seed=12132026))
            print("app",app.app_id,"smoke",flush=True)
            claim(0)
            receive(0,worker.remote(files,rid,0,code))
            require(not json.loads((OUT/"returns/000.json").read_text())["void"],"smoke pairing failed")
            print("smoke passed",durations[0],flush=True)
            pending={}
            next_job=1
            errors=[]
            with ThreadPoolExecutor(max_workers=NWORKERS) as pool:
                while pending or next_job<len(order):
                    used=rollout_charge(cfg,durations,8*len(durations))
                    while (not errors and next_job<len(order) and len(pending)<NWORKERS
                           and used+one*(len(pending)+1)+analysis<=amount):
                        index=order[next_job]
                        claim(index)
                        pending[pool.submit(worker.remote,files,rid,index,code)]=index
                        next_job+=1
                    if not pending:
                        break
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        index=pending.pop(future)
                        try:
                            receive(index,future.result())
                        except Exception as exc:
                            errors.append(dict(index=index,error=repr(exc)))
                            print("delivery failure",errors[-1],flush=True)
                    print("returned",len(durations),"in flight",len(pending),"guarded USD",
                          round(rollout_charge(cfg,durations,8*len(durations)),4),flush=True)
            if errors:
                save(OUT/"errors.json",errors)
            require(len(durations)==200 and not errors,"incomplete, no partial inference")
            estimated=rollout_charge(cfg,durations,1600)
            require(estimated+analysis<=amount,"analysis headroom")
            rows=[json.loads((OUT/"returns"/f"{i:03d}.json").read_text()) for i in range(200)]
            summary=finish.remote(files,rid,code,rows)
            save(OUT/"summary.json",summary)
            sealed(OUT/"summary.json",summary["sha256"])
            cost=(sum(durations)+summary["seconds"])*cfg.hourly_cost/3600
            save(OUT/"cost.json",dict(worker_estimate=cost,guarded_estimate=estimated+analysis,app_id=app.app_id))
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
    print("complete hours project",total,"evaluation",apps.get(json.loads((OUT/"cost.json").read_text())["app_id"],"pending"),flush=True)


if __name__=="__main__":
    main()
