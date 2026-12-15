"""Standalone diagnostic only. Host stages files, reserves spend and submits a single remote input."""
import json, os, sys, time
from pathlib import Path
from hashlib import sha256

ROOT = Path("/opt/review")
FLOW = ("grpo", "ppo", "ppo-dense")
EULER = ("dsrl", "expo", "expo-ft")
SOURCE = "a8d2f96ff8305c029d7695a8aae89ed8b0b9429ba409e8f4d060fc6b943c475d"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def lines(name):
    return [json.loads(row) for row in (ROOT / name).read_text().splitlines()]


def audit_a(out, fits, v1):
    import numpy as np
    import torch
    from collections import Counter, defaultdict
    from core import stage2_protocol as s, stage2_evidence as gates, protocols as p
    from core.policies import TinyVLA
    from core.rollout import chunk_seed
    from core.update_audit import optimizer_candidate
    from methods.stage2_euler_train import DeploymentGate, EulerReplay
    from methods.stage2_euler_policy import EulerPolicy, identical
    from methods.stage2_online import OnlineReplay, actor_batches
    import runpy
    statistics = runpy.run_path(str(ROOT/"analysis.py"))
    out["constant"] = [statistics["paired_seed_statistics"](x) for x in
                       ([0.]*5, [1/800]*5, [-1/800]*5, [1/800]*4+[0.])]
    q = torch.nn.Parameter(torch.ones(1))
    q.grad = q.detach().clone()
    _, rejection = optimizer_candidate(torch.optim.SGD([q], lr=.1), [q], .02, lambda: {"kl": .021})
    require(rejection == "kl_overshoot" and q.item() == 1, "rollback")
    for count in (199, 200):
        try:
            gates.exact_budget(dict(gpu="L4",gpu_seconds=5,accepted_steps=count,attempted_steps=count,
                demo_draws=count*s.DEMO_BATCH,rollout_draws=count*s.ROLLOUT_BATCH,stop_reason="kl_target_reached"))
        except gates.GateError:
            require(count == 199, "wrong rejection")
        else:
            require(count == 200, "early admission")
    out["budget_fixture"] = True
    by_arm = {}
    for label in ("zero-parity","sampler-parity","practice-smoke"):
        by_arm[label] = {(r["task_id"],r["init"][1]):r for r in lines(label)
                         if r["arm"] in ("v1","v1-euler")}
        require(len(by_arm[label])==200, "v1 rows")
    base = by_arm["practice-smoke"]
    out["between_runs"] = {}
    for label, rows in by_arm.items():
        changed = [k for k in base if rows[k]["success"] != base[k]["success"]]
        out["between_runs"][label] = dict(success=sum(r["success"] for r in rows.values()), changed=changed,
            differing={field:sum(rows[k].get(field)!=base[k].get(field) for k in base)
                       for field in ("mounted_checkpoint_sha256","worker_source_sha256","settled_obs_sha256",
                                     "first_frame_sha256","actions_sha256","episode_length","strict_success","host_cpu")})
    gate = DeploymentGate(ROOT/"gate.npz",s.read_sealed(ROOT/"gate-keys.json"),TinyVLA.load(ROOT/"v1.pt"))
    out["exports"] = {}
    for name in (*FLOW,*EULER,"grpo-a","ppo-a"):
        probe = name.endswith("-a")
        for tag in (("raw","ema99","ema999") if probe else ("latest",)):
            path = ROOT / (name+"-"+tag+".pt")
            if probe:
                digest = s.read_sealed(ROOT/(name+".json"))["checkpoints"][tag]
            else:
                receipt = s.read_sealed(ROOT/(name+"2.json"))
                require(receipt["inputs"]["actor_sha256"]==fits[name]["checkpoint_sha256"],"parent")
                digest = receipt["checkpoint_sha256"]
            require(s.digest(path)==digest, "export digest")
            policy = EulerPolicy.load(path) if name in EULER else TinyVLA.load(path)
            model = policy.base if name in EULER else policy
            require(identical(model.adapter.norm,v1.adapter.norm) and identical(model.adapter.tok,v1.adapter.tok)
                    and (model.flow_steps,model.horizon,model.n_exec)==(10,16,5),"deployment contract")
            frozen = dict(model.model.named_parameters())
            require(all(torch.equal(frozen[k],x) for k,x in v1.model.named_parameters() if not x.requires_grad),
                    "frozen weight drift")
            act,cmd,_ = gate.measure(policy)
            delta = (act-gate.reference[0]).abs().mean().item()
            result = dict(delta=delta,commands_changed=int((cmd!=gate.reference[1]).any(-1).sum()),
                          gripper_flips=int((cmd[:,-1].sign()!=gate.reference[1][:,-1].sign()).sum()),
                          command_mae=(cmd-gate.reference[1]).abs().mean().item())
            out["exports"][path.stem] = result
            if not probe:
                result["expected"] = receipt["metrics"]["movement"]["ema"]["v1_delta"]
                require(abs(delta-result["expected"])<1e-8,"gate mismatch "+name)
            if name in ("dsrl","expo"):
                shared = EulerPolicy.load(path,shared_base=TinyVLA.load(ROOT/"v1.pt"))
                twin = gate.measure(shared)
                require(torch.equal(act,twin[0]) and torch.equal(cmd,twin[1]),"shared load")
    print("exports verified",flush=True)
    seen = {}
    for family,name in (("flow","grpo"),("euler","dsrl")):
        rec = fits[name]["inputs"]["recording"]
        folder = ROOT/family
        rows = {Path(r["trajectory"]).name:r for r in lines(family+".jsonl")}
        require(len(rows)==800 and set(rows)==set(rec["shards"]), "episode inventory")
        groups = defaultdict(list)
        keys, labels, terms, seeds, tasks = [],[],[],[],[]
        for file in rec["shard_order"]:
            r = rows[file]
            key = (r["task_id"],r["reset_seed"],r["replica_id"])
            group = key[:2]
            groups[group].append(r["success"])
            with np.load(folder/file,allow_pickle=False) as d:
                m, rew, done = d["m"], d["reward"],d["done"]
                require(sum(m)==r["episode_length"] and done[-1] and not done[:-1].any()
                        and not rew[:-1].any() and rew[-1]==r["success"] and len(m)==r["policy_calls"],"terminal")
                require(len(r["noise_sha256"])==len(m), "noise count")
                for i,seed in enumerate(d["chunk_seed"]):
                    require(int(seed)==chunk_seed(r,i), "seed")
                    draw=v1.sample_noise(1,torch.Generator().manual_seed(int(seed)))
                    require(sha256(draw.numpy().tobytes()).hexdigest()==r["noise_sha256"][i],"noise")
                if family=="flow":
                    require(key not in seen,"duplicate")
                    seen[key]=r["noise_sha256"]
                else:
                    n=min(len(m),len(seen[key]))
                    require(seen[key][:n]==r["noise_sha256"][:n],"pairing")
                keys.extend([group]*len(m))
                labels.extend([r["success"]]*len(m))
                terms.extend(done.tolist())
                seeds.extend(d["chunk_seed"].tolist())
                tasks.extend([key[0]]*len(m))
        require(len(groups)==200 and all(len(g)==4 for g in groups.values()),"group cardinality")
        y=np.asarray(labels,dtype=float)
        prob=np.array([sum(groups[k])/4 for k in keys])
        expected=(y-prob)/(np.sqrt(prob*(1-prob))+1e-6)
        replay = (OnlineReplay([folder],p.V1_SHA256,shard_order=rec["shard_order"]) if family=="flow"
                  else EulerReplay(folder,rec))
        batches=actor_batches(len(keys),np.random.default_rng([100,1,1]))
        idx=np.concatenate([next(batches) for _ in range(200)])
        require(len(set(idx))==9600,"draw duplication")
        # Use contiguous reads once per file, covering exactly the sampled decisions.
        for part in np.array_split(np.sort(idx),200):
            if family=="flow":
                _,_,adv,stored=replay.batch(v1,part,with_seed=True)
                actual=adv.numpy()
            else:
                pairs=list(replay.rows(part))
                stored=[int(row["chunk_seed"]) for row,_ in pairs]
                actual=np.array([replay.advantages[e] for _,e in pairs])
            require(stored==[seeds[i] for i in part] and np.allclose(expected[part],actual,atol=1e-6),"index/advantage")
        a=expected[idx]
        out[family]=dict(total=len(keys),mixed=replay.metrics["mixed_groups"],positive=int((a>0).sum()),
            negative=int((a<0).sum()),zero=int((a==0).sum()),terminals=int(np.array(terms)[idx].sum()),
            tasks=dict(Counter(tasks[i] for i in idx)),groups=len(set(keys[i] for i in idx)),
            failures=sorted(set(r["episode_length"] for r in rows.values() if not r["success"])),
            successful_terminal_draws=int((np.array(terms)[idx]*y[idx]).sum()))
        print(family,out[family],flush=True)


def grad(loss,params):
    import torch
    return torch.cat([g.detach().flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])


def cos(x,y):
    import torch
    return torch.nn.functional.cosine_similarity(x,y,dim=0).item()


def gpu_audit(phase,out,fits,v1):
    import torch, numpy as np
    from core import stage2_protocol as s
    from core.policies import TinyVLA
    from core.replay import DemoReplay
    from methods.sft import pack_subset,pack_manifest,unpack_demo_cache
    from tempfile import TemporaryDirectory
    d=fits["grpo"]["inputs"]["demos"]
    for fn,digest in {**d["cache_files"],"manifest.json":d["cache_manifest_sha256"]}.items():
        require(s.digest(ROOT/"demos"/fn)==digest,"demo source")
    with TemporaryDirectory() as folder:
        pack=Path(folder)/"demos.npz"
        pack_subset(ROOT/"demos",d["demos_per_task"],d["pack_seed"],pack,episode_ids=d["demo_episode_ids"],verbose=False)
        require(s.digest(pack)==d["demo_pack_sha256"],"demo pack")
        cache=Path(folder)/"demo-cache"
        unpack_demo_cache(pack,cache,pack_manifest(pack))
        demo=DemoReplay(cache,v1,False)
        print("demo validated",flush=True)
        if phase=="B":
            flow_audit(out,fits,demo)
        else:
            euler_audit(out,fits,demo)


def flow_audit(out,fits,demo):
    import numpy as np, torch, math
    from core import protocols as p
    from core.policies import TinyVLA
    from methods import ppo,ppo_dense
    from methods.stage2_online import OnlineReplay,actor_batches,FlowAudit,check_replay,Episode,update_actor_ema
    from train import autocast
    rec=fits["grpo"]["inputs"]["recording"]
    replay=OnlineReplay([ROOT/"flow"],p.V1_SHA256,shard_order=rec["shard_order"])
    episodes=[Episode(str(path),replay.tasks[i],rec["resets"][path.name],p.V1_SHA256,
        replay.successes[i],int(end-start),0,220) for i,(path,start,end) in enumerate(zip(replay.shards,replay.starts,replay.ends))]
    policy=TinyVLA.load(ROOT/"v1.pt","cuda")
    frozen=TinyVLA.load(ROOT/"v1.pt","cuda")
    policy.trainable("vision+prefix")
    named=[(k,x) for k,x in policy.model.named_parameters() if x.requires_grad]
    params=[x for k,x in named]
    original=[x.detach().clone() for x in params]
    replay.cache_limit=1300*2**20
    advantages={"grpo":np.repeat(replay.advantages,np.diff(replay.ends,prepend=0))}
    for name,mode in (("ppo","sparse"),("ppo-dense","dense")):
        a,ev=ppo.advantages(frozen,replay,episodes,100,reward_mode=mode,
                            progress_sha256=rec["progress_sha256"] if mode=="dense" else None)
        old=fits[name]["metrics"]["critic"]
        out[name+"_reproduction"]={k:ev[k]==old[k] for k in ("feature_sha256","fold_sha256","reward_sha256","advantage_sha256")}
        require(out[name+"_reproduction"]["fold_sha256"] and out[name+"_reproduction"]["reward_sha256"],"folds or reward")
        advantages[name]=a
        print(name,out[name+"_reproduction"],flush=True)
    del frozen
    a,b=advantages["ppo"],advantages["ppo-dense"]
    out["dense"]=dict(correlation=np.corrcoef(a,b)[0,1],sign_flips=int((a*b<0).sum()),decisions=len(a),
                      mean_abs_change=float(np.abs(a-b).mean()))
    max_error=0.
    for path,ep in zip(replay.shards,episodes):
        with np.load(path,allow_pickle=False) as data:
            r,_,phi=ppo_dense.labels(dict(policy_calls=ep.decisions,success=ep.success,progress_sha256=rec["progress_sha256"]),data)
            v=np.linspace(.1,.9,len(r))
            diff=ppo.terminal_gae(r,data["done"],v-phi,reward_mode="dense")-ppo.terminal_gae(data["reward"],data["done"],v)
            max_error=max(max_error,float(np.abs(diff).max()),abs(r.sum()+phi[0]-ep.success))
    out["dense"]["telescoping_and_shift_max_error"]=max_error
    require(max_error<1e-10,"GAE identity")
    audit=FlowAudit(policy,replay,100,p.stage_sde_settings())
    check=check_replay(audit)
    out["replay"]={k:check[k] for k in ("ratio_max_error","kl_max","checked_decisions")}
    with torch.no_grad():
        seed_errors=[]
        for part in np.array_split(audit.indices,16):
            obs,rec0,_,seeds=replay.batch(policy,part,with_seed=True)
            generators=[torch.Generator().manual_seed(i) for i in seeds]
            with policy._sde_precision():
                _,actual=policy._sample_sde(obs,None,generators,**p.stage_sde_settings())
            require(torch.equal(actual["t_index"],rec0["t_index"]),"injection index")
            err=((actual["y"]-actual["mu_old"])-(rec0["y"]-rec0["mu_old"])).abs().max().item()
            seed_errors.append(err)
        out["replay"]["injection_residual_max"]=max(seed_errors)
        require(max(seed_errors)<1e-4,"injection noise")
    batches=actor_batches(len(a),np.random.default_rng([100,1,1]))
    draws=[next(batches) for _ in range(8)]
    reset=np.repeat([ep.task*2**48+ep.reset for ep in episodes],np.diff(replay.ends,prepend=0))
    held=np.flatnonzero(~np.isin(reset,reset[np.concatenate(draws)]))
    require(len(held)>0,"no held resets")
    held=np.random.default_rng(100).permutation(held)[:384]
    out["held_rows"]=len(held)
    out["held_groups"]=len(set(reset[held]))
    def score(idx):
        with torch.no_grad():
            rows=[]
            for part in np.array_split(idx,math.ceil(len(idx)/48)):
                obs,record,_,_=replay.batch(policy,part)
                rows.append(policy.logprob(obs,record)[0].cpu().numpy())
            return np.concatenate(rows)
    before=score(held)
    @torch.no_grad()
    def paired_commands():
        result=[]
        for prefix,record,_,(noise,eps),_ in audit.batches:
            sde,_=policy._denoise_sde(noise,eps,record["t_index"],record["s2"],prefix)
            euler=policy.euler_from_cache(noise,prefix)
            result.append(torch.stack([policy.commands(x)[:,:5].clone() for x in (sde,euler)],1))
        return torch.cat(result)
    initial_commands=paired_commands()
    out["curves"]={}
    first={}
    for name in FLOW:
        replay.decision_advantage=advantages[name]
        demo_rng=np.random.default_rng([100,1,2])
        opt=torch.optim.AdamW(params,lr=fits[name]["inputs"]["config"]["lr"])
        with torch.no_grad():
            for x,y in zip(params,original):
                x.copy_(y)
        ema=[x.clone() for x in original]
        torch.manual_seed(1001)
        curve=out["curves"][name]=[]
        for step,idx in enumerate(draws,1):
            obs,record,adv,_=replay.batch(policy,idx)
            lp,kl=policy.logprob(obs,record)
            ratio=(lp-record["logp_old"]).exp()
            actor=-torch.minimum(ratio*adv,ratio.clamp(.9,1.1)*adv).mean()
            frames,actions,_=zip(*demo.sample(16,demo_rng,execution_prefix=True))
            data=policy.collate(frames)
            data["actions"]=torch.as_tensor(np.stack(actions),device=policy.device)
            with autocast(policy.device):
                fm=policy.loss(data,reduction="mean")
            r=grad(.75*actor,params)
            d=grad(.25*fm,params)
            opt.zero_grad(set_to_none=True)
            (.75*actor+.25*fm).backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            prior=torch.cat([x.detach().flatten() for x in params])
            opt.step()
            move=torch.cat([x.detach().flatten() for x in params])-prior
            update_actor_ema(ema,params,.999)
            with torch.no_grad():
                diff=policy.logprob(obs,record)[0]-lp
                log_ratio,kls,_,_=audit.likelihoods()
            require(torch.isfinite(kls).all() and kls.mean()<=.02,"KL")
            row=dict(step=step,reward_norm=r.norm().item(),demo_norm=d.norm().item(),cosine=cos(r,d),
                combined_norm=norm.item(),actor_loss=actor.item(),demo_loss=fm.item(),step_norm=move.norm().item(),
                reward_descent_cosine=cos(-r,move),demo_descent_cosine=cos(-d,move),
                drawn_alignment=(adv*diff).mean().item(),kl=kls.mean().item(),
                clip_active=(((adv>0)&(ratio>1.1))|((adv<0)&(ratio<.9))).float().mean().item())
            if step==1:
                first[name]=r
                row["demo_sha256"]=sha256(d.cpu().numpy().tobytes()).hexdigest()
                row["receipt_norm"]=fits[name]["metrics"]["updates"][0]["grad_norm"]
                row["zero_reward_tensors"]=sum(not bool(x.any()) for x in r.split([x.numel() for x in params]))
                require(row["kl"]<.01 and row["reward_norm"]>0,"no initial gradient")
                # Fresh AdamW controls use identical initial weights and optimizer defaults.
                for label,g in (("reward_only",r),("demo_only",d),("reversed",d-r)):
                    x=torch.nn.Parameter(prior.clone())
                    x.grad=g.clone()
                    torch.nn.utils.clip_grad_norm_([x],1.)
                    torch.optim.AdamW([x],lr=opt.param_groups[0]["lr"]).step()
                    row[label+"_step_cosine"]=cos(move,x.detach()-prior)
            curve.append(row)
            require(row["kl"]<.01,"early target stop")
        raw=score(held)-before
        moved=paired_commands()-initial_commands
        out[name+"_paired_commands"]=dict(sde_mae=moved[:,0].abs().mean().item(),
            euler_mae=moved[:,1].abs().mean().item(),cosine=cos(moved[:,0].flatten(),moved[:,1].flatten()))
        displacement=torch.cat([(x.detach()-y).flatten() for x,y in zip(params,original)])
        with torch.no_grad():
            for x,y in zip(params,ema):
                x.copy_(y)
        shadow=score(held)-before
        out[name+"_held"]=dict(raw_alignment=float(np.mean(raw*advantages[name][held])),
            ema_alignment=float(np.mean(shadow*advantages[name][held])),
            raw_abs=float(np.abs(raw).mean()),ema_abs=float(np.abs(shadow).mean()),
            retained_norm=float(torch.cat([(x-y).flatten() for x,y in zip(ema,original)]).norm()/displacement.norm()))
        print(name,curve[0],out[name+"_held"],flush=True)
    out["dense"]["gradient_cosine"]=cos(first["ppo"],first["ppo-dense"])


def euler_audit(out,fits,demo):
    from copy import deepcopy
    import torch,numpy as np
    from core import stage2_protocol as s
    from core.policies import TinyVLA
    from methods import stage2_euler_train as et,expo,dsrl
    from methods.stage2_euler_policy import EulerPolicy
    replay=et.EulerReplay(ROOT/"euler",fits["dsrl"]["inputs"]["recording"])
    out["curves"]={}
    for name in EULER:
        cfg=fits[name]["inputs"]["config"]
        base=TinyVLA.load(ROOT/"v1.pt","cuda")
        policy=EulerPolicy(base,name,base.model_config.width,seed=100)
        if name=="dsrl":
            policy.actor.set_fixed_std(True)
        groups=et.components(policy,cfg["components"])
        opt=torch.optim.Adam([dict(params=params,lr=cfg["components"][key]) for key,params in groups.items()])
        indices=et.euler_audit_indices(replay,cfg)
        audit=et.CandidateAudit(policy,replay,indices)
        initial=deepcopy(policy.actor)
        draws,demo_rng,eps_rng,next_rng,edit_rng,actor_rng,ft_rng=(
            np.random.default_rng([100,1,i]) for i in (1,2,11,12,13,14,15))
        torch.manual_seed(1001)
        batches=et.actor_batches(int(replay.ends[-1]),draws)
        curve=out["curves"][name]=[]
        for step in range(1,9):
            idx=next(batches)
            obs,values=replay.batch(policy,idx)
            demos=et.demo_batch(demo,policy,demo_rng)
            eps=et.training_draws(policy,eps_rng,16)
            record={"step":step,"success_draws":int(values["reward"].sum())}
            if name=="dsrl":
                losses,metrics=et.dsrl_losses(policy,values,demos,eps)
                params=groups["noise_head"]
                rl=grad(.75*metrics["noise_ppo_loss"],params)
                sup=grad(.25*metrics["demo_loss"],params)
                record.update(rl_norm=rl.norm().item(),demo_norm=sup.norm().item(),cosine=cos(rl,sup))
                if step==1:
                    reverse=dsrl.objective(policy.actor,dict(values,advantage=-values["advantage"]),beta=.01,clip=.2)[0]
                    record["reverse_cosine"]=cos(rl,grad(reverse,params))
            else:
                pair=et.next_candidates(policy,replay,idx,values["done"],next_rng,edit_rng)
                eta=et.training_draws(policy,actor_rng,len(idx),edit=True)
                losses,metrics=et.expo_losses(policy,obs,values,demos,pair,eps,eta,int(ft_rng.integers(0,2**63)))
                features=policy.conditioning(values["features"],values["task_id"])
                edit,logd,_=policy.actor.sample(features,values["base_prefix"],eta)
                params=groups["editor"]
                q=grad(-.75*policy.critics(features,edit).amin(-1).mean(),params)
                ent=grad(.0075*logd.mean(),params)
                sup=grad(.25*metrics["demo_loss"],params)
                record.update(q_norm=q.norm().item(),entropy_norm=ent.norm().item(),demo_norm=sup.norm().item(),
                              q_to_rest=float(q.norm()/(ent+sup).norm().clamp_min(1e-25)),
                              td=metrics["mean_abs_td_error"].item())
            result,reason=et.candidate_update(opt,groups,losses,audit.measure)
            require(reason is None and result["kl"]<.01,"Euler candidate rejected")
            if name!="dsrl":
                with torch.no_grad():
                    for target,critic in zip(policy.target.parameters(),policy.critics.parameters()):
                        target.copy_(target*.995+critic*.005)
            record.update(kl=result["kl"],command_mae=result["selected_command_delta"])
            record.update({k+"_combined":v for k,v in result["component_grad_norm"].items()})
            curve.append(record)
        print(name,curve[0],curve[-1],flush=True)
        path=ROOT/(name+"-latest.pt")
        require(s.digest(path)==s.read_sealed(ROOT/(name+"2.json"))["checkpoint_sha256"],"trained export")
        fitted=EulerPolicy.load(path,"cuda")
        with torch.no_grad():
            fixed=audit.fixed
            if name=="dsrl":
                mu,logstd=fitted.actor(fixed["features"],fixed["task_id"])
                out[name+"_trained"]=dict(mean_abs=mu.abs().mean().item(),std_error=logstd.abs().max().item(),
                                          kl=.5*mu.square().flatten(1).sum(1).mean().item())
            else:
                f,b,eta=audit.features,fixed["base_prefix"],audit.eta
                a0,m0=expo.select_action(initial,fitted.critics,f,b,eta)
                a1,m1=expo.select_action(fitted.actor,fitted.critics,f,b,eta)
                scores=m1["twin_scores"]
                gap=scores[:,1]-scores[:,0]
                double=deepcopy(fitted.critics).double()
                different=double(f.double(),m1["edited_prefix"].double()).amin(-1)>double(f.double(),b.double()).amin(-1)
                out[name+"_trained"]=dict(rows=len(f),wins=int(m1["winner"].sum()),initial_wins=int(m0["winner"].sum()),
                    twin_sign_agreement=float(((gap[:,0]>0)==(gap[:,1]>0)).float().mean()),
                    fp64_flips=int((different!=m1["winner"]).sum()),editor_winner_flips=int((m0["winner"]!=m1["winner"]).sum()),
                    selected_mae=float((a1-b).abs().mean()),initial_editor_mae=float((a0-b).abs().mean()),
                    replace_editor_mae=float((a1-a0).abs().mean()),edit_only_mae=float((m1["edited_prefix"]-m0["edited_prefix"]).abs().mean()))



def worker(phase, files, rid, code_hash):
    started=time.monotonic()
    from infra.modal_app import pin_stage2_cpu_env, claim_stage2_entry
    pin_stage2_cpu_env()
    require(claim_stage2_entry(("probe-diagnostic",rid))==1,"re-entry")
    from core.stage_test_evidence import verify_worker_source
    from core.common import add_microvla_to_path
    add_microvla_to_path()
    from core import stage2_protocol as s, protocols as p
    from core.policies import TinyVLA
    from core.rollout import setup_threads
    import torch,traceback
    setup_threads(2)
    torch.set_float32_matmul_precision("highest")
    out=dict(id=rid,phase=phase,source=verify_worker_source(files),harness=code_hash,torch=str(torch.__version__))
    try:
        require(s.digest(ROOT/"harness.txt")==code_hash,"harness drift")
        fits={name:s.read_sealed(ROOT/(name+"1.json")) for name in (*FLOW,*EULER)}
        require(s.digest(ROOT/"v1.pt")==p.V1_SHA256,"v1 digest")
        for name,fit in fits.items():
            inp=fit["inputs"]
            require(inp["actor_sha256"]==inp["behavior_sha256"]==p.V1_SHA256 and
                    inp["config"]["seed"]==100 and inp["config"]["round"]==1 and
                    inp["source_sha256"]==SOURCE,"wrong fit")
            for key,fn in (("gate_pack_sha256","gate.npz"),("gate_keys_sha256","gate-keys.json")):
                require(s.digest(ROOT/fn)==inp[key],"gate digest")
            ref=fits["grpo" if name in FLOW else "dsrl"]["inputs"]
            require(inp["recording"]==ref["recording"] and inp["demos"]==ref["demos"],"inconsistent inputs")
        for family,name in (("flow","grpo"),("euler","dsrl")):
            if phase==("B" if family=="euler" else "C"):
                continue
            rec=fits[name]["inputs"]["recording"]
            require(len(rec["shards"])==800 and all(s.digest(ROOT/family/k)==v for k,v in rec["shards"].items()),"shards")
        v1=TinyVLA.load(ROOT/"v1.pt")
        v1.trainable("vision+prefix")
        if phase=="A":
            audit_a(out,fits,v1)
        else:
            gpu_audit(phase,out,fits,v1)
    except Exception:
        out["error"]=traceback.format_exc()
    out["seconds"]=time.monotonic()-started
    return json.loads(json.dumps(out,allow_nan=False,default=lambda x:x.item()))


def main(phase):
    from infra.modal_app import modal,image_for,RolloutConfig
    from infra.modal_stage2 import RATE
    from infra.spend import reserve,MARGIN
    from core.common import microvla_root
    from core.stage_test_evidence import verify_worker_source
    from uuid import uuid4
    from hashlib import file_digest
    from core.common import atomic_write
    out=Path("runs/probe-1213")
    out.mkdir(exist_ok=True)
    def save(path,data):
        with atomic_write(path,"w") as f:
            json.dump(data,f,indent=2,allow_nan=False)
    if phase!="A":
        previous=json.loads((out/("A.json" if phase=="B" else "B.json")).read_text())
        require("error" not in previous,"blocked")
    files=json.loads(Path("runs/stage2/.stage2-runner/inputs.json").read_text())["source_files"]
    require(verify_worker_source(files)==SOURCE,"source lineage differs")
    root=microvla_root()
    home=root/".worktrees/infer/runs"
    run=Path("runs/stage2")
    assets={"v1.pt":home/"libero_tiny/latest.pt","harness.txt":Path(__file__)}
    for key in ("gate.npz","gate-keys.json"):
        assets[key]=run/"gate-decisions"/key
    for name in (*FLOW,*EULER):
        folder=run/"fits"/(name+"-100-"+("1e-05" if name=="dsrl" else "1e-06"))
        assets[name+"1.json"]=folder/"round-1/training.json"
        if phase=="A" or (phase=="C" and name in EULER):
            assets[name+"2.json"]=folder/"round-2/training.json"
            assets[name+"-latest.pt"]=folder/"round-2/latest.pt"
    if phase=="A":
        assets["analysis.py"]=Path("experiments/05_comparison/analysis.py")
        for label in ("zero-parity","sampler-parity","practice-smoke"):
            assets[label]=run/label/"results.jsonl"
        for name in ("grpo-a","ppo-a"):
            folder=Path("runs/stage2-probe")/name
            assets[name+".json"]=folder/"fit.json"
            for tag in ("raw","ema99","ema999"):
                assets[name+"-"+tag+".pt"]=folder/(tag+".pt")
    else:
        for name in ("manifest.json","actions.bin","episode.bin","frame.bin","images.bin","state.bin","task.bin"):
            assets["demos/"+name]=home/"libero_cache_96"/name
    image=image_for(root,None,source_files=files)
    for family,tag in (("flow","flow-sde"),("euler","euler")):
        if phase==("B" if family=="euler" else "C"):
            continue
        folder=run/"recordings"/("v1-"+tag+"-100")
        assets[family+".jsonl"]=folder/"results.jsonl"
        paths=list((folder/"shards").glob("*.npz"))
        require(len(paths)==800 and all(x.is_file() and not x.is_symlink() for x in paths),"missing shards")
        image=image.add_local_dir(folder/"shards",str(ROOT/family),ignore=lambda path:Path(path).suffix!=".npz")
    for key,path in assets.items():
        require(path.is_file(),str(path))
        image=image.add_local_file(path.resolve(),str(ROOT/key))
    with open(__file__,"rb") as f:
        code_hash=file_digest(f,"sha256").hexdigest()
    rid="microvla-probe-"+phase.lower()+"-"+uuid4().hex[:12]
    app=modal.App(rid)
    cpu=phase=="A"
    limit={"A":1200,"B":780,"C":520}[phase]
    rate=RolloutConfig(cpu=2,memory=6144).hourly_cost/3600 if cpu else RATE
    reserved=round((limit+90)*rate*MARGIN,6)+.000001
    fn=app.function(image=image,cpu=2 if cpu else 4,memory=6144,gpu=None if cpu else "L4",
                    max_containers=1,single_use_containers=True,retries=0,timeout=limit,serialized=True)(worker)
    prior=sum(json.loads(f.read_text())["reserved"] for f in out.glob("*.reserve"))
    require(prior+reserved+.01<=1 and not (out/(phase+".json")).exists(),"diagnostic budget or duplicate")
    print(rid,phase,prior,reserved,flush=True)
    with reserve(240,reserved,app_name=rid) as charge:
        save(out/(rid+".reserve"),dict(reserved=reserved,phase=phase,source=SOURCE,code=code_hash))
        with modal.enable_output(),charge.run(app):
            print("app",app.app_id,flush=True)
            result=fn.remote(phase,files,rid,code_hash)
            result.update(app_id=app.app_id,reserved=reserved,compute_estimate=rate*result["seconds"])
        path=out/((rid+"-failed" if "error" in result else phase)+".json")
        save(path,result)
        print(path,result.get("error","OK"),result["seconds"],flush=True)
        require("error" not in result and result["id"]==rid and result["source"]==SOURCE,"diagnostic incomplete")
        charge.succeeded(result["compute_estimate"])


def publish():
    from infra.modal_wandb import upload_online
    from core.common import atomic_write
    out=Path("runs/probe-1213")
    for phase in ("B","C"):
        path=out/(phase+".json")
        if not path.exists():
            continue
        data=json.loads(path.read_text())
        rid=data["id"]
        if (out/(rid+".online")).exists():
            continue
        events=[{"step":i+1} for i in range(8)]
        for method,curve in data["curves"].items():
            for i,row in enumerate(curve):
                events[i].update({method+"/"+k:v for k,v in row.items() if isinstance(v,(float,int))})
        payload=dict(identity=dict(name=rid,group="probe-diagnostic",id=rid),config=dict(stage=2,
            source=SOURCE,harness=data["harness"],diagnostic=True,phase=phase),events=events,
            axes={k:"step" for e in events for k in e if k!="step"})
        prior=sum(json.loads(f.read_text())["reserved"] for f in out.glob("*.reserve"))
        require(prior+.005<=1,"telemetry ceiling")
        with atomic_write(out/(rid+"-wandb.reserve"),"w",overwrite=False) as stream:
            json.dump(dict(reserved=.005,phase=phase,telemetry=True),stream)
        os.environ["MICROVLA_STAGE2_STEP"]=rid+"-wandb"
        try:
            upload_online(payload,240)
        finally:
            os.environ.pop("MICROVLA_STAGE2_STEP",None)
        with atomic_write(out/(rid+".online"),"w") as stream:
            stream.write("online")


if __name__=="__main__":
    if sys.argv[1]=="remaining":
        try:
            for phase in ("A","B","C"):
                if not Path("runs/probe-1213",phase+".json").exists():
                    main(phase)
        finally:
            try:
                publish()
            finally:
                from infra.spend import metered_cost
                total,amounts=metered_cost(per_app=True)
                print("Complete hours, project USD",total,flush=True)
                for path in Path("runs/probe-1213").glob("*.json"):
                    rid=json.loads(path.read_text()).get("app_id")
                    print(path.name,rid,"USD",amounts.get(rid,"pending"),flush=True)
    else:
        main(sys.argv[1])
