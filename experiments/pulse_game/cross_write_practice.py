"""Reward-only continuations with two endpoint choices on one learned state or in series."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import receipt_order_fit as prior, receipt_order_world as world
from . import interleave_revisit_train as store


ROOT = world.sites.ROOT
DATA = ROOT / "data/cross-write-20261121"
EVIDENCE = ROOT / "docs/evidence/cross-write-20261121"
PLAN = EVIDENCE / "practice-plan.md"
DIR = DATA / "practice"
BIRTHS = prior.BIRTHS
KINDS = ("serial", "separate", "joint")
STEPS, BATCH, INTERVAL = 270, 48, 45


def path(birth, kind):
    return DIR / f"{kind}-{birth}.pt"


def protocol(birth, kind):
    return dict(birth=birth, kind=kind, steps=STEPS, batch=BATCH, learning_rate=prior.LR,
                exploration=prior.EXPLORATION, plan=prior.digest(PLAN), code=prior.digest(__file__),
                world=prior.digest(world.__file__), parent=prior.digest(prior.path(birth,"independent_mixed")))


def start(birth):
    model, head, _ = prior.load_final(birth,"independent_mixed")
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    return model, head


def load(birth,kind):
    if kind=="parent":
        return prior.load_final(birth,"independent_mixed")
    ck=torch.load(path(birth,kind), weights_only=True, map_location="cpu")
    if ck["protocol"]!=protocol(birth,kind) or ck["step"]!=STEPS:
        raise ValueError(f"Unfinished or changed checkpoint {birth}/{kind}")
    model,head=start(birth)
    for name,v in head.inherited.state_dict().items():
        torch.testing.assert_close(ck["head"]["inherited."+name],v,atol=0,rtol=0)
    head.load_state_dict(ck["head"],strict=True)
    return model,head.eval().requires_grad_(False),prior.digest(path(birth,kind))


def episode(birth,step):
    rng=np.random.default_rng([5621321,birth,step])
    scene=world.sites.make_game(rng.integers([6,2,2,2,2],size=(BATCH,5)))
    active=torch.from_numpy(rng.integers(2,size=BATCH))
    first=torch.from_numpy(rng.integers(2,size=BATCH))
    tail=torch.from_numpy(rng.integers(2,size=BATCH))
    order=torch.stack((first,1-first,1-active,active,tail,1-tail))
    changed=torch.from_numpy(rng.permutation(BATCH)<BATCH//2)
    new_map=scene.best.clone()
    rows=torch.arange(BATCH)
    new_map[rows,active]^=changed.long()
    later=replace(scene,best=new_map)
    shown=torch.from_numpy(rng.integers(2,size=(BATCH,2)))
    draws=torch.from_numpy(rng.random((6,BATCH,2),dtype=np.float32))
    e,r=world.starts(birth+713,step,"independent_mixed")
    return scene,later,order,shown,draws,e,r


def credit_returns(paid,kind):
    if kind=="serial":
        return paid.flip((0,)).cumsum(0).flip((0,))
    joint=4*(paid[-2:].gt(0).all(0)).to(paid)-1 if kind=="joint" else paid[-2:].sum(0)
    prefix=paid[:-2].flip((0,)).cumsum(0).flip((0,))+joint
    tails=joint.expand(2,-1) if kind=="joint" else paid[-2:]
    return torch.cat((prefix,tails))


def update(model,head,opt,birth,step,kind):
    before,after,order,shown,draws,e,r=episode(birth,step)
    source=(model.start(BATCH),*head.start(BATCH))
    sampled=[];scores=[];account=[]
    for i,site in enumerate(order):
        if i==4:
            common=source
        if i==5 and kind!="serial":
            source=common
        scene=before if i<3 else after
        idx=site[:,None]
        misleading=shown.gather(1,idx)[:,0]!=scene.best.gather(1,idx)[:,0]
        st,z,m,rc,logp,*_=world.visit(model,head,*source,scene,site,draws[i],e[i],r[i],misleading,
                                      exploration=prior.EXPLORATION)
        source=st,z,m
        sampled.append(rc.paid)
        scores.append(logp)
        account.append(torch.stack((site,rc.door,rc.room,rc.endpoint,rc.displayed_endpoint,rc.paid.long()),1).to(torch.int8))
    paid=torch.stack(sampled)
    returns=credit_returns(paid,kind)
    advantage=(returns-returns.mean(1,keepdim=True))*(BATCH/(BATCH-1))
    loss=-(torch.stack(scores)*advantage).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad],2.,error_if_nonfinite=True)
    opt.step()
    return torch.stack(account),[paid.mean().item(),paid[-2:].gt(0).all(0).float().mean().item(),loss.item(),norm.item()]


def train(birth,kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model,head=start(birth); opt=prior.new_optimizer(head)
    spec=protocol(birth,kind)
    start_step,ledger,logs=0,[],[]
    if path(birth,kind).exists():
        ck=torch.load(path(birth,kind),weights_only=True,map_location="cpu")
        if ck["protocol"]!=spec:
            raise ValueError("Training protocol changed")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        start_step,ledger,logs=ck["step"],ck["ledger"],ck["logs"]
    for step in range(start_step+1,STEPS+1):
        actual,metrics=update(model,head,opt,birth,step,kind)
        ledger.append(actual);logs.append(metrics)
        if step%INTERVAL==0:
            world.sites.previous.atomic(path(birth,kind),lambda tmp:torch.save(dict(protocol=spec,step=step,
                head=head.state_dict(),opt=opt.state_dict(),ledger=ledger,logs=logs),tmp))
            print(kind,birth,step,np.array(logs[-INTERVAL:]).mean(0).round(4).tolist(),flush=True)


def audit():
    report={}
    for b,k in product(BIRTHS,KINDS):
        _,_,sha=load(b,k)
        ck=torch.load(path(b,k),weights_only=True,map_location="cpu")
        for step,raw in enumerate(ck["ledger"],1):
            pre,post,order,shown,*_=episode(b,step)
            site,door,room,end,visible,pay=raw.long().unbind(2)
            torch.testing.assert_close(site,order)
            good=torch.cat((pre.best.T.gather(0,site[:3]),post.best.T.gather(0,site[3:])))
            torch.testing.assert_close(room,door^pre.room_flip)
            torch.testing.assert_close(pay,2*(door==good).long()-1)
            torch.testing.assert_close(pre.goals.T.gather(0,end),pay.float())
            torch.testing.assert_close(pre.goals.T.gather(0,visible),(2*(door==shown.T.gather(0,site)).long()-1).float())
        report[f"{k}/{b}"]=dict(checkpoint=sha,protocol=ck["protocol"],visits=STEPS*BATCH*6,
            last45_training_metrics=np.mean(ck["logs"][-INTERVAL:],axis=0).tolist())
    store._write_json(EVIDENCE/"practice-fit.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth",type=int,choices=BIRTHS)
    p.add_argument("--kind",choices=KINDS)
    p.add_argument("--jobs",type=int,default=8)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.birth and args.kind:
        train(args.birth,args.kind)
    else:
        def run(case):
            b,k=case
            with (DIR/f"{k}-{b}.log").open("a",encoding="utf8") as log:
                subprocess.run([sys.executable,"-m",__spec__.name,"--birth",str(b),"--kind",k],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run,product(BIRTHS,KINDS)))
        audit()
