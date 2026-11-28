"""Fit continuous traces without a deployment-time mark latch, door label or write clock."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
import sys

import numpy as np
import torch

from . import delayed_binding_stream as game, interleave_revisit_train as store


BIRTHS = game.sites.previous.BIRTHS
STEPS, BATCH, INTERVAL = 384, 48, 64
LR, EXPLORATION = .012, .12
DIR = game.DATA / "stream-fit"


def path(birth,kind):
    return DIR / f"{kind}-{birth}.pt"


def protocol(birth,kind):
    digest = game.sites.previous.digest
    return dict(birth=birth,kind=kind,plan=digest(game.PLAN),body_code=digest(game.__file__),fit=digest(__file__),
                parent=digest(game.old.path(birth,"plastic")),root=digest(game.old.port.parent.path(birth)),
                steps=STEPS,batch=BATCH,lr=LR,exploration=EXPLORATION)


def start(birth,kind):
    model,inherited,_ = game.old.load(birth,"plastic")
    return model,game.Stream(birth,kind,inherited)


def load(birth,kind):
    model,head = start(birth,kind)
    ck = torch.load(path(birth,kind),map_location="cpu",weights_only=True)
    if ck["protocol"] != protocol(birth,kind) or ck["step"] != STEPS:
        raise ValueError("Incompatible or unfinished continuous-trace fit")
    saved = head.inherited.state_dict()
    for name,value in saved.items():
        torch.testing.assert_close(value,ck["head"]["inherited."+name],atol=0,rtol=0)
    head.load_state_dict(ck["head"],strict=True)
    return model,head.eval().requires_grad_(False),game.sites.previous.digest(path(birth,kind))


def train(birth,kind):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model,head = start(birth,kind)
    spec = protocol(birth,kind)
    live = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.Adam(live,lr=LR)
    initial,log,ledger = 0,[],[]
    if path(birth,kind).exists():
        ck = torch.load(path(birth,kind),weights_only=True,map_location="cpu")
        if ck["protocol"] != spec:
            raise ValueError("Incompatible checkpoint")
        head.load_state_dict(ck["head"],strict=True)
        opt.load_state_dict(ck["opt"])
        initial,log,ledger = ck["step"],ck["log"],ck["ledger"]
    guided = kind.endswith("guided")
    for step in range(initial+1,STEPS+1):
        scene,order,tape,lags = game.episodes(birth,step,BATCH)
        state = model.start(BATCH)
        z,m = head.start(BATCH)
        rewards,scores,lessons,routes = [],[],[],[]
        for site,draws,lag in zip(order,tape,lags,strict=True):
            state,z,m,receipt,lp,_,aux,_ = game.visit(model,head,state,z,m,scene,site,draws,lag,
                                                      exploration=EXPLORATION,teach=guided)
            scores.append(lp)
            rewards.append(receipt.paid)
            if guided:
                lessons.append(aux)
            routes.append(torch.stack((site,receipt.door,receipt.room,receipt.endpoint,receipt.paid.long()),1).to(torch.int8))
        paid = torch.stack(rewards)
        ret = paid.flip((0,)).cumsum(0).flip((0,))
        adv = (ret-ret.mean(1,keepdim=True))*(BATCH/(BATCH-1))
        policy = -(torch.stack(scores)*adv).mean()
        loss = policy + (torch.stack(lessons).mean() if guided else 0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(live,2.,error_if_nonfinite=True)
        opt.step()
        ledger.append(torch.stack(routes))
        log.append((paid.mean().item(),policy.item(),loss.item(),norm.item()))
        if step % INTERVAL == 0:
            game.sites.previous.atomic(path(birth,kind),lambda tmp:torch.save(dict(
                step=step,protocol=spec,head=head.state_dict(),opt=opt.state_dict(),log=log,ledger=ledger),tmp))
            print(kind,birth,step,np.array(log[-INTERVAL:]).mean(0).round(4).tolist(),flush=True)


def audit():
    result = {}
    for birth,kind in product(BIRTHS,game.KINDS):
        _,head,sha = load(birth,kind)
        ck = torch.load(path(birth,kind),weights_only=True,map_location="cpu")
        pauses = []
        for step,rows in enumerate(ck["ledger"],1):
            scene,order,_,lags = game.episodes(birth,step,BATCH)
            pauses.append(lags)
            site,door,room,end,paid = rows.long().unbind(2)
            torch.testing.assert_close(site,order)
            torch.testing.assert_close(room,door ^ scene.room_flip)
            torch.testing.assert_close(paid,2*(door==scene.best.T.gather(0,site)).long()-1)
            torch.testing.assert_close(paid.float(),scene.goals.T.gather(0,end))
        totals = np.array(pauses).reshape(-1,4,6).sum(1)
        np.testing.assert_array_equal(totals,np.full_like(totals,sum(game.LAGS)))
        result[f"{kind}/{birth}"] = dict(protocol=ck["protocol"],checkpoint=sha,
            routes=STEPS*BATCH*6, extra_body_ticks=int(totals.sum()*BATCH),
            controller_parameters=sum(p.numel() for n,p in head.named_parameters() if not n.startswith("inherited.")),
            last64_pay=np.array(ck["log"])[-INTERVAL:,0].mean())
    store._write_json(game.EVIDENCE/"stream-fit.json",result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=game.KINDS)
    parser.add_argument("--birth",type=int,choices=BIRTHS)
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.kind and args.birth:
        train(args.birth,args.kind)
    else:
        def run(case):
            b,k=case
            with (DIR/f"{k}-{b}.log").open("a",encoding="utf8") as stream:
                subprocess.run([sys.executable,"-m",__spec__.name,"--kind",k,"--birth",str(b)],
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run,product(BIRTHS,game.KINDS)))
        audit()
