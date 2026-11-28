"""Causal cut only the two online coefficient writes during the visual or the taste packet."""

from dataclasses import replace
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import receipt_order_fork as fork, interleave_revisit_train as store


KINDS=("parent","independent_mixed")
PLAN=fork.fit.EVIDENCE/"write-cut-plan.md"


def endpoints(head,z,m,inputs,starts):
    states,z=head.trace(inputs,z)
    keys=F.normalize(head.address(states),dim=-1,eps=1e-5)
    actions=head.direction(states).squeeze(-1).tanh()
    strength=head.when(torch.cat((states,inputs),-1)).squeeze(-1).sigmoid()*head.inherited.rate.sigmoid()
    taste=inputs[...,8]-inputs[...,9]
    value=torch.tanh(F.linear(torch.stack((actions,taste),-1),head.inherited.value_in,head.inherited.value_bias))@head.inherited.value_out
    outputs={}
    for kind,at in starts.items():
        gates=strength.clone()
        if at is not None:
            gates[at:at+2]=0.
        outputs[kind]=fork.world.stream.compose_writes(m,keys,gates,value)
    return z,outputs


@torch.inference_mode()
def one(birth,kind):
    model,head,sha=fork.frozen(birth,kind)
    scene,table,draws=fork.panel(birth)
    bank={}
    with np.load(fork.path(birth,kind)) as raw:
        assert sha==str(raw["checkpoint"])
        for ix in np.array_split(np.arange(len(table)),4):
            local=scene.select(ix);tape=draws[:,:,ix]
            for first in (0,1):
                s=1-first
                a=torch.full((len(ix),),first,dtype=torch.long);b=1-a
                st=model.start(len(ix));trace,m=head.start(len(ix))
                for n,(ep,r) in enumerate(((6,6),(0,12),(12,0))):
                    st,trace,m,*_=fork.world.visit(model,head,st,trace,m,local,a,tape[first,n],ep,r)
                _,_,trial,x,_=fork.world.stream.prepare(model,st,local,b,tape[s,0])
                z0,m0,(k,_,_)=head.run(trace,m,x,None)
                p=(head.inherited.native_gain*model.logit(trial.final)+(k[-1]*m0).sum(1)).sigmoid()
                actual=(tape[s,0,:,1]<p).long()
                rep=torch.arange(len(ix)).repeat(4)
                door=actual[rep];site=b[rep]
                gain,color=torch.tensor(fork.SIGNS).repeat_interleave(len(ix),0).T
                traj=local.select(rep);truth=traj.best.clone()
                truth.scatter_(1,site[:,None],torch.where(gain>0,door,1-door)[:,None])
                traj=replace(traj,best=truth)
                start=fork.tiled_state(trial.final,rep)
                for label in ("early","late"):
                    e,r,w=fork.TIMES[label];pre=fork.world.ROUTE_PREFIX
                    route,rc=fork.world.route_tape(start,traj,site,door,e,r,gain!=color,window=w)
                    state=start
                    for pulse in route:
                        state,_=model.tick(state,pulse)
                    future=tape[s,1,rep]
                    query=fork.prep_query(model,state,traj,site,future)
                    z,actions=endpoints(head,z0[:,rep],m0[rep],route,
                        {"natural":None,"cut_visual":pre+e,"cut_taste":pre+r,"cut_quiet":pre})
                    for name,mem in actions.items():
                        obs=fork.probe(head,z,mem,query,future).reshape(4,len(ix),5).transpose(1,0,2)
                        if name=="natural":
                            np.testing.assert_allclose(obs,raw[f"{first}/0/{label}/natural"][ix,:,4:9],atol=3e-6,rtol=0)
                        right=fork.prob(obs,0);stay=np.where(actual[:,None].numpy(),right,1-right)
                        for tag,score in zip(("pay","visual","discordant","agree"),fork.effects(stay),strict=True):
                            bank.setdefault(f"{label}/{name}/{tag}",[]).append(score.mean())
    return {k:np.mean(v).item() for k,v in bank.items()}


def main():
    torch.set_num_threads(1)
    bank={}
    for kind in KINDS:
        group=[one(b,kind) for b in fork.fit.BIRTHS]
        for k in group[0]:
            bank[kind+"/"+k]=[r[k] for r in group]
        for time,name in product(("early","late"),("cut_visual","cut_taste","cut_quiet")):
            bank[f"{kind}/{time}/{name}-natural/discordant"]=(np.array(bank[f"{kind}/{time}/{name}/discordant"])-
                bank[f"{kind}/{time}/natural/discordant"]).tolist()
    idx=np.random.default_rng(94724903).integers(6,size=(20000,6))
    summary={k:[np.mean(v).item(),*np.quantile(np.array(v)[idx].mean(1),(.025,.975)).tolist()] for k,v in bank.items()}
    store._write_json(fork.fit.EVIDENCE/"write-cut-results.json",dict(by_birth=bank,summary=summary,
                            source=fork.fit.digest(__file__),plan=fork.fit.digest(PLAN)))


if __name__=="__main__":
    main()
