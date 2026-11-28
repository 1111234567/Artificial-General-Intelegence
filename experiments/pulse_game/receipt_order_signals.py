"""Write gates, actual coefficient movement, and unsigned sign effects on matched reward forks."""

from dataclasses import replace
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from . import receipt_order_fork as fork
from . import interleave_revisit_train as store


def pulse_measures(head,trace,memory,route):
    _, target, (keys,actions,gate_logit)=head.run(trace,memory,route,None)
    gate=gate_logit.sigmoid()
    event=torch.stack((actions,route[...,8]-route[...,9]),-1)
    val=torch.tanh(F.linear(event,head.inherited.value_in,head.inherited.value_bias))@head.inherited.value_out
    step_size=gate*head.inherited.rate.sigmoid()
    lengths=[]
    for k,v,g in zip(keys,val,step_size,strict=True):
        delta=(g*(v-(k*memory).sum(1)))[:,None]*k
        memory=memory+delta
        lengths.append(delta.norm(dim=1))
    torch.testing.assert_close(memory,target,atol=1e-4,rtol=3e-5)
    return step_size,torch.stack(lengths)


@torch.inference_mode()
def one(birth,kind):
    model,head,sha=fork.frozen(birth,kind)
    scene,table,draws=fork.panel(birth)
    results={}
    def add(key,vector):
        results.setdefault(key,[]).append(float(np.asarray(vector).mean()))
    with np.load(fork.path(birth,kind)) as z:
        assert sha==str(z["checkpoint"])
        for first in (0,1):
            s=1-first
            mark=torch.full((len(scene),),first,dtype=torch.long)
            place=1-mark
            st=model.start(len(scene))
            trace,m=head.start(len(scene))
            for n,(e,r) in enumerate(((6,6),(0,12),(12,0))):
                st,trace,m,*_=fork.world.visit(model,head,st,trace,m,scene,mark,draws[first,n],e,r)
            _,_,trial,pulse,_=fork.world.stream.prepare(model,st,scene,place,draws[s,0])
            tr,mc,(key,_,_)=head.run(trace,m,pulse,None)
            pr=(head.inherited.native_gain*model.logit(trial.final)+(key[-1]*mc).sum(1)).sigmoid()
            door=(draws[s,0,:,1]<pr).long()
            for label in ("early","late","far_early","far_late"):
                e,r,window=fork.TIMES[label]
                raw=z[f"{first}/0/{label}/natural"]
                np.testing.assert_array_equal(raw[:,0,0],door.numpy())
                stay=np.where(door[:,None].bool().numpy(),fork.prob(raw,4),1-fork.prob(raw,4))
                pp,pm,mp,mm=stay.T
                add(label+"/abs_pay_shift",.5*(abs(pp-mp)+abs(pm-mm)))
                add(label+"/abs_visual_shift",.5*(abs(pp-pm)+abs(mp-mm)))
                # The experienced-site fork also contains an unannounced change of only
                # its private rule. Select the matching branch separately for every life.
                experienced=z[f"{first}/3/{label}/natural"]
                old_door=experienced[:,0,0].astype(int)
                seen_best=table[:,s+1]
                same_rule_sign=np.where(old_door==seen_best,1,-1)
                current_right=fork.prob(experienced,4)
                other_right=fork.prob(experienced,9)
                visit_rows=np.arange(len(table))
                for changed in (False,True):
                    pay_sign=-same_rule_sign if changed else same_rule_sign
                    correct_door=seen_best ^ int(changed)
                    for misleading in (False,True):
                        vis_sign=-pay_sign if misleading else pay_sign
                        branch=(pay_sign<0).astype(int)*2+(vis_sign<0).astype(int)
                        exact=current_right[visit_rows,branch]
                        other=other_right[visit_rows,branch]
                        target=f"{label}/experienced/{int(changed)}/{int(misleading)}"
                        add(target+"/current",np.where(correct_door,exact,1-exact))
                        add(target+"/other",np.where(table[:,first+1],other,1-other))
                for index,(earned,shown) in enumerate(fork.SIGNS):
                    best=scene.best.clone()
                    best[:,s]=door if earned>0 else 1-door
                    alternate=replace(scene,best=best)
                    route,rec=fork.world.route_tape(trial.final,alternate,place,door,e,r,earned!=shown,window=window)
                    np.testing.assert_array_equal(rec.paid.numpy(),raw[:,index,3])
                    gate,travel=pulse_measures(head,tr,mc,route)
                    ep=range(fork.world.ROUTE_PREFIX+e,fork.world.ROUTE_PREFIX+e+2)
                    rr=range(fork.world.ROUTE_PREFIX+r,fork.world.ROUTE_PREFIX+r+2)
                    for name,ticks in (("endpoint",list(ep)),("taste",list(rr))):
                        add(label+"/"+name+"_gate",gate[ticks].numpy())
                        add(label+"/"+name+"_movement",travel[ticks].sum(0).numpy())
    measured={k:np.mean(v).item() for k,v in results.items()}
    for suffix in [key.removeprefix("early/") for key in measured if key.startswith("early/")]:
        measured["near/"+suffix]=.5*(measured["early/"+suffix]+measured["late/"+suffix])
    return measured


DIR=fork.fit.DATA/"signal-audit"


def collect(birth,kind):
    torch.set_num_threads(1)
    scores=one(birth,kind)
    store._write_json(DIR/f"{kind}-{birth}.json",dict(scores=scores,
        source=fork.fit.digest(__file__),observations=fork.fit.digest(fork.path(birth,kind))))


def summarize():
    rows={}
    for k in fork.KINDS:
        group=[]
        for b in fork.fit.BIRTHS:
            saved=json.loads((DIR/f"{k}-{b}.json").read_text(encoding="utf8"))
            if saved["source"]!=fork.fit.digest(__file__) or saved["observations"]!=fork.fit.digest(fork.path(b,k)):
                raise ValueError("Signal audit and frozen fork archives no longer match")
            group.append(saved["scores"])
        rows.update({k+"/"+key:[x[key] for x in group] for key in group[0]})
    draw=np.random.default_rng(94724903).integers(6,size=(20000,6))
    s={k:[np.mean(v).item(),*np.quantile(np.asarray(v)[draw].mean(1),(.025,.975)).tolist()] for k,v in rows.items()}
    store._write_json(fork.fit.EVIDENCE/"signal-movement.json",dict(by_birth=rows,summary=s,source=fork.fit.digest(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=fork.KINDS)
    parser.add_argument("--birth",type=int,choices=fork.fit.BIRTHS)
    args=parser.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.kind and args.birth:
        collect(args.birth,args.kind)
    else:
        summarize()
