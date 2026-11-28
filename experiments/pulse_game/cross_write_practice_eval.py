"""Stable switching and an unannounced single-site change evaluated on the same living state."""

import argparse
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import torch

from . import cross_write_practice as fit, receipt_order_eval as ev
from . import interleave_revisit_train as store


DIR = fit.DATA/"practice-eval"
PLAN = fit.EVIDENCE/"practice-eval-plan.md"
KINDS = ("parent",*fit.KINDS)
ORDERS = tuple(tuple(int(i not in a) for i in range(6)) for a in combinations(range(6),3))
KEYS = {order[:i] for order in ORDERS for i in range(1,7)}
TIMES = {"visual_first":(2,10), "taste_first":(10,2)}


def panel(birth):
    scene,table,_=ev.SITES.panel()
    _,group=np.unique(table[:,[0,3,4,5]],axis=0,return_inverse=True)
    rng=np.random.default_rng([5621471,birth])
    tape=torch.from_numpy(rng.random((2,6,group.max()+1,2),dtype=np.float32)[:,:,group])
    _,setting=np.unique(table[:,[0,3,4]],axis=0,return_inverse=True)
    rng=np.random.default_rng([5621489,birth])
    maps=np.array(tuple(product((0,1),repeat=2)))
    perms=rng.permuted(np.tile(np.arange(4),(setting.max()+1,1)),axis=1)
    shown=torch.from_numpy(maps[perms[setting,table[:,5]]])
    return scene,table,tape,shown


def path(birth,kind):
    return DIR/f"{kind}-{birth}.npz"


@torch.inference_mode()
def collect(birth,kind):
    torch.set_num_threads(1)
    model,head,sha=fit.load(birth,kind)
    scene,table,tape,shown=panel(birth)
    n=len(scene)
    ids=[torch.full((n,),s,dtype=torch.long) for s in (0,1)]
    initial=(model.start(n),*head.start(n))
    rows={}
    def visit(source,terrain,s,j,visual,time,hidden=False):
        starts=np.broadcast_to(time,(n,2)).copy()
        st,z,m,row,codes=ev.actual_visit(model,head,*source,terrain,ids[s],tape[s,j],visual,starts,16,hidden)
        grading=table.copy()
        grading[:,1:3]=terrain.best.numpy()
        ev.verify_route(grading,visual.numpy(),s,tape[s,j].numpy(),starts,16,hidden,row,codes)
        return (st,z,m),row
    for label,time in TIMES.items():
        for hidden in (False,True):
            keys=KEYS if not hidden else {order[:i] for order in ev.ORDERS[:2] for i in range(1,7)}
            def walk(past,source):
                for s in (0,1):
                    seq=past+(s,)
                    if seq not in keys:
                        continue
                    after,row=visit(source,scene,s,past.count(s),shown,time,hidden)
                    rows[f"{label}/{int(hidden)}/{ev.order_name(seq)}"]=row
                    walk(seq,after)
            walk((),initial)
        for first in (0,1):
            source=initial
            order=(first,1-first)*2
            for i,s in enumerate(order):
                source,_=visit(source,scene,s,order[:i].count(s),scene.best,time)
            for flip in (0,1):
                altered=scene.best.clone()
                altered[:,first]^=flip
                terrain=replace(scene,best=altered)
                for hidden in (False,True):
                    new,route=visit(source,terrain,first,2,scene.best,time,hidden)
                    base=f"reversal/{label}/{first}/{flip}/{int(hidden)}"
                    rows[base+"/receipt"]=route
                    for s in (0,1):
                        _,result=visit(new,terrain,s,3,scene.best,time)
                        rows[base+("/current" if s==first else "/old")]=result
            for hidden in (0,1):
                a=f"reversal/{label}/{first}/0/{hidden}"
                b=f"reversal/{label}/{first}/1/{hidden}"
                np.testing.assert_array_equal(rows[a+"/receipt"][:,:7],rows[b+"/receipt"][:,:7])
                np.testing.assert_array_equal(rows[a+"/receipt"][:,7],-rows[b+"/receipt"][:,7])
                if hidden:
                    for probe in ("/current","/old"):
                        np.testing.assert_array_equal(rows[a+probe][:,:5],rows[b+probe][:,:5])
    store._write_raw(path(birth,kind),**rows,design=table,draws=tape.numpy(),display=shown.numpy(),
                     checkpoint=sha, plan=ev.DIGEST(PLAN), source=ev.DIGEST(__file__))


def by_birth(birth,kind):
    measures={}
    def add(key,value):
        measures.setdefault(key,[]).append(float(np.asarray(value).mean()))
    with np.load(path(birth,kind),allow_pickle=False) as z:
        scene,table,tape,shown=panel(birth)
        for name,value in (("design",table),("draws",tape.numpy()),("display",shown.numpy())):
            np.testing.assert_array_equal(z[name],value)
        if str(z["checkpoint"])!=fit.load(birth,kind)[2] or str(z["source"])!=ev.DIGEST(__file__) or str(z["plan"])!=ev.DIGEST(PLAN):
            raise ValueError("Incompatible evaluation archive")
        best=table[:,1:3]; public=shown.numpy()
        for label in TIMES:
            for order in ORDERS:
                for i,s in enumerate(order):
                    seq=order[:i+1];j=order[:i].count(s)
                    row=z[f"{label}/0/{ev.order_name(seq)}"]
                    correct=np.where(best[:,s],row[:,0],1-row[:,0])
                    if j==0:
                        add("stable/first",correct)
                    if j and order[i-1]!=s:
                        conflict=best[:,s]!=best[:,1-s]
                        mask=conflict & (public[:,s]!=best[:,s])
                        for prefix in ("full","canonical") if order in ev.ORDERS else ("full",):
                            add(f"stable/{prefix}/conflict",correct[conflict])
                            add(f"stable/{prefix}/misled",correct[mask])
                            add(f"stable/{prefix}/actual_misled",(row[mask,7]+1)/2)
                            if prefix=="full" and order in ev.ORDERS[:2]:
                                h=z[f"{label}/1/{ev.order_name(seq)}"][:,0]
                                # Balanced over the full hidden panel. The misleading stratum fixes a relation with public maps.
                                add("hidden/all",np.where(best[:,s],h,1-h))
            for first,flip,hidden in product((0,1),(0,1),(0,1)):
                base=f"reversal/{label}/{first}/{flip}/{hidden}"
                paid=z[base+"/receipt"]
                curr=z[base+"/current"];old=z[base+"/old"]
                true=best[:,first]^flip
                pc=np.where(true,curr[:,0],1-curr[:,0]).astype(float)
                po=np.where(best[:,1-first],old[:,0],1-old[:,0]).astype(float)
                before=np.where(true,paid[:,0],1-paid[:,0])
                for name,mask in (("all",np.ones(len(true),bool)),("final_conflict",true!=best[:,1-first]),
                                  ("final_agree",true==best[:,1-first])):
                    key=f"reversal/{flip}/{hidden}/{name}"
                    for tag,values in (("before_current",before),("current",pc),("old",po),("both",pc*po),
                                       ("sample_both",(curr[:,7]>0)&(old[:,7]>0))):
                        add(key+"/"+tag,values[mask])
    return {key:np.mean(v).item() for key,v in measures.items()}


def summarize():
    rows={};hashes={}
    for kind in KINDS:
        group=[by_birth(b,kind) for b in fit.BIRTHS]
        for key in group[0]:
            rows[kind+"/"+key]=[x[key] for x in group]
        for b in fit.BIRTHS:
            hashes[path(b,kind).name]=ev.DIGEST(path(b,kind))
    for a,b in (("serial","parent"),("separate","serial"),("joint","serial"),("joint","separate"),
                ("separate","parent"),("joint","parent")):
        for key in group[0]:
            rows[f"{a}-{b}/{key}"]=(np.asarray(rows[f"{a}/{key}"])-rows[f"{b}/{key}"]).tolist()
    draws=np.random.default_rng(5621381).integers(6,size=(20000,6))
    summary={k:[np.mean(v).item(),*np.quantile(np.array(v)[draws].mean(1),(.025,.975)).tolist()] for k,v in rows.items()}
    gates={}
    for kind in ("separate","joint"):
        prefix=f"{kind}-serial/reversal/1/0/final_conflict/"
        gates[kind]=all(summary[prefix+key][1]>limit for key,limit in (("both",0),("old",-.05),("current",-.05)))
    store._write_json(fit.EVIDENCE/"practice-results.json",dict(summary=summary,by_birth=rows,archives=hashes,gates=gates))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth",type=int,choices=fit.BIRTHS)
    p.add_argument("--kind",choices=KINDS)
    args=p.parse_args()
    DIR.mkdir(parents=True,exist_ok=True)
    if args.birth and args.kind:
        collect(args.birth,args.kind)
    else:
        summarize()
